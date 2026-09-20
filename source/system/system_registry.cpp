// C1 subplan 03 — SystemParameters side of the system-derived parameter
// registry: selecting the active system document, applying the inline
// `--system <name> <param> <value>` values, resolving them into the typed
// kernel fields, and evaluating derived formulas.
//
// Host-only and backend-neutral. The registry itself (descriptor synthesis)
// lives in include/system/parameter_registry.hpp; this TU owns the value store
// and the GP kernel bridge, which C1 subplan 10 replaces with generic storage.

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/formula_eval.hpp"
#include "system/definition/guard_eval.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

namespace {

using PHOENIX::ParamValue;
using PHOENIX::System::ExprAst;
using PHOENIX::System::ParameterDecl;

bool isSeparator( const char* token ) {
    const std::string t( token ? token : "" );
    return t.find_first_not_of( " \t" ) == std::string::npos;
}

// The declared default value, decoded by declaration type.
ParamValue parseDeclDefault( const ParameterDecl& d ) {
    switch ( d.type.kind ) {
        case PHOENIX::System::ScalarKind::Bool: {
            std::string t = d.default_text;
            for ( auto& c : t ) c = (char)std::tolower( (unsigned char)c );
            return ParamValue{ t == "true" || t == "1" || t == "yes" || t == "on" };
        }
        case PHOENIX::System::ScalarKind::String:
            return ParamValue{ d.default_text };
        case PHOENIX::System::ScalarKind::Numeric:
        default:
            return ParamValue{ (PHOENIX::Type::real)std::strtod( d.default_text.c_str(), nullptr ) };
    }
}

// A CLI/inline value token, decoded by declaration type.
ParamValue parseDeclValue( const ParameterDecl& d, const std::string& s ) {
    switch ( d.type.kind ) {
        case PHOENIX::System::ScalarKind::Bool: {
            std::string t = s;
            for ( auto& c : t ) c = (char)std::tolower( (unsigned char)c );
            if ( t == "true" || t == "1" || t == "yes" || t == "on" )  return ParamValue{ true };
            if ( t == "false" || t == "0" || t == "no" || t == "off" ) return ParamValue{ false };
            return ParamValue{ std::strtol( s.c_str(), nullptr, 10 ) != 0 };
        }
        case PHOENIX::System::ScalarKind::String:
            return ParamValue{ s };
        case PHOENIX::System::ScalarKind::Numeric:
        default:
            return ParamValue{ (PHOENIX::Type::real)std::strtod( s.c_str(), nullptr ) };
    }
}

std::string formatValue( const ParamValue& v ); // defined below

// The declared range / valid-value set drives CLI validation, matching the GUI
// editor (which uses the same descriptor min/max/choices).
std::string validateDeclValue( const ParameterDecl& d, const ParamValue& v ) {
    if ( d.range ) {
        if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) ) {
            const double x = (double)*r;
            if ( std::isfinite( d.range->min ) &&
                 ( d.range->min_inclusive ? x < d.range->min : x <= d.range->min ) )
                return "value " + formatValue( v ) + " is below the declared minimum";
            if ( std::isfinite( d.range->max ) &&
                 ( d.range->max_inclusive ? x > d.range->max : x >= d.range->max ) )
                return "value " + formatValue( v ) + " is above the declared maximum";
        }
    }
    if ( !d.set.empty() ) {
        bool ok = false;
        if ( d.type.kind == PHOENIX::System::ScalarKind::Numeric ) {
            const double x = (double)std::get<PHOENIX::Type::real>( v );
            for ( const std::string& allowed : d.set )
                if ( std::strtod( allowed.c_str(), nullptr ) == x ) { ok = true; break; }
        } else {
            const std::string s = formatValue( v );
            for ( const std::string& allowed : d.set )
                if ( allowed == s ) { ok = true; break; }
        }
        if ( !ok ) return "value '" + formatValue( v ) + "' is not one of the declared values";
    }
    return {};
}

// Legacy GP physics flags that used to be top-level registry keys, and the old
// per-envelope flags. They are rejected with a migration hint rather than
// silently ignored (D-C1-35 hard break). A hint value prefixed with "envelope "
// names a `--envelope <slot>` replacement; anything else is a declared system
// parameter set inline after `--system <name>`.
const std::unordered_map<std::string, std::string>& legacyFlagHints() {
    static const std::unordered_map<std::string, std::string> m = {
        { "--gammaC", "gamma_c" }, { "--gamma_C", "gamma_c" }, { "--gammac", "gamma_c" }, { "--gamma_c", "gamma_c" },
        { "--gammaR", "gamma_r" }, { "--gamma_R", "gamma_r" }, { "--gammar", "gamma_r" }, { "--gamma_r", "gamma_r" },
        { "--gc", "g_c" },         { "--g_c", "g_c" },
        { "--gr", "g_r" },         { "--g_r", "g_r" },
        { "--R", "R" },
        { "--g_pm", "g_pm" },      { "--gpm", "g_pm" },        { "--g_PM", "g_pm" },
        { "--deltaLT", "delta_LT" }, { "--delta_LT", "delta_LT" }, { "--deltalt", "delta_LT" }, { "--dlt", "delta_LT" },
        { "--meff", "m_eff" },     { "--m_eff", "m_eff" },
        { "--hbar_scaled", "h_bar_s" }, { "--hbarscaled", "h_bar_s" }, { "--hbars", "h_bar_s" },
        { "--dw", "stochastic_amplitude" },
        // Legacy per-envelope flags -> the namespaced `--envelope <slot>` grammar.
        { "--pump", "envelope pump" },              { "--pulse", "envelope pulse" },
        { "--potential", "envelope potential" },    { "--fftMask", "envelope fftMask" },
        { "--initState", "envelope initialState" }, { "--initialState", "envelope initialState" },
        { "--iS", "envelope initialState" },
        { "--initReservoir", "envelope initialReservoir" },
        { "--initialReservoir", "envelope initialReservoir" },
        { "--mask", "envelope mask" },
    };
    return m;
}

void rejectLegacySystemFlags( int argc, char** argv, const std::string& system ) {
    for ( int i = 1; i < argc; ++i ) {
        const std::string tok = argv[i] ? argv[i] : "";
        const auto it = legacyFlagHints().find( tok );
        if ( it == legacyFlagHints().end() ) continue;

        std::string hint;
        const std::string& target = it->second;
        if ( target.rfind( "envelope ", 0 ) == 0 )
            hint = "--envelope " + target.substr( 9 ) + " <envelope arguments>";
        else
            hint = "--system " + system + " " + target + " <value>";
        throw std::runtime_error( "Legacy flag '" + tok + "' is no longer valid (C1 clean-break CLI). Use: " + hint );
    }
}

std::string formatValue( const ParamValue& v ) {
    std::ostringstream ss;
    if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) ) {
        ss << std::setprecision( std::numeric_limits<PHOENIX::Type::real>::max_digits10 ) << *r;
    } else if ( const auto* i = std::get_if<int>( &v ) ) {
        ss << *i;
    } else if ( const auto* b = std::get_if<bool>( &v ) ) {
        ss << ( *b ? "true" : "false" );
    } else if ( const auto* s = std::get_if<std::string>( &v ) ) {
        ss << *s;
    }
    return ss.str();
}

// --- derived-formula evaluation -------------------------------------------

double lookupIdentifier( const std::string& name, const PHOENIX::SystemParameters& sys ) {
    // Declared system parameters (including already-evaluated derived ones).
    const auto it = sys.system_values.find( name );
    if ( it != sys.system_values.end() )
        if ( const auto* r = std::get_if<PHOENIX::Type::real>( &it->second ) )
            return (double)*r;

    // Solver-computed / general quantities the base parameters resolve to.
    if ( name == "pi" )  return 3.14159265358979323846;
    if ( name == "e" )   return 2.71828182845904523536;
    if ( name == "N_c" ) return (double)sys.p.N_c;
    if ( name == "N_r" ) return (double)sys.p.N_r;
    if ( name == "N2" )  return (double)sys.p.N2;
    if ( name == "dx" )  return (double)sys.p.dx;
    if ( name == "dy" )  return (double)sys.p.dy;
    if ( name == "dV" )  return (double)sys.p.dV;
    if ( name == "L_x" ) return (double)sys.p.L_x;
    if ( name == "L_y" ) return (double)sys.p.L_y;
    if ( name == "m_eff_scaled" )     return (double)sys.p.m_eff_scaled;
    if ( name == "one_over_h_bar_s" ) return (double)sys.p.one_over_h_bar_s;
    if ( name == "t" )   return (double)sys.p.t;
    if ( name == "dt" )  return (double)sys.p.dt;
    if ( name == "t_max" ) return (double)sys.t_max;

    throw std::runtime_error( "derived formula: unknown identifier '" + name + "'" );
}

} // namespace

namespace PHOENIX {

void SystemParameters::resolveActiveSystem( int argc, char** argv ) {
    std::string selected;
    const int idx = CLIO::findInArgv( "--system", argc, argv );
    if ( idx != -1 ) {
        if ( idx + 1 >= argc || !argv[idx + 1] || argv[idx + 1][0] == '\0' )
            throw std::runtime_error( "--system requires a system name or path." );
        selected = argv[idx + 1];
    }
    if ( selected.empty() )
        selected = "gpscalar";

    System::selectActiveSystem( selected );
    rejectLegacySystemFlags( argc, argv, selected );

    system_name = selected;
    system_source = selected;
    initializeSystemValues();
}

void SystemParameters::initializeSystemValues() {
    const System::SystemDocument& doc = System::activeDocument();
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( d.derived_formula ) continue;
        if ( system_values.find( d.name ) != system_values.end() ) continue;
        system_values[d.name] = parseDeclDefault( d );
    }
}

void SystemParameters::applySystemParameterValues( int argc, char** argv ) {
    const int flag = CLIO::findInArgv( "--system", argc, argv );
    if ( flag == -1 ) return;

    const System::SystemDocument& doc = System::activeDocument();
    for ( int i = flag + 2; i < argc; ) {
        const std::string key = argv[i] ? argv[i] : "";
        if ( isSeparator( argv[i] ) ) { ++i; continue; }
        if ( !key.empty() && key[0] == '-' ) break; // next flag

        const int pi = doc.findParameter( key );
        if ( pi < 0 ) {
            // Hard error (D-C1-35): an unknown inline parameter must not fall
            // back to the default silently.
            throw std::runtime_error( "Unknown system parameter '" + key + "' for system '" + doc.name + "'." );
        }
        const System::ParameterDecl& decl = doc.params[(std::size_t)pi];
        if ( decl.derived_formula ) {
            throw std::runtime_error( "System parameter '" + key + "' is derived and cannot be set." );
        }
        if ( i + 1 >= argc ) {
            throw std::runtime_error( "Missing value for system parameter '" + key + "'." );
        }
        const std::string value = argv[i + 1] ? argv[i + 1] : "";
        const ParamValue parsed = parseDeclValue( decl, value );
        if ( const std::string err = validateDeclValue( decl, parsed ); !err.empty() ) {
            throw std::runtime_error( "System parameter '" + key + "': " + err + "." );
        }
        setSystemValue( key, parsed );
        i += 2;
    }
}

void SystemParameters::resolveSystemParameters() {
    const System::SystemDocument& doc = System::activeDocument();
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( d.derived_formula ) continue;
        Type::real KernelParameters::* member = kernelScalarMember( d.name );
        if ( !member ) continue;
        const auto it = system_values.find( d.name );
        if ( it == system_values.end() ) continue;
        if ( const auto* r = std::get_if<Type::real>( &it->second ) )
            kernel_parameters.*member = *r;
    }
    use_stochastic = p.stochastic_amplitude > 0.0;
}

void SystemParameters::syncSystemValuesFromKernelFields() {
    const System::SystemDocument& doc = System::activeDocument();
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( d.derived_formula ) continue;
        if ( Type::real KernelParameters::* member = kernelScalarMember( d.name ) )
            system_values[d.name] = ParamValue{ kernel_parameters.*member };
    }
}

void SystemParameters::evaluateDerivedFormulas() {
    const System::SystemDocument& doc = System::activeDocument();
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( !d.derived_formula ) continue;
        try {
            const double value = System::evaluateFormula(
                *d.derived_formula,
                [&]( const std::string& name ) { return lookupIdentifier( name, *this ); } );
            system_values[d.name] = ParamValue{ (Type::real)value };
            if ( Type::real KernelParameters::* member = kernelScalarMember( d.name ) )
                kernel_parameters.*member = (Type::real)value;
        } catch ( const std::exception& ex ) {
            throw std::runtime_error( "Cannot evaluate derived parameter '" + d.name + "': " + ex.what() );
        }
    }
}

void SystemParameters::evaluateSystemGuards() {
    const System::SystemDocument& doc = System::activeDocument();

    System::GuardEvalContext ctx;
    ctx.parameter = [this]( const std::string& name, double& out ) -> bool {
        const auto it = system_values.find( name );
        if ( it != system_values.end() ) {
            if ( const auto* r = std::get_if<Type::real>( &it->second ) ) { out = (double)*r; return true; }
            if ( const auto* i = std::get_if<int>( &it->second ) ) { out = (double)*i; return true; }
            if ( const auto* b = std::get_if<bool>( &it->second ) ) { out = *b ? 1.0 : 0.0; return true; }
            return false;
        }
        // Solver-computed base quantities (dx/dV/one_over_h_bar_s/...) so a
        // guard may compare against them like a derived formula can.
        try {
            out = lookupIdentifier( name, *this );
            return true;
        } catch ( const std::exception& ) {
            return false;
        }
    };
    ctx.envelope_nonempty = [this]( const std::string& name ) -> bool {
        const Envelope* e = envelopeSlot( name );
        return e && e->size() > 0;
    };

    guard_defines = System::evaluateGuards( doc, ctx, use_dense );

    // Cache the legacy GP feature booleans from the guard map. The solver hot
    // path and KernelRuntime::Key keep reading the bools, so no per-step guard
    // lookup is introduced; an absent guard leaves the pre-C1 derivation (from
    // init()) in place.
    const auto apply = [&]( const char* guard, bool& flag ) {
        const auto it = guard_defines.find( guard );
        if ( it != guard_defines.end() ) flag = ( it->second != 0 );
    };
    apply( "PHOENIX_USE_TETM",       use_twin_mode );
    apply( "PHOENIX_USE_RESERVOIR",  use_reservoir );
    apply( "PHOENIX_USE_PUMP",       use_pumps );
    apply( "PHOENIX_USE_PULSE",      use_pulses );
    apply( "PHOENIX_USE_POTENTIAL",  use_potentials );
    apply( "PHOENIX_USE_STOCHASTIC", use_stochastic );
    apply( "PHOENIX_USE_FFT_MASK",   use_fft_mask );

    // The legacy `-noReservoir` flag is an explicit user override, so it wins
    // over the PHOENIX_USE_RESERVOIR guard.
    if ( no_reservoir ) use_reservoir = false;

    print::debug( "Guards: " + std::to_string( guard_defines.size() ) + " evaluated" );
}

Envelope* SystemParameters::builtinEnvelopeSlot( const std::string& name ) {
    if ( name == "pulse" )            return &pulse;
    if ( name == "pump" )             return &pump;
    if ( name == "potential" )        return &potential;
    if ( name == "mask" )             return &mask;
    if ( name == "fftMask" || name == "fft_mask" ) return &fft_mask;
    if ( name == "initialState" || name == "initState" ) return &initial_state;
    if ( name == "initialReservoir" || name == "initReservoir" ) return &initial_reservoir;
    return nullptr;
}

void SystemParameters::buildEnvelopeRegistry( int, char** ) {
    const System::SystemDocument& doc = System::activeDocument();
    // Arbitrary declared slots get an empty owned Envelope here; the values are
    // filled by parseEnvelopeSlots() from the `--envelope <slot>` grammar.
    envelope_registry.build(
        doc,
        [this]( const std::string& name ) -> Envelope* { return builtinEnvelopeSlot( name ); },
        []( const System::EnvelopeSlot& ) -> Envelope { return Envelope{}; } );
}

void SystemParameters::parseEnvelopeSlots( int argc, char** argv ) {
    const System::SystemDocument& doc = System::activeDocument();

    // Group the `--envelope <slot>` blocks by slot. Repeated `--<slot>` markers
    // in the synthesized argv let Envelope::fromCommandlineArguments accumulate
    // several blocks for one slot into a single envelope (stacking, D-C1-36).
    std::vector<std::string> order; // first-seen slot order (deterministic)
    std::unordered_map<std::string, std::vector<std::string>> blocks;
    std::unordered_map<std::string, bool> temporal_of;

    for ( int i = 1; i < argc; ++i ) {
        const std::string tok = argv[i] ? argv[i] : "";
        if ( tok != "--envelope" ) continue;

        if ( i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '-' || argv[i + 1][0] == '\0' )
            throw std::runtime_error( "--envelope requires a declared slot name." );
        const std::string slot = argv[i + 1];

        const int si = doc.findEnvelope( slot );
        if ( si < 0 && !builtinEnvelopeSlot( slot ) ) {
            std::string names;
            for ( const System::EnvelopeSlotDecl& e : doc.envelopes )
                names += ( names.empty() ? "" : ", " ) + e.name;
            throw std::runtime_error( "Unknown envelope slot '" + slot + "' for system '" + doc.name +
                                      "'. Declared slots: " + ( names.empty() ? std::string( "(none)" ) : names ) + "." );
        }
        const bool temporal = si >= 0 ? doc.envelopes[(std::size_t)si].temporal : false;

        if ( blocks.find( slot ) == blocks.end() ) order.push_back( slot );
        temporal_of[slot] = temporal;

        // The block runs to the next `--envelope`; the envelope parser stops at
        // the first non-keyword (a following flag) anyway, so trailing flags are
        // harmless.
        auto& toks = blocks[slot];
        toks.push_back( "--" + slot );
        for ( int j = i + 2; j < argc; ++j ) {
            const std::string t = argv[j] ? argv[j] : "";
            if ( t == "--envelope" ) break;
            toks.push_back( t );
        }
        ++i; // skip the slot token
    }

    for ( const std::string& slot : order ) {
        std::vector<std::string> storage;
        storage.push_back( "phoenix" ); // dummy argv[0]
        for ( const std::string& t : blocks[slot] ) storage.push_back( t );

        std::vector<char*> ptrs;
        ptrs.reserve( storage.size() );
        for ( std::string& s : storage ) ptrs.push_back( s.data() );

        Envelope parsed = Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, temporal_of[slot] );

        Envelope* target = envelopeSlot( slot );
        if ( !target )
            throw std::runtime_error( "Envelope slot '" + slot + "' has no storage." );
        *target = std::move( parsed );
    }
}

Envelope* SystemParameters::envelopeSlot( const std::string& name ) {
    if ( Envelope* e = envelope_registry.envelope( name ) ) return e;
    return builtinEnvelopeSlot( name );
}

const Envelope* SystemParameters::envelopeSlot( const std::string& name ) const {
    if ( const Envelope* e = envelope_registry.envelope( name ) ) return e;
    return const_cast<SystemParameters*>( this )->builtinEnvelopeSlot( name );
}

std::string SystemParameters::toSystemRunstring() const {
    const System::SystemDocument& doc = System::activeDocument();
    std::ostringstream ss;
    ss << "--system " << ( system_name.empty() ? doc.name : system_name );
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( d.derived_formula ) continue; // recomputed at startup, never emitted
        const auto it = system_values.find( d.name );
        if ( it == system_values.end() ) continue;
        ss << " " << d.name << " " << formatValue( it->second );
    }
    ss << "\n";
    return ss.str();
}

} // namespace PHOENIX
