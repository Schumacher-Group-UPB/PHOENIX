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
    } else if ( const auto* c = std::get_if<PHOENIX::Type::complex>( &v ) ) {
        // Derived-only (never emitted to a runstring); `(re, im)` for display.
        ss << std::setprecision( std::numeric_limits<PHOENIX::Type::real>::max_digits10 )
           << "(" << c->real() << ", " << c->imag() << ")";
    }
    return ss.str();
}

} // namespace

namespace PHOENIX {

void SystemParameters::resolveActiveSystem( int argc, char** argv ) {
    std::string selected;
    // Last match: an explicit CLI `--system` overrides the one embedded in an
    // imported project's prepended runstring.
    const int idx = CLIO::findInArgvLast( "--system", argc, argv );
    if ( idx != -1 ) {
        if ( idx + 1 >= argc || !argv[idx + 1] || argv[idx + 1][0] == '\0' )
            throw std::runtime_error( "--system requires a system name or path." );
        selected = argv[idx + 1];
    }
    if ( selected.empty() )
        selected = "gpscalar";

    System::selectActiveSystem( selected );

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
    const System::SystemDocument& doc = System::activeDocument();
    // The `--system <name> <param> <value> ...` blocks are applied in argv order,
    // so a later block overrides an earlier one. An explicit CLI block therefore
    // wins over the block embedded in an imported project's prepended runstring.
    for ( int flag = 0; flag < argc; ++flag ) {
        if ( !argv[flag] || std::string( argv[flag] ) != "--system" ) continue;
        int i = flag + 1;
        if ( i >= argc ) continue;
        const std::string block_name = argv[i] ? argv[i] : "";
        ++i;
        // A block naming a different system cannot contribute to the active
        // document (its parameters may not exist here); skip it. An empty name
        // is tolerated and treated as the active system.
        if ( !block_name.empty() && block_name != system_name &&
             block_name != system_source && block_name != System::activeSystemSourceName() )
            continue;

        for ( ; i < argc; ) {
            const std::string key = argv[i] ? argv[i] : "";
            if ( isSeparator( argv[i] ) ) { ++i; continue; }
            if ( !key.empty() && key[0] == '-' ) break; // next flag

            const int pi = doc.findParameter( key );
            if ( pi < 0 ) {
                // Hard error: an unknown inline parameter must not fall back to
                // the default silently.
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
            const ParamValue parsed = parseSystemParameterValue( decl, value );
            if ( const std::string err = validateDeclValue( decl, parsed ); !err.empty() ) {
                throw std::runtime_error( "System parameter '" + key + "': " + err + "." );
            }
            setSystemValue( key, parsed );
            i += 2;
        }
    }
}

void SystemParameters::evaluateSystemGuards() {
    const System::SystemDocument& doc = System::activeDocument();

    System::GuardEvalContext ctx;
    ctx.parameter = [this]( const std::string& name, double& out ) -> bool {
        // Declared system values first (a guard compares against its own
        // parameters), then the built-ins (dx/dV/...) like a derived formula
        // can. A complex or string value is not comparable.
        ParamValue v;
        const auto it = system_values.find( name );
        if ( it != system_values.end() ) {
            v = it->second;
        } else {
            try {
                v = resolveIdentifier( name );
            } catch ( const std::exception& ) {
                return false;
            }
        }
        if ( const auto* r = std::get_if<Type::real>( &v ) ) { out = (double)*r; return true; }
        if ( const auto* i = std::get_if<int>( &v ) ) { out = (double)*i; return true; }
        if ( const auto* b = std::get_if<bool>( &v ) ) { out = *b ? 1.0 : 0.0; return true; }
        return false;
    };
    ctx.envelope_nonempty = [this]( const std::string& name ) -> bool {
        const Envelope* e = envelopeSlot( name );
        return e && e->size() > 0;
    };

    guard_defines = System::evaluateGuards( doc, ctx );

    print::debug( "Guards: " + std::to_string( guard_defines.size() ) + " evaluated" );
}

bool SystemParameters::refreshGuards() {
    // Snapshot BEFORE re-evaluating: evaluateSystemGuards() overwrites the map in
    // place, so the caller (and this comparison) needs the previous values.
    const std::map<std::string, int> previous = guard_defines;
    evaluateSystemGuards();

    if ( previous == guard_defines ) return false;

    // Report only the names that flipped (turning the log into a useful trace of
    // exactly which feature toggles a live edit activated).
    for ( const auto& [name, value] : guard_defines ) {
        const auto it = previous.find( name );
        if ( it == previous.end() || it->second != value )
            print::info( "Guard '" + name + "' -> " + std::to_string( value ) );
    }
    return true;
}

void SystemParameters::buildEnvelopeRegistry( int, char** ) {
    const System::SystemDocument& doc = System::activeDocument();
    // One slot per `& envelope` matrix, each owning an empty Envelope that
    // parseEnvelopeSlots() fills from the `--envelope` grammar.
    envelope_registry.build( doc );
}

void SystemParameters::parseEnvelopeSlots( int argc, char** argv ) {
    // Group the `--envelope <slot>` blocks by slot. Repeated `--<slot>` markers
    // in the synthesized argv let Envelope::fromCommandlineArguments accumulate
    // several blocks for one slot into a single envelope (stacking).
    // `NAME1+NAME2 ...` populates several slots with the same parameters.
    std::vector<std::string> order; // first-seen slot order (deterministic)
    std::unordered_map<std::string, std::vector<std::string>> blocks;

    for ( int i = 1; i < argc; ++i ) {
        const std::string tok = argv[i] ? argv[i] : "";
        if ( tok != "--envelope" ) continue;

        if ( i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '-' || argv[i + 1][0] == '\0' )
            throw std::runtime_error( "--envelope requires a declared slot name." );
        const std::string spec = argv[i + 1];

        // Split `a+b+c` into the individual slot names.
        std::vector<std::string> slots;
        std::size_t start = 0;
        while ( start <= spec.size() ) {
            const std::size_t plus = spec.find( '+', start );
            const std::string s = ( plus == std::string::npos ) ? spec.substr( start )
                                                                : spec.substr( start, plus - start );
            if ( !s.empty() ) slots.push_back( s );
            if ( plus == std::string::npos ) break;
            start = plus + 1;
        }
        if ( slots.empty() )
            throw std::runtime_error( "--envelope requires a declared slot name." );

        for ( const std::string& slot : slots ) {
            if ( envelope_registry.find( slot ) < 0 ) {
                std::string names;
                for ( const System::EnvelopeSlot& e : envelope_registry.slots() )
                    names += ( names.empty() ? "" : ", " ) + e.name;
                const System::SystemDocument& doc = System::activeDocument();
                throw std::runtime_error( "Unknown envelope slot '" + slot + "' for system '" + doc.name +
                                          "'. Declared slots: " + ( names.empty() ? std::string( "(none)" ) : names ) + "." );
            }
            if ( blocks.find( slot ) == blocks.end() ) order.push_back( slot );
        }

        // The block runs to the next `--envelope`; the envelope parser stops at
        // the first non-keyword (a following flag) anyway, so trailing flags are
        // harmless. Every slot in `a+b` gets the same block.
        for ( const std::string& slot : slots ) {
            auto& toks = blocks[slot];
            toks.push_back( "--" + slot );
            for ( int j = i + 2; j < argc; ++j ) {
                const std::string t = argv[j] ? argv[j] : "";
                if ( t == "--envelope" ) break;
                toks.push_back( t );
            }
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

        Envelope::setUnitSystem( unitsReady() ? &units() : nullptr );
        Envelope parsed = Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, /*time=*/true );

        Envelope* target = envelopeSlot( slot );
        if ( !target )
            throw std::runtime_error( "Envelope slot '" + slot + "' has no storage." );
        *target = std::move( parsed );
    }
}

Envelope* SystemParameters::envelopeSlot( const std::string& name ) {
    return envelope_registry.envelope( name );
}

const Envelope* SystemParameters::envelopeSlot( const std::string& name ) const {
    return envelope_registry.envelope( name );
}

std::string SystemParameters::toSystemRunstring() const {
    const System::SystemDocument& doc = System::activeDocument();
    std::ostringstream ss;
    ss << "--system " << PHOENIX::CLIO::quoteArg( system_name.empty() ? doc.name : system_name );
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
