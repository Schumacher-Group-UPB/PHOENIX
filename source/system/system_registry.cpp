/**
 * @file system_registry.cpp
 * @brief System-document plumbing: parameter values, guards and envelope slots.
 */

#include <algorithm>
#include <cctype>
#include <charconv>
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
#include "misc/string_util.hpp"

namespace {

using PHOENIX::ParamValue;
using PHOENIX::System::ExprAst;
using PHOENIX::System::ParameterDecl;

/**
 * @brief True for the config file's bare `" "` line-separator token.
 * @param[in] token [const char*] Command-line token; may be null.
 * @return [bool] True when @p token is the single-space separator token.
 */
bool isSeparator( const char* token ) {
    const std::string t( token ? token : "" );
    return t.find_first_not_of( " \t" ) == std::string::npos;
}

/**
 * @brief Parses a declared default into the store's value type.
 * @param[in] d [const ParameterDecl&] Parameter declaration whose `type` and `default_text` are read.
 * @return [ParamValue] Bool for a Bool type ("true", "1", "yes" or "on", case-insensitive), the text for a String type, otherwise a real parsed with strtod (0 when unparsable).
 */
ParamValue parseDeclDefault( const ParameterDecl& d ) {
    switch ( d.type.kind ) {
        case PHOENIX::System::ScalarKind::Bool: {
            const std::string t = PHOENIX::Str::toLower( d.default_text );
            return ParamValue{ t == "true" || t == "1" || t == "yes" || t == "on" };
        }
        case PHOENIX::System::ScalarKind::String:
            return ParamValue{ d.default_text };
        case PHOENIX::System::ScalarKind::Numeric:
        default:
            return ParamValue{ (PHOENIX::Type::real)std::strtod( d.default_text.c_str(), nullptr ) };
    }
}

/**
 * @brief Forward declaration of formatValue(), defined below.
 * @param[in] v [const ParamValue&] Value to render.
 * @return [std::string] Text form of @p v as spelled in a runstring.
 */
std::string formatValue( const ParamValue& v );

/**
 * @brief Checks a value against the declaration's range and allowed set.
 * @param[in] d [const ParameterDecl&] Parameter declaration supplying the range and the allowed set.
 * @param[in] v [const ParamValue&] Candidate value.
 * @return [std::string] An empty string when valid, else the message to report.
 */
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

/**
 * @brief Renders a value the way the runstring and error messages spell it.
 * A real is printed as its shortest round-trip text. A complex value is display-only: derived formulas produce them, but they are
 * never emitted to a runstring.
 * @param[in] v [const ParamValue&] Value to render.
 * @return [std::string] Text form of @p v.
 */
std::string formatValue( const ParamValue& v ) {
    std::ostringstream ss;
    if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) ) {
        char buf[40];
        ss << std::string( buf, std::to_chars( buf, buf + sizeof( buf ), *r ).ptr );
    } else if ( const auto* i = std::get_if<int>( &v ) ) {
        ss << *i;
    } else if ( const auto* b = std::get_if<bool>( &v ) ) {
        ss << ( *b ? "true" : "false" );
    } else if ( const auto* s = std::get_if<std::string>( &v ) ) {
        ss << *s;
    } else if ( const auto* c = std::get_if<PHOENIX::Type::complex>( &v ) ) {
        ss << std::setprecision( std::numeric_limits<PHOENIX::Type::real>::max_digits10 )
           << "(" << c->real() << ", " << c->imag() << ")";
    }
    return ss.str();
}

}

namespace PHOENIX {

void SystemParameters::resolveActiveSystem( int argc, char** argv ) {
    std::string selected;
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
    for ( int flag = 0; flag < argc; ++flag ) {
        if ( !argv[flag] || std::string( argv[flag] ) != "--system" ) continue;
        int i = flag + 1;
        if ( i >= argc ) continue;
        const std::string block_name = argv[i] ? argv[i] : "";
        ++i;
        if ( !block_name.empty() && block_name != system_name &&
             block_name != system_source && block_name != System::activeSystemSourceName() )
            continue;

        for ( ; i < argc; ) {
            const std::string key = argv[i] ? argv[i] : "";
            if ( isSeparator( argv[i] ) ) { ++i; continue; }
            if ( !key.empty() && key[0] == '-' ) break;

            const int pi = doc.findParameter( key );
            if ( pi < 0 ) {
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
    const std::map<std::string, int> previous = guard_defines;
    evaluateSystemGuards();

    if ( previous == guard_defines ) return false;

    for ( const auto& [name, value] : guard_defines ) {
        const auto it = previous.find( name );
        if ( it == previous.end() || it->second != value )
            print::info( "Guard '" + name + "' -> " + std::to_string( value ) );
    }
    return true;
}

void SystemParameters::buildEnvelopeRegistry( int, char** ) {
    const System::SystemDocument& doc = System::activeDocument();
    envelope_registry.build( doc );
}

void SystemParameters::parseEnvelopeSlots( int argc, char** argv ) {
    std::vector<std::string> order;
    std::unordered_map<std::string, std::vector<std::string>> blocks;

    for ( int i = 1; i < argc; ++i ) {
        const std::string tok = argv[i] ? argv[i] : "";
        if ( tok != "--envelope" ) continue;

        if ( i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '-' || argv[i + 1][0] == '\0' )
            throw std::runtime_error( "--envelope requires a declared slot name." );
        const std::string spec = argv[i + 1];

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

        for ( const std::string& slot : slots ) {
            auto& toks = blocks[slot];
            toks.push_back( "--" + slot );
            for ( int j = i + 2; j < argc; ++j ) {
                const std::string t = argv[j] ? argv[j] : "";
                if ( t == "--envelope" ) break;
                toks.push_back( t );
            }
        }
        ++i;
    }

    for ( const std::string& slot : order ) {
        std::vector<std::string> storage;
        storage.push_back( "phoenix" );
        for ( const std::string& t : blocks[slot] ) storage.push_back( t );

        std::vector<char*> ptrs;
        ptrs.reserve( storage.size() );
        for ( std::string& s : storage ) ptrs.push_back( s.data() );

        Envelope::setUnitSystem( unitsReady() ? &units() : nullptr );
        Envelope parsed = Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, true );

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
        if ( d.derived_formula ) continue;
        const auto it = system_values.find( d.name );
        if ( it == system_values.end() ) continue;
        ss << " " << d.name << " " << formatValue( it->second );
    }
    ss << "\n";
    return ss.str();
}

}
