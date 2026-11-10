/**
 * @file system_units.cpp
 * @brief Unit-aware parsing of CLI and system-parameter values.
 */

#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/system_document.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Strips leading and trailing whitespace.
 * @param[in] s [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string trim( const std::string& s ) {
    std::size_t a = 0, b = s.size();
    while ( a < b && std::isspace( (unsigned char)s[a] ) ) ++a;
    while ( b > a && std::isspace( (unsigned char)s[b - 1] ) ) --b;
    return s.substr( a, b - a );
}

}

void SystemParameters::buildUnitSystem() {
    units_ = Units::UnitSystem();
    units_ready_ = true;

    const System::SystemDocument& doc = System::activeDocument();
    for ( const std::string& raw : doc.unit_decls ) {
        const std::string line = trim( raw );
        if ( line.empty() ) continue;
        const std::size_t colon = line.find( ':' );
        const std::size_t eq    = line.find( '=' );
        std::string err;

        const bool is_base = colon != std::string::npos && ( eq == std::string::npos || colon < eq );
        if ( is_base ) {
            const std::string dim  = trim( line.substr( 0, colon ) );
            const std::string unit = trim( line.substr( colon + 1 ) );
            if ( !units_.setBaseUnit( dim, unit, err ) )
                throw std::runtime_error( "-- Units -- '" + line + "': " + err );
        } else if ( eq != std::string::npos ) {
            const std::string name = trim( line.substr( 0, eq ) );
            const std::string rest = trim( line.substr( eq + 1 ) );
            char*       end    = nullptr;
            const double factor = std::strtod( rest.c_str(), &end );
            if ( end == rest.c_str() ) 
                throw std::runtime_error( "-- Units -- '" + line + "': expected a factor before the reference unit" );
            const std::string ref = trim( rest.substr( (std::size_t)( end - rest.c_str() ) ) );
            if ( !units_.addCustomUnit( name, factor, ref, err ) )
                throw std::runtime_error( "-- Units -- '" + line + "': " + err );
        } else {
            throw std::runtime_error( "-- Units -- '" + line
                                      + "': expected '<dimension> : <unit>' or '<name> = <factor> <unit-expr>'" );
        }
    }
}

Type::real SystemParameters::parseQuantityIn( const std::string& text, const std::string& expectedUnit,
                                              const std::string& label ) {
    if ( !units_ready_ ) return (Type::real)std::strtod( text.c_str(), nullptr );

    std::string     err;
    Units::UnitExpr expected;
    auto            parsed = units_.parse( expectedUnit, err );
    if ( !parsed ) {
        return (Type::real)std::strtod( text.c_str(), nullptr );
    }
    expected = *parsed;

    double            out = 0.0;
    Units::Conversion conv;
    if ( !Units::parseQuantity( units_, text, expected, out, err, &conv ) )
        throw std::runtime_error( err );

    if ( conv.applied ) {
        PHOENIX::print::info( "Unit conversion: " + label + " = " + conv.input + "  ->  "
                                  + Units::formatNumber( out ) + " " + expected.toString()
                                  + "  (x" + Units::formatNumber( conv.factor ) + ")",
                              PHOENIX::print::Style::Secondary );
    }
    return (Type::real)out;
}

Type::real SystemParameters::parseQuantityArg( const std::string& text, Units::Dim dim,
                                               const std::string& label ) {
    if ( !units_ready_ ) return (Type::real)std::strtod( text.c_str(), nullptr );
    return parseQuantityIn( text, units_.baseName( dim ), label );
}

ParamValue SystemParameters::parseSystemParameterValue( const System::ParameterDecl& decl,
                                                        const std::string&            text ) {
    switch ( decl.type.kind ) {
        case System::ScalarKind::Bool: {
            std::string t = text;
            for ( auto& c : t ) c = (char)std::tolower( (unsigned char)c );
            if ( t == "true" || t == "1" || t == "yes" || t == "on" )  return ParamValue{ true };
            if ( t == "false" || t == "0" || t == "no" || t == "off" ) return ParamValue{ false };
            return ParamValue{ std::strtol( text.c_str(), nullptr, 10 ) != 0 };
        }
        case System::ScalarKind::String:
            return ParamValue{ text };
        case System::ScalarKind::Numeric:
        default:
            if ( !decl.unit.empty() && units_ready_ )
                return ParamValue{ parseQuantityIn( text, decl.unit, decl.name ) };
            return ParamValue{ (Type::real)std::strtod( text.c_str(), nullptr ) };
    }
}

}
