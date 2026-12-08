/**
 * @file zone_runstring.cpp
 * @brief The `--zone` text grammar: parsing of the three spellings and writing of resolved zones.
 */

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <sstream>

#include "system/zone_spec.hpp"

namespace PHOENIX::Zones {

namespace {

/**
 * @brief Parses the factor token `x<2^l>` into a level.
 * @param[in] token [const std::string&] Token such as `x4`.
 * @throws ZoneError When the token is not `x` plus a power of two between 2 and 2^kMaxZoneLevel.
 * @return [int] The level `l`.
 */
int parseLevel( const std::string& token ) {
    const std::string hint = " (expected x2, x4, x8, ... up to x" + std::to_string( 1 << kMaxZoneLevel ) + ")";
    if ( token.size() < 2 || ( token[0] != 'x' && token[0] != 'X' ) )
        throw ZoneError( "--zone: '" + token + "' is not a refinement factor" + hint + "." );
    long factor = 0;
    for ( std::size_t i = 1; i < token.size(); ++i ) {
        if ( token[i] < '0' || token[i] > '9' || factor > 1000 )
            throw ZoneError( "--zone: '" + token + "' is not a refinement factor" + hint + "." );
        factor = factor * 10 + ( token[i] - '0' );
    }
    if ( factor < 2 || ( factor & ( factor - 1 ) ) != 0 )
        throw ZoneError( "--zone: the factor must be a power of two >= 2, got '" + token + "'" + hint + "." );
    int level = 0;
    while ( ( 1L << level ) < factor ) ++level;
    if ( level > kMaxZoneLevel )
        throw ZoneError( "--zone: '" + token + "' exceeds the finest supported level" + hint + "." );
    return level;
}

/**
 * @brief Parses an integer cell index.
 * @param[in] what [const std::string&] Name for the error message.
 * @param[in] token [const std::string&] Token to parse.
 * @throws ZoneError When the token is not an integer.
 * @return [int] The value.
 */
int parseCell( const std::string& what, const std::string& token ) {
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol( token.c_str(), &end, 10 );
    if ( token.empty() || *end != '\0' || errno != 0 || v < -1000000000L || v > 1000000000L )
        throw ZoneError( "--zone cells: " + what + " must be an integer number of base cells, got '" + token + "'." );
    return int( v );
}

/**
 * @brief Plain-number quantity reader used when none is supplied.
 * @param[in] what [const std::string&] Name for the error message.
 * @param[in] token [const std::string&] Token to parse.
 * @throws ZoneError When the token is not a number.
 * @return [double] The value.
 */
double parsePlain( const std::string& what, const std::string& token ) {
    char* end = nullptr;
    const double v = std::strtod( token.c_str(), &end );
    if ( token.empty() || *end != '\0' )
        throw ZoneError( "--zone pos: " + what + " must be a number, got '" + token + "'." );
    return v;
}


/**
 * @brief Parses the options after `auto x<2^l>` into a request.
 * @param[in] tokens [const std::vector<std::string>&] All tokens after `--zone`; the options start at index 2.
 * @param[in,out] r [ZoneRequest&] Request whose `core`, `margin`, `min_cells` and `max_cells` are set.
 * @throws ZoneError When an option is unknown, repeated, lacks its value or the value is out of range.
 */
void parseAutoOptions( const std::vector<std::string>& tokens, ZoneRequest& r ) {
    bool seen[4] = { false, false, false, false };
    const auto number = [&]( const std::string& key, const std::string& token, bool integer ) {
        char* end = nullptr;
        const double v = std::strtod( token.c_str(), &end );
        if ( token.empty() || *end != '\0' || !std::isfinite( v ) || ( integer && v != std::floor( v ) ) )
            throw ZoneError( "--zone auto " + key + ": expected " + ( integer ? "an integer number of base cells" : "a number" ) + ", got '" + token + "'." );
        return v;
    };
    for ( std::size_t i = 2; i < tokens.size(); i += 2 ) {
        const std::string& key = tokens[i];
        const int slot = key == "core" ? 0 : key == "margin" ? 1 : key == "min" ? 2 : key == "max" ? 3 : -1;
        if ( slot < 0 )
            throw ZoneError( "--zone auto: unknown option '" + key + "' (expected core <f>, margin <cells>, min <cells> or max <cells>)." );
        if ( seen[slot] ) throw ZoneError( "--zone auto: '" + key + "' is given twice." );
        if ( i + 1 >= tokens.size() ) throw ZoneError( "--zone auto " + key + " needs a value." );
        seen[slot] = true;
        const double v = number( key, tokens[i + 1], slot != 0 );
        if ( slot == 0 ) {
            if ( !( v > 0 ) ) throw ZoneError( "--zone auto core must be positive, got '" + tokens[i + 1] + "'." );
            r.core = v;
        } else if ( slot == 1 ) {
            if ( v < 0 || v > 1e6 ) throw ZoneError( "--zone auto margin must be a non-negative number of base cells, got '" + tokens[i + 1] + "'." );
            r.margin = int( v );
        } else {
            if ( v < 1 || v > 1e9 ) throw ZoneError( "--zone auto " + key + " must be at least 1 base cell, got '" + tokens[i + 1] + "'." );
            ( slot == 2 ? r.min_cells : r.max_cells ) = int( v );
        }
    }
    if ( r.min_cells > 0 && r.max_cells > 0 && r.max_cells < r.min_cells )
        throw ZoneError( "--zone auto: max (" + std::to_string( r.max_cells ) + ") is smaller than min (" + std::to_string( r.min_cells ) + ")." );
}

}

ZoneRequest parseZoneTokens( const std::vector<std::string>& tokens, const QuantityReader& reader ) {
    const QuantityReader read = reader ? reader : QuantityReader( parsePlain );
    ZoneRequest r;
    if ( tokens.empty() )
        throw ZoneError( "--zone needs a factor and a form: `x<2^l> cells <x0> <y0> <x1> <y1>`, `x<2^l> pos <X> <Y> width <W> <H>` or `auto x<2^l> [core <f>] [margin <cells>] [min <cells>] [max <cells>]`." );

    std::size_t i = 0;
    if ( tokens[0] == "auto" ) {
        if ( tokens.size() < 2 )
            throw ZoneError( "--zone auto needs a factor, e.g. `--zone auto x4`." );
        r.form = ZoneForm::Auto;
        r.level = parseLevel( tokens[1] );
        parseAutoOptions( tokens, r );
        return r;
    }

    r.level = parseLevel( tokens[i++] );
    if ( i >= tokens.size() )
        throw ZoneError( "--zone " + tokens[0] + " needs `cells <x0> <y0> <x1> <y1>` or `pos <X> <Y> width <W> <H>`." );

    const std::string form = tokens[i++];
    if ( form == "cells" ) {
        if ( tokens.size() != i + 4 )
            throw ZoneError( "--zone " + tokens[0] + " cells needs four base-cell values <x0> <y0> <x1> <y1> (end exclusive)." );
        r.form = ZoneForm::Cells;
        r.x0 = parseCell( "x0", tokens[i] );
        r.y0 = parseCell( "y0", tokens[i + 1] );
        r.x1 = parseCell( "x1", tokens[i + 2] );
        r.y1 = parseCell( "y1", tokens[i + 3] );
        return r;
    }
    if ( form == "pos" ) {
        if ( tokens.size() != i + 5 || tokens[i + 2] != "width" )
            throw ZoneError( "--zone " + tokens[0] + " pos needs `<X> <Y> width <W> <H>` (centre and full size in mum)." );
        r.form = ZoneForm::Pos;
        r.X = read( "pos X", tokens[i] );
        r.Y = read( "pos Y", tokens[i + 1] );
        r.W = read( "width W", tokens[i + 3] );
        r.H = read( "width H", tokens[i + 4] );
        return r;
    }
    throw ZoneError( "--zone " + tokens[0] + ": unknown form '" + form + "' (expected cells, pos or, as the first word, auto)." );
}

std::string describeZone( const Zone& z ) {
    std::ostringstream ss;
    ss << "x" << ( 1 << z.level ) << " cells " << z.x0 << " " << z.y0 << " " << z.x1 << " " << z.y1;
    return ss.str();
}

std::string formatZone( const Zone& z ) { return "--zone " + describeZone( z ); }

std::string formatZones( const std::vector<Zone>& zones ) {
    std::string out;
    for ( const Zone& z : zones ) out += formatZone( z ) + "\n";
    return out;
}

}
