/**
 * @file parser_attributes.cpp
 * @brief Attribute and value helpers of the `.system` parser: attribute tokenising, range bounds, quote stripping and default-value tokens.
 */

#include "system/definition/detail/parser_internal.hpp"

#include "misc/string_util.hpp"

#include <cctype>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::System::detail {

std::vector<std::string> splitAttrs( const std::string& raw ) {
    std::vector<std::string> out;
    const std::string s = Str::trim( raw );
    std::size_t i = 0;
    while ( i < s.size() ) {
        while ( i < s.size() && std::isspace( static_cast<unsigned char>( s[i] ) ) ) ++i;
        if ( i >= s.size() ) break;
        if ( s[i] == '"' || s[i] == '\'' ) {
            const char quote = s[i++];
            std::string v;
            while ( i < s.size() && s[i] != quote ) {
                if ( s[i] == '\\' && i + 1 < s.size() ) { v.push_back( s[i + 1] ); i += 2; continue; }
                v.push_back( s[i] );
                ++i;
            }
            if ( i < s.size() ) ++i;
            out.push_back( std::move( v ) );
        } else {
            std::size_t j = i;
            while ( j < s.size() && !std::isspace( static_cast<unsigned char>( s[j] ) ) ) ++j;
            out.push_back( s.substr( i, j - i ) );
            i = j;
        }
    }
    return out;
}

bool parseBound( const std::string& text, double& out ) {
    std::string t = Str::toLower( Str::trim( text ) );
    if ( t == "inf" || t == "+inf" || t == "infinity" || t == "+infinity" ) {
        out = std::numeric_limits<double>::infinity();
        return true;
    }
    if ( t == "-inf" || t == "-infinity" ) {
        out = -std::numeric_limits<double>::infinity();
        return true;
    }
    char* end = nullptr;
    out = std::strtod( t.c_str(), &end );
    return end != t.c_str() && *end == '\0';
}

std::string stripQuotes( std::string s ) {
    s = Str::trim( s );
    if ( s.size() >= 2 && ( ( s.front() == '"' && s.back() == '"' ) || ( s.front() == '\'' && s.back() == '\'' ) ) )
        s = s.substr( 1, s.size() - 2 );
    return s;
}

std::string takeValueToken( const std::string& s, std::string& rest ) {
    std::size_t i = 0;
    while ( i < s.size() && std::isspace( static_cast<unsigned char>( s[i] ) ) ) ++i;
    if ( i >= s.size() ) { rest.clear(); return {}; }
    if ( s[i] == '"' || s[i] == '\'' ) {
        const char quote = s[i];
        std::size_t j = i + 1;
        std::string v;
        while ( j < s.size() && s[j] != quote ) {
            if ( s[j] == '\\' && j + 1 < s.size() ) { v.push_back( s[j + 1] ); j += 2; continue; }
            v.push_back( s[j] );
            ++j;
        }
        if ( j < s.size() ) ++j;
        rest = s.substr( j );
        return v;
    }
    std::size_t j = i;
    while ( j < s.size() && !std::isspace( static_cast<unsigned char>( s[j] ) )
            && s[j] != '[' && s[j] != '{' && s[j] != '(' ) {
        ++j;
    }
    const std::string v = s.substr( i, j - i );
    rest = s.substr( j );
    return v;
}

}
