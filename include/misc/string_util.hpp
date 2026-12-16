/**
 * @file string_util.hpp
 * @brief Shared ASCII string helpers: trimming, prefix/suffix tests, case folding, C-identifier tests.
 * All helpers are locale-independent in practice (the C locale is never changed) and operate on bytes.
 */

#pragma once
#include <cctype>
#include <cstddef>
#include <string>
#include <string_view>

namespace PHOENIX::Str {

/**
 * @brief Copy of @p s without leading or trailing whitespace.
 * Whitespace is the C-locale `std::isspace` set: space, `\t`, `\n`, `\v`, `\f`, `\r`.
 * @param[in] s [const std::string&] Text to trim.
 * @return [std::string] The trimmed copy; empty when @p s is all whitespace.
 */
inline std::string trim( const std::string& s ) {
    std::size_t a = 0, b = s.size();
    while ( a < b && std::isspace( static_cast<unsigned char>( s[a] ) ) ) ++a;
    while ( b > a && std::isspace( static_cast<unsigned char>( s[b - 1] ) ) ) --b;
    return s.substr( a, b - a );
}

/**
 * @brief Copy of @p s without leading or trailing blanks.
 * Unlike trim(), only space and `\t` are stripped; line terminators are kept.
 * @param[in] s [const std::string&] Text to trim.
 * @return [std::string] The trimmed copy; empty when @p s holds only blanks.
 */
inline std::string trimBlanks( const std::string& s ) {
    const std::size_t a = s.find_first_not_of( " \t" );
    if ( a == std::string::npos ) return {};
    const std::size_t b = s.find_last_not_of( " \t" );
    return s.substr( a, b - a + 1 );
}

/**
 * @brief True when @p s begins with @p prefix.
 * @param[in] s [std::string_view] Text to test.
 * @param[in] prefix [std::string_view] Candidate prefix; the empty string always matches.
 * @return [bool] Whether @p prefix is a prefix of @p s.
 */
inline bool startsWith( std::string_view s, std::string_view prefix ) {
    return s.substr( 0, prefix.size() ) == prefix;
}

/**
 * @brief True when @p s ends with @p suffix.
 * @param[in] s [std::string_view] Text to test.
 * @param[in] suffix [std::string_view] Candidate suffix; the empty string always matches.
 * @return [bool] Whether @p suffix is a suffix of @p s.
 */
inline bool endsWith( std::string_view s, std::string_view suffix ) {
    return s.size() >= suffix.size() && s.substr( s.size() - suffix.size() ) == suffix;
}

/**
 * @brief Lower-case copy of @p s, converting ASCII letters only.
 * @param[in] s [std::string] Text to convert (taken by value and returned).
 * @return [std::string] The lower-cased text.
 */
inline std::string toLower( std::string s ) {
    for ( char& c : s ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
    return s;
}

/**
 * @brief Upper-case copy of @p s, converting ASCII letters only.
 * @param[in] s [std::string] Text to convert (taken by value and returned).
 * @return [std::string] The upper-cased text.
 */
inline std::string toUpper( std::string s ) {
    for ( char& c : s ) c = static_cast<char>( std::toupper( static_cast<unsigned char>( c ) ) );
    return s;
}

/**
 * @brief True for a character that may begin a C identifier: an ASCII letter or `_`.
 * @param[in] c [char] Character to test.
 * @return [bool] Whether @p c may start an identifier.
 */
inline bool isIdentStart( char c ) { return std::isalpha( static_cast<unsigned char>( c ) ) || c == '_'; }

/**
 * @brief True for a character that may continue a C identifier: an ASCII letter, digit or `_`.
 * @param[in] c [char] Character to test.
 * @return [bool] Whether @p c may appear after the first identifier character.
 */
inline bool isIdentChar( char c ) { return std::isalnum( static_cast<unsigned char>( c ) ) || c == '_'; }

/**
 * @brief True when @p s is a plain C identifier.
 * Non-empty, first character per isIdentStart(), the rest per isIdentChar(); no `::` or `.`.
 * @param[in] s [std::string_view] Text to test.
 * @return [bool] Whether @p s is a C identifier.
 */
inline bool isIdentifier( std::string_view s ) {
    if ( s.empty() || !isIdentStart( s[0] ) ) return false;
    for ( char c : s )
        if ( !isIdentChar( c ) ) return false;
    return true;
}

}
