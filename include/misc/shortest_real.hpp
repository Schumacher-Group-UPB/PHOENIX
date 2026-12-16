#pragma once

/**
 * @file shortest_real.hpp
 * @brief Stream facet that prints floating-point values as their shortest round-trip text.
 */

#include <algorithm>
#include <charconv>
#include <cmath>
#include <locale>
#include <ostream>
#include <string>

namespace PHOENIX {

/**
 * @brief Number formatter that prints a floating-point value as the shortest decimal text that parses back to the same value.
 * The stream's precision and width are ignored for floating-point values; integers and strings are unaffected.
 */
class ShortestRealPut : public std::num_put<char> {
   protected:
    /**
     * @brief Writes a double as its shortest round-trip text; non-finite values keep the default spelling.
     * @param[in] out [iter_type] Output position.
     * @param[in,out] str [std::ios_base&] Stream whose flags the default formatter reads for non-finite values.
     * @param[in] fill [char] Fill character used by the default formatter.
     * @param[in] value [double] Value to print.
     * @return [iter_type] Position after the written text.
     */
    iter_type do_put( iter_type out, std::ios_base& str, char fill, double value ) const override {
        if ( !std::isfinite( value ) ) return std::num_put<char>::do_put( out, str, fill, value );
        char       buf[40];
        const auto end = std::to_chars( buf, buf + sizeof( buf ), value ).ptr;
        return std::copy( buf, end, out );
    }
};

/**
 * @brief Formats @p value as the shortest decimal text that parses back to the same value.
 * @param[in] value [double] Value to format; non-finite values print as `inf`, `-inf` or `nan`.
 * @return [std::string] Text such as `60`, `0.155` or `1e-07`.
 */
inline std::string shortestReal( double value ) {
    char       buf[40];
    const auto end = std::to_chars( buf, buf + sizeof( buf ), value ).ptr;
    return std::string( buf, end );
}

/**
 * @brief Makes @p os print floating-point values as shortest round-trip text, so `0.1` is never written as `0.10000000000000001`.
 * @param[in,out] os [std::ostream&] Stream to configure.
 */
inline void useShortestReals( std::ostream& os ) {
    os.imbue( std::locale( os.getloc(), new ShortestRealPut ) );
}

}
