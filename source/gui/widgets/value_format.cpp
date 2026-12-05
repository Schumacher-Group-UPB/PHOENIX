/**
 * @file value_format.cpp
 * @brief Unit labels and the shared number-format scheme of the GUI.
 */

#ifdef SFML_RENDER

#include "gui/widgets/value_format.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace PHOENIX::Gui {

const char* unitOf( Unit::Kind kind ) {
    switch ( kind ) {
        case Unit::Kind::Time:       return Unit::kPs;
        case Unit::Kind::Length:     return Unit::kUm;
        case Unit::Kind::Frequency:  return Unit::kPerPs;
        case Unit::Kind::WaveNumber: return Unit::kPerUm;
        case Unit::Kind::Fraction:   return "%";
        case Unit::Kind::Amplitude:
        case Unit::Kind::Count:
        case Unit::Kind::Generic:    return "";
    }
    return "";
}

std::string formatNumber( double v, const char* fmt ) {
    char buf[64];
    std::snprintf( buf, sizeof( buf ), fmt, v );
    return buf;
}

TimeScale timeScaleFor( double ps ) {
    const double a = std::strtod( formatNumber( std::fabs( ps ), "%.4g" ).c_str(), nullptr );
    if ( a >= 1e12 ) return { 1e-12, "s" };
    if ( a >= 1e9 )  return { 1e-9, "ms" };
    if ( a >= 1e6 )  return { 1e-6, "\xC2\xB5s" };
    if ( a >= 1e3 )  return { 1e-3, "ns" };
    if ( a != 0.0 && a < 0.1 ) return { 1e3, Unit::kFs };
    return { 1.0, Unit::kPs };
}

std::string formatTimeIn( double ps, const TimeScale& scale, bool with_unit ) {
    if ( !std::isfinite( ps ) ) return std::isnan( ps ) ? "nan" : ( ps > 0.0 ? "inf" : "-inf" );
    std::string text = formatNumber( ps * scale.factor, "%.4g" );
    if ( with_unit ) text += std::string( " " ) + scale.unit;
    return text;
}

std::string formatTimeProgress( double value_ps, double total_ps ) {
    const TimeScale scale = timeScaleFor( std::max( std::fabs( value_ps ), std::fabs( total_ps ) ) );
    return formatTimeIn( value_ps, scale, false ) + " / " + formatTimeIn( total_ps, scale );
}

std::string formatValue( double v, Unit::Kind kind, bool with_unit ) {
    if ( !std::isfinite( v ) ) return std::isnan( v ) ? "nan" : ( v > 0.0 ? "inf" : "-inf" );

    const char* unit = unitOf( kind );
    std::string text;
    switch ( kind ) {
        case Unit::Kind::Time:
            if ( with_unit ) return formatTimeIn( v, timeScaleFor( v ) );
            if ( v != 0.0 && std::fabs( v ) < 0.1 ) {
                text = formatNumber( v * 1000.0, "%.4g" );
                unit = Unit::kFs;
            } else {
                text = formatNumber( v, "%.4g" );
            }
            break;
        case Unit::Kind::Fraction:
            text = formatNumber( v * 100.0, "%.1f" );
            break;
        case Unit::Kind::Count:
            text = formatNumber( v, "%.0f" );
            break;
        case Unit::Kind::Amplitude:
        case Unit::Kind::Generic: {
            const double a = std::fabs( v );
            text = ( a != 0.0 && ( a < 1e-3 || a >= 1e5 ) ) ? formatNumber( v, "%.3e" ) : formatNumber( v, "%.4g" );
            break;
        }
        case Unit::Kind::Length:
        case Unit::Kind::Frequency:
        case Unit::Kind::WaveNumber:
            text = formatNumber( v, "%.4g" );
            break;
    }
    if ( with_unit && unit[0] != '\0' ) {
        if ( kind != Unit::Kind::Fraction ) text += ' ';
        text += unit;
    }
    return text;
}

std::string axisLabel( const char* quantity, const char* unit ) {
    std::string out = quantity ? quantity : "";
    if ( unit && unit[0] != '\0' ) out += std::string( " (" ) + unit + ")";
    return out;
}

std::string axisLabel( const char* quantity, Unit::Kind kind ) {
    return axisLabel( quantity, unitOf( kind ) );
}

std::string typesetUnit( const std::string& unit ) {
    static const char* const kDigits[] = { "\xE2\x81\xB0", "\xC2\xB9", "\xC2\xB2", "\xC2\xB3", "\xE2\x81\xB4",
                                           "\xE2\x81\xB5", "\xE2\x81\xB6", "\xE2\x81\xB7", "\xE2\x81\xB8", "\xE2\x81\xB9" };
    std::string out;
    for ( std::size_t i = 0; i < unit.size(); ++i ) {
        const char c = unit[i];
        if ( unit.compare( i, 3, "mum" ) == 0 && ( i == 0 || !std::isalpha( (unsigned char)unit[i - 1] ) ) &&
             ( i + 3 >= unit.size() || !std::isalpha( (unsigned char)unit[i + 3] ) ) ) {
            out += "\xC2\xB5\x6D";
            i += 2;
        } else if ( c == '*' ) {
            out += "\xC2\xB7";
        } else if ( c == '^' ) {
            std::size_t j = i + 1;
            if ( j < unit.size() && unit[j] == '-' ) {
                out += "\xE2\x81\xBB";
                ++j;
            }
            for ( ; j < unit.size() && std::isdigit( (unsigned char)unit[j] ); ++j ) out += kDigits[unit[j] - '0'];
            i = j - 1;
        } else {
            out += c;
        }
    }
    return out;
}

}

#endif
