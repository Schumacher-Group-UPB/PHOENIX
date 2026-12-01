/**
 * @file value_format.cpp
 * @brief Unit labels and the shared number-format scheme of the GUI.
 */

#ifdef SFML_RENDER

#include "gui/widgets/value_format.hpp"

#include <cmath>
#include <cstdio>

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

std::string formatValue( double v, Unit::Kind kind, bool with_unit ) {
    if ( !std::isfinite( v ) ) return std::isnan( v ) ? "nan" : ( v > 0.0 ? "inf" : "-inf" );

    const char* unit = unitOf( kind );
    std::string text;
    switch ( kind ) {
        case Unit::Kind::Time:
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

}

#endif
