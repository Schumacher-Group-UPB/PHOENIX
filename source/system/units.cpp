#include "system/units.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <limits>
#include <sstream>

namespace PHOENIX::Units {

namespace {

// SI base-unit factors for the hardcoded table. Length pivots on the metre,
// time on the second, mass on the kilogram, energy on the joule, charge on the
// coulomb, temperature on the kelvin, angle on the radian.
constexpr double kPi = 3.14159265358979323846;

struct StdUnit {
    const char* name;
    Dim         dim;
    double      factor; // to the SI base of `dim`
};

// Keep the aliases together: a lookup scans linearly (table is tiny).
const StdUnit kStandard[] = {
    // length
    { "m", Dim::Length, 1.0 },
    { "km", Dim::Length, 1.0e3 },
    { "dm", Dim::Length, 1.0e-1 },
    { "cm", Dim::Length, 1.0e-2 },
    { "mm", Dim::Length, 1.0e-3 },
    { "um", Dim::Length, 1.0e-6 },
    { "mum", Dim::Length, 1.0e-6 },
    { "micron", Dim::Length, 1.0e-6 },
    { "nm", Dim::Length, 1.0e-9 },
    { "pm", Dim::Length, 1.0e-12 },
    { "fm", Dim::Length, 1.0e-15 },
    { "ang", Dim::Length, 1.0e-10 },
    { "angstrom", Dim::Length, 1.0e-10 },
    { "in", Dim::Length, 0.0254 },
    { "inch", Dim::Length, 0.0254 },
    // time
    { "s", Dim::Time, 1.0 },
    { "ms", Dim::Time, 1.0e-3 },
    { "us", Dim::Time, 1.0e-6 },
    { "ns", Dim::Time, 1.0e-9 },
    { "ps", Dim::Time, 1.0e-12 },
    { "fs", Dim::Time, 1.0e-15 },
    { "as", Dim::Time, 1.0e-18 },
    { "min", Dim::Time, 60.0 },
    { "h", Dim::Time, 3600.0 },
    { "hr", Dim::Time, 3600.0 },
    { "day", Dim::Time, 86400.0 },
    // mass
    { "kg", Dim::Mass, 1.0 },
    { "g", Dim::Mass, 1.0e-3 },
    { "mg", Dim::Mass, 1.0e-6 },
    { "ug", Dim::Mass, 1.0e-9 },
    { "ng", Dim::Mass, 1.0e-12 },
    { "pg", Dim::Mass, 1.0e-15 },
    { "t", Dim::Mass, 1.0e3 },
    { "lb", Dim::Mass, 0.45359237 },
    { "amu", Dim::Mass, 1.66053906660e-27 },
    { "me", Dim::Mass, 9.1093837015e-31 },
    // energy
    { "J", Dim::Energy, 1.0 },
    { "mJ", Dim::Energy, 1.0e-3 },
    { "uJ", Dim::Energy, 1.0e-6 },
    { "nJ", Dim::Energy, 1.0e-9 },
    { "pJ", Dim::Energy, 1.0e-12 },
    { "kJ", Dim::Energy, 1.0e3 },
    { "MJ", Dim::Energy, 1.0e6 },
    { "eV", Dim::Energy, 1.602176634e-19 },
    { "meV", Dim::Energy, 1.602176634e-22 },
    { "ueV", Dim::Energy, 1.602176634e-25 },
    { "keV", Dim::Energy, 1.602176634e-16 },
    { "MeV", Dim::Energy, 1.602176634e-13 },
    { "GeV", Dim::Energy, 1.602176634e-10 },
    // charge
    { "C", Dim::Charge, 1.0 },
    { "mC", Dim::Charge, 1.0e-3 },
    { "uC", Dim::Charge, 1.0e-6 },
    { "nC", Dim::Charge, 1.0e-9 },
    { "pC", Dim::Charge, 1.0e-12 },
    { "e", Dim::Charge, 1.602176634e-19 },
    // temperature
    { "K", Dim::Temperature, 1.0 },
    { "mK", Dim::Temperature, 1.0e-3 },
    { "uK", Dim::Temperature, 1.0e-6 },
    // angle
    { "rad", Dim::Angle, 1.0 },
    { "mrad", Dim::Angle, 1.0e-3 },
    { "urad", Dim::Angle, 1.0e-6 },
    { "deg", Dim::Angle, kPi / 180.0 },
    { "degree", Dim::Angle, kPi / 180.0 },
};

std::string trim( const std::string& s ) {
    std::size_t a = 0, b = s.size();
    while ( a < b && std::isspace( (unsigned char)s[a] ) ) ++a;
    while ( b > a && std::isspace( (unsigned char)s[b - 1] ) ) --b;
    return s.substr( a, b - a );
}

// k when `factor` is EXACTLY the double 10^k, else false. The comparison is
// against the C library's own decimal parse of "1e<k>", so it accepts precisely
// the values the SI table stores (1e-6, 1e-3, ...) and never a near-miss.
bool powerOfTenExponent( double factor, int& k ) {
    if ( !( factor > 0.0 ) || !std::isfinite( factor ) ) return false;
    const double l = std::log10( factor );
    const double r = std::round( l );
    if ( std::fabs( l - r ) > 1e-9 ) return false;
    const int cand = int( r );
    const std::string literal = "1e" + std::to_string( cand );
    if ( std::strtod( literal.c_str(), nullptr ) != factor ) return false;
    k = cand;
    return true;
}

// Shift the decimal point of a plain decimal literal by `shift` places and
// convert the result exactly once. The shift is applied to the DECIMAL (the
// digit string and the base-10 exponent) before any binary conversion, so
// `0.02mm` (shift +3) becomes the integer 20 with no round-off. Returns false
// for anything that is not a plain decimal literal (e.g. a hex float) and for
// an out-of-range result; the caller then falls back to a floating multiply.
bool shiftedDecimalToDouble( const std::string& literal, int shift, double& out ) {
    std::size_t i = 0;
    bool negative = false;
    if ( i < literal.size() && ( literal[i] == '+' || literal[i] == '-' ) ) {
        negative = ( literal[i] == '-' );
        ++i;
    }
    std::string digits;
    int  frac = 0; // digits after the decimal point
    bool dot  = false;
    for ( ; i < literal.size(); ++i ) {
        const char c = literal[i];
        if ( std::isdigit( (unsigned char)c ) ) {
            digits += c;
            if ( dot ) ++frac;
        } else if ( c == '.' && !dot ) {
            dot = true;
        } else {
            break;
        }
    }
    if ( digits.empty() ) return false;
    int exp10 = 0;
    if ( i < literal.size() && ( literal[i] == 'e' || literal[i] == 'E' ) ) {
        ++i;
        int esign = 1;
        if ( i < literal.size() && ( literal[i] == '+' || literal[i] == '-' ) ) {
            if ( literal[i] == '-' ) esign = -1;
            ++i;
        }
        if ( i >= literal.size() || !std::isdigit( (unsigned char)literal[i] ) ) return false;
        long e = 0;
        while ( i < literal.size() && std::isdigit( (unsigned char)literal[i] ) ) {
            e = e * 10 + ( literal[i] - '0' );
            if ( e > 100000 ) return false;
            ++i;
        }
        exp10 = int( esign * e );
    }
    if ( i != literal.size() ) return false; // trailing garbage / hex float
    const std::string shifted =
        ( negative ? "-" : "" ) + digits + "e" + std::to_string( long( exp10 ) - frac + shift );
    // strtod on a plain decimal is correctly rounded (both the MSVC UCRT and
    // glibc guarantee it), and the shift above already happened in base 10.
    const char* begin = shifted.c_str();
    char*       end   = nullptr;
    const double v = std::strtod( begin, &end );
    if ( end != begin + shifted.size() || !std::isfinite( v ) ) return false;
    out = v;
    return true;
}

// The shortest decimal with <= 15 significant digits that is within a few ulps
// of `v`. A non-power-of-ten ratio (0.0254 / 1e-6) lands a few ulps off the
// clean value; snapping keeps `1in` at exactly 25400 mum without inventing
// precision beyond what a double can hold.
double snapToShortestDecimal( long double v ) {
    const double d = double( v );
    if ( !std::isfinite( d ) || d == 0.0 ) return d;
    const long double tolerance =
        4.0L * std::fabs( (long double)d ) * std::numeric_limits<double>::epsilon();
    std::ostringstream ss;
    for ( int sig = 1; sig <= 15; ++sig ) {
        ss.str( std::string() );
        ss.clear();
        ss << std::setprecision( sig ) << d;
        const double cand = std::strtod( ss.str().c_str(), nullptr );
        if ( std::fabs( (long double)cand - v ) <= tolerance ) return cand;
    }
    return d;
}

// `1` alone (dimensionless) or a compound expression built from unit tokens.
// Grammar: term (('*'|'/') term)* ; term := '1' | ident ['^' int].
// `text` must already be trimmed and non-empty.
bool parseExprImpl( const UnitSystem& us, const std::string& text, UnitExpr& out, std::string& err ) {
    UnitExpr result;
    result.text = text;
    std::size_t i = 0;
    bool first = true;
    int  sign  = 1;
    while ( i < text.size() ) {
        while ( i < text.size() && std::isspace( (unsigned char)text[i] ) ) ++i;
        if ( i >= text.size() ) break;

        if ( !first ) {
            const char op = text[i];
            if ( op == '*' ) { sign = 1; ++i; }
            else if ( op == '/' ) { sign = -1; ++i; }
            else { err = "expected '*' or '/' before '" + text.substr( i ) + "'"; return false; }
            while ( i < text.size() && std::isspace( (unsigned char)text[i] ) ) ++i;
        }
        first = false;

        // A literal `1` contributes nothing (used by `1/mum^2`).
        if ( text[i] == '1' && ( i + 1 >= text.size() || std::isspace( (unsigned char)text[i + 1] )
                                 || text[i + 1] == '*' || text[i + 1] == '/' ) ) {
            ++i;
            continue;
        }

        // Identifier token.
        const std::size_t start = i;
        while ( i < text.size() && ( std::isalnum( (unsigned char)text[i] ) || text[i] == '_' ) ) ++i;
        if ( i == start ) { err = "invalid unit expression '" + text + "'"; return false; }
        const std::string name = text.substr( start, i - start );

        UnitExpr unit;
        if ( !us.unitExpr( name, unit ) ) { err = "unknown unit '" + name + "'"; return false; }

        int exponent = 1;
        if ( i < text.size() && text[i] == '^' ) {
            ++i;
            int esign = 1;
            if ( i < text.size() && ( text[i] == '-' || text[i] == '+' ) ) { if ( text[i] == '-' ) esign = -1; ++i; }
            if ( i >= text.size() || !std::isdigit( (unsigned char)text[i] ) ) { err = "expected an integer exponent after '^'"; return false; }
            int e = 0;
            while ( i < text.size() && std::isdigit( (unsigned char)text[i] ) ) { e = e * 10 + ( text[i] - '0' ); ++i; }
            exponent = esign * e;
        }

        const int eff = sign * exponent;
        for ( int d = 0; d < kDimCount; ++d )
            result.dims.e[(std::size_t)d] += eff * unit.dims.e[(std::size_t)d];
        result.siFactor *= std::pow( unit.siFactor, (double)eff );
    }
    out = result;
    return true;
}

} // namespace

const char* dimensionName( Dim d ) {
    switch ( d ) {
        case Dim::Length:      return "length";
        case Dim::Time:        return "time";
        case Dim::Mass:        return "mass";
        case Dim::Energy:      return "energy";
        case Dim::Charge:      return "charge";
        case Dim::Temperature: return "temperature";
        case Dim::Angle:       return "angle";
    }
    return "?";
}

bool dimensionFromName( const std::string& name, Dim& out ) {
    std::string n;
    n.reserve( name.size() );
    for ( char c : name ) n.push_back( (char)std::tolower( (unsigned char)c ) );
    if ( n == "length" )      { out = Dim::Length; return true; }
    if ( n == "time" )        { out = Dim::Time; return true; }
    if ( n == "mass" )        { out = Dim::Mass; return true; }
    if ( n == "energy" )      { out = Dim::Energy; return true; }
    if ( n == "charge" )      { out = Dim::Charge; return true; }
    if ( n == "temperature" ) { out = Dim::Temperature; return true; }
    if ( n == "angle" )       { out = Dim::Angle; return true; }
    return false;
}

bool DimVec::dimensionless() const {
    for ( int v : e )
        if ( v != 0 ) return false;
    return true;
}

std::string DimVec::toString() const {
    std::ostringstream oss;
    bool any = false;
    for ( int d = 0; d < kDimCount; ++d ) {
        const int v = e[(std::size_t)d];
        if ( v == 0 ) continue;
        if ( any ) oss << '*';
        oss << dimensionName( (Dim)d );
        if ( v != 1 ) oss << '^' << v;
        any = true;
    }
    return any ? oss.str() : std::string( "1" );
}

UnitSystem::UnitSystem() {
    for ( const StdUnit& u : kStandard ) {
        UnitExpr e;
        e.dims.e[(std::size_t)u.dim] = 1;
        e.siFactor = u.factor;
        e.text = u.name;
        table_.emplace_back( u.name, std::move( e ) );
    }
    // SI base defaults: m, s, kg, J, C, K, rad.
    const Dim defaults[kDimCount] = { Dim::Length, Dim::Time, Dim::Mass, Dim::Energy, Dim::Charge, Dim::Temperature, Dim::Angle };
    const char* names[kDimCount] = { "m", "s", "kg", "J", "C", "K", "rad" };
    for ( int d = 0; d < kDimCount; ++d ) {
        UnitExpr e;
        e.dims.e[(std::size_t)defaults[d]] = 1;
        e.siFactor = 1.0;
        e.text = names[d];
        // Fetch the real factor from the table so it is never duplicated.
        UnitExpr t;
        if ( lookup( names[d], t ) ) e.siFactor = t.siFactor;
        base_[(std::size_t)defaults[d]] = std::move( e );
    }
}

bool UnitSystem::lookup( const std::string& name, UnitExpr& out ) const {
    for ( const auto& [n, e] : table_ )
        if ( n == name ) { out = e; return true; }
    return false;
}

bool UnitSystem::hasUnit( const std::string& name ) const {
    UnitExpr tmp;
    return lookup( name, tmp );
}

std::optional<UnitExpr> UnitSystem::parse( const std::string& text, std::string& err ) const {
    const std::string t = trim( text );
    if ( t.empty() ) { err = "empty unit"; return std::nullopt; }
    // A single known token is by far the common case.
    UnitExpr direct;
    if ( lookup( t, direct ) ) return direct;
    UnitExpr out;
    if ( !parseExprImpl( *this, t, out, err ) ) return std::nullopt;
    return out;
}

bool UnitSystem::setBaseUnit( const std::string& dimension, const std::string& unit, std::string& err ) {
    Dim d;
    if ( !dimensionFromName( dimension, d ) ) { err = "unknown dimension '" + dimension + "'"; return false; }
    UnitExpr u;
    if ( !lookup( unit, u ) ) { err = "unknown unit '" + unit + "'"; return false; }
    DimVec want;
    want.e[(std::size_t)d] = 1;
    if ( u.dims != want ) { err = "unit '" + unit + "' is not a " + dimensionName( d ) + " unit"; return false; }
    base_[(std::size_t)d] = u;
    return true;
}

bool UnitSystem::addCustomUnit( const std::string& name, double factor, const std::string& ref, std::string& err ) {
    if ( name.empty() ) { err = "empty custom unit name"; return false; }
    UnitExpr r;
    auto parsed = parse( ref, err );
    if ( !parsed ) { err = "custom unit '" + name + "': " + err; return false; }
    r = *parsed;
    r.siFactor *= factor;
    r.text = name;
    // Override an existing token or append a new one.
    for ( auto& [n, e] : table_ )
        if ( n == name ) { e = r; return true; }
    table_.emplace_back( name, std::move( r ) );
    return true;
}

bool parseQuantity( const UnitSystem& us, const std::string& text, const UnitExpr& expected,
                    double& out, std::string& err, Conversion* conv ) {
    const std::string t = trim( text );
    if ( t.empty() ) { err = "empty value"; return false; }

    const char* begin = t.c_str();
    char*       end   = nullptr;
    const double number = std::strtod( begin, &end );
    if ( end == begin ) { err = "'" + t + "' is not a number"; return false; }

    const std::string suffix = trim( t.substr( (std::size_t)( end - begin ) ) );
    if ( suffix.empty() ) {
        if ( conv ) {
            conv->applied = false;
            conv->input = text;
            conv->inputValue = number;
            conv->outputValue = number;
            conv->expectedText = expected.toString();
            conv->factor = 1.0;
        }
        out = number;
        return true;
    }

    UnitExpr se;
    auto parsed = us.parse( suffix, err );
    if ( !parsed ) return false;
    se = *parsed;
    if ( se.dims != expected.dims ) {
        err = "unit mismatch: expected " + expected.toString() + " (" + expected.dims.toString()
            + "), got " + se.toString() + " (" + se.dims.toString() + ")";
        return false;
    }
    const double factor = se.siFactor / expected.siFactor;
    // Exact path for power-of-ten unit pairs: shift the decimal point of the
    // literal magnitude by the difference of the two exponents and convert once,
    // so `0.02mm` is exactly 20 and not 19.999999999999996. Otherwise multiply
    // the ratio in long double and snap to the shortest decimal that is still
    // within a few ulps: a factor like 0.0254 has no exact binary form, but the
    // physical value (one inch) is a clean decimal.
    int k_suffix = 0, k_expected = 0;
    bool exact = false;
    if ( powerOfTenExponent( se.siFactor, k_suffix ) && powerOfTenExponent( expected.siFactor, k_expected ) ) {
        const std::string literal = t.substr( 0, (std::size_t)( end - begin ) );
        exact = shiftedDecimalToDouble( literal, k_suffix - k_expected, out );
    }
    if ( !exact )
        out = snapToShortestDecimal( (long double)number * ( (long double)se.siFactor / (long double)expected.siFactor ) );
    if ( conv ) {
        conv->applied = true;
        conv->input = text;
        conv->inputValue = number;
        conv->unitText = suffix;
        conv->outputValue = out;
        conv->expectedText = expected.toString();
        conv->factor = factor;
    }
    return true;
}

std::string formatNumber( double v ) {
    std::ostringstream ss;
    ss << std::setprecision( 12 ) << v;
    return ss.str();
}

} // namespace PHOENIX::Units
