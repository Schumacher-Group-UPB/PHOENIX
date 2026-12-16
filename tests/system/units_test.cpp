/**
 * @file units_test.cpp
 * @brief Pins the SI unit grammar, quantity scaling, and the system file's unit declarations.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "system/units.hpp"
#include "system/definition/system_document.hpp"

using namespace PHOENIX::Units;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

/**
 * @brief Compares two values with a relative tolerance.
 * @param[in] a [double] First value.
 * @param[in] b [double] Second value.
 * @param[in] rel [double] Relative tolerance.
  * @return [bool] True when @p a and @p b agree within @p rel, relative to the larger of 1 and |@p b|.
 */
static bool near( double a, double b, double rel = 1e-9 ) {
    return std::fabs( a - b ) <= rel * std::max( 1.0, std::fabs( b ) );
}

/**
 * @brief Compares an optional unit expression's dimensions against the seven exponents.
 * Takes the exponents separately so the CHECK() macro never sees a top-level comma.
 * @param[in] u [const std::optional<UnitExpr>&] Unit expression to inspect.
 * @param[in] l [int] Expected length exponent.
 * @param[in] t [int] Expected time exponent.
 * @param[in] m [int] Expected mass exponent.
 * @param[in] e [int] Expected energy exponent.
 * @param[in] c [int] Expected charge exponent.
 * @param[in] k [int] Expected temperature exponent.
 * @param[in] a [int] Expected angle exponent.
  * @return [bool] True when @p u holds a value and its dimension vector equals the given exponents.
 */
static bool dimsAre( const std::optional<UnitExpr>& u, int l, int t, int m, int e, int c, int k, int a ) {
    if ( !u ) return false;
    return u->dims == DimVec{ { l, t, m, e, c, k, a } };
}

/**
 * @brief Builds the base units a bare number is read in and a suffixed value scaled into.
  * @return [UnitSystem] The unit system.
 */
static UnitSystem gpUnits() {
    UnitSystem us;
    std::string err;
    CHECK( us.setBaseUnit( "length", "mum", err ), "base length = mum" );
    CHECK( us.setBaseUnit( "time", "ps", err ), "base time = ps" );
    CHECK( us.setBaseUnit( "energy", "eV", err ), "base energy = eV" );
    return us;
}

/**
 * @brief Pins parsing of unit expressions: prefixes, exponents, products, and rejects.
 */
static void testUnitExprParsing() {
    std::printf( "-- unit: unit-expression parsing --\n" );
    UnitSystem   us = gpUnits();
    std::string  err;

    auto mum = us.parse( "mum", err );
    CHECK( mum.has_value(), "mum parses" );
    CHECK( dimsAre( mum, 1, 0, 0, 0, 0, 0, 0 ), "mum is length^1" );
    CHECK( mum && near( mum->siFactor, 1e-6 ), "mum = 1e-6 m" );

    auto mm = us.parse( "mm", err );
    CHECK( mm && near( mm->siFactor, 1e-3 ), "mm = 1e-3 m" );

    auto ps = us.parse( "ps", err );
    CHECK( dimsAre( ps, 0, 1, 0, 0, 0, 0, 0 ), "ps is time^1" );
    CHECK( ps && near( ps->siFactor, 1e-12 ), "ps = 1e-12 s" );

    auto inv = us.parse( "ps^-1", err );
    CHECK( inv.has_value(), "ps^-1 parses" );
    CHECK( dimsAre( inv, 0, -1, 0, 0, 0, 0, 0 ), "ps^-1 is time^-1" );
    CHECK( inv && near( inv->siFactor, 1e12 ), "ps^-1 = 1e12 /s" );

    auto e1 = us.parse( "eV*mum^2", err );
    CHECK( e1.has_value(), "eV*mum^2 parses" );
    CHECK( dimsAre( e1, 2, 0, 0, 1, 0, 0, 0 ), "eV*mum^2 = energy*length^2" );
    CHECK( e1 && near( e1->siFactor, 1.602176634e-19 * 1e-12 ), "eV*mum^2 factor" );

    auto e2 = us.parse( "ps^-1*mum^2", err );
    CHECK( dimsAre( e2, 2, -1, 0, 0, 0, 0, 0 ), "ps^-1*mum^2 dims" );

    auto e3 = us.parse( "1/mum^2", err );
    CHECK( dimsAre( e3, -2, 0, 0, 0, 0, 0, 0 ), "1/mum^2 = length^-2" );
    CHECK( e3 && near( e3->siFactor, 1e12 ), "1/mum^2 factor" );

    auto one = us.parse( "1", err );
    CHECK( one && one->dims.dimensionless(), "1 is dimensionless" );

    std::string bad;
    CHECK( !us.parse( "furlong", bad ).has_value(), "unknown unit rejected" );
    CHECK( !us.parse( "mum^", bad ).has_value(), "malformed exponent rejected" );

    UnitSystem full = us;
    std::string cerr;
    CHECK( full.addCustomUnit( "lattice", 2.0, "mum", cerr ), "custom unit defined" );
    auto lat = full.parse( "lattice", cerr );
    CHECK( lat && near( lat->siFactor, 2e-6 ), "custom unit = 2 mum" );
}

/**
 * @brief Pins quantity scaling from a suffix into the base unit, including exact decimal results.
 * Prefix factors are applied on the decimal rather than as a nearest-double product, so the
 * exact-equality checks below are meaningful; a non-power-of-ten factor such as the inch snaps
 * to the clean value.
 */
static void testQuantityScaling() {
    std::printf( "-- unit: quantity scaling --\n" );
    UnitSystem  us = gpUnits();
    std::string err;

    const auto lengthBase = us.baseExpr( Dim::Length );
    const auto timeBase   = us.baseExpr( Dim::Time );
    CHECK( near( lengthBase.siFactor, 1e-6 ), "length base is mum" );
    CHECK( near( timeBase.siFactor, 1e-12 ), "time base is ps" );

    double out = 0;
    Conversion conv;

    CHECK( parseQuantity( us, "100", lengthBase, out, err, &conv ), "bare length parses" );
    CHECK( near( out, 100.0 ) && !conv.applied, "bare number stays in base units" );

    CHECK( parseQuantity( us, "1mm", lengthBase, out, err, &conv ), "1mm parses" );
    CHECK( near( out, 1000.0 ), "1mm -> 1000 mum" );
    CHECK( out == 1000.0, "1mm -> exactly 1000 mum" );
    CHECK( conv.applied && conv.unitText == "mm" && near( conv.factor, 1000.0 ), "conversion recorded" );

    CHECK( parseQuantity( us, "0.5mm", lengthBase, out, err ), "0.5mm parses" );
    CHECK( near( out, 500.0 ), "0.5mm -> 500 mum" );
    CHECK( out == 500.0, "0.5mm -> exactly 500 mum" );

    CHECK( parseQuantity( us, "0.02mm", lengthBase, out, err ), "0.02mm parses" );
    CHECK( out == 20.0, "0.02mm -> exactly 20 mum" );

    CHECK( parseQuantity( us, "254mum", lengthBase, out, err ), "254mum parses" );
    CHECK( near( out, 254.0 ), "254mum -> 254 mum" );
    CHECK( out == 254.0, "254mum -> exactly 254 mum" );

    CHECK( parseQuantity( us, "1in", lengthBase, out, err ), "1in parses" );
    CHECK( out == 25400.0, "1in -> exactly 25400 mum" );

    CHECK( parseQuantity( us, "1ns", timeBase, out, err ), "1ns parses" );
    CHECK( near( out, 1000.0 ), "1ns -> 1000 ps" );

    CHECK( parseQuantity( us, "0.03ns", timeBase, out, err ), "0.03ns parses" );
    CHECK( out == 30.0, "0.03ns -> exactly 30 ps" );

    CHECK( parseQuantity( us, "1fs", timeBase, out, err ), "1fs parses" );
    CHECK( near( out, 1e-3 ), "1fs -> 0.001 ps" );
    CHECK( out == 0.001, "1fs -> exactly 0.001 ps" );

    auto gcUnit = us.parse( "eV*mum^2", err );
    CHECK( gcUnit.has_value(), "eV*mum^2 available" );
    CHECK( parseQuantity( us, "3e-6", *gcUnit, out, err ), "bare compound parses" );
    CHECK( near( out, 3e-6 ), "bare compound unchanged" );
    CHECK( parseQuantity( us, "3e-9 meV*mum^2", *gcUnit, out, err ), "meV*mum^2 parses" );
    CHECK( near( out, 3e-12 ), "3e-9 meV*mum^2 -> 3e-12 eV*mum^2" );

    CHECK( !parseQuantity( us, "1mm", timeBase, out, err ), "length into time rejected" );
    CHECK( !parseQuantity( us, "1furlong", lengthBase, out, err ), "unknown unit rejected" );
    CHECK( !parseQuantity( us, "abc", lengthBase, out, err ), "non-number rejected" );
}

/**
 * @brief Pins that the `-- Units --` section is collected verbatim for the run's unit system.
 */
static void testSystemSection() {
    std::printf( "-- unit: -- Units -- section parsing --\n" );
    const std::string src =
        "-- System --\n"
        "name : demo\n"
        "-- Units --\n"
        "length : mum\n"
        "time   : ps\n"
        "energy : eV\n"
        "lattice = 2 mum\n"
        "-- Parameters --\n"
        "g : float64 | float32 = 1.0 & unit eV*mum^2\n";

    const auto res = PHOENIX::System::parseSystemSource( src, "demo" );
    CHECK( res.document.unit_decls.size() == 4, "four unit declarations collected" );
    CHECK( res.document.unit_decls.size() >= 1 && res.document.unit_decls[0] == "length : mum",
           "first unit declaration kept verbatim" );
    CHECK( res.document.unit_decls.size() >= 4 && res.document.unit_decls[3] == "lattice = 2 mum",
           "custom-unit declaration kept verbatim" );
}

/**
 * @brief Runs every unit case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testUnitExprParsing();
    testQuantityScaling();
    testSystemSection();
    std::printf( "\n%d/%d checks passed.\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
