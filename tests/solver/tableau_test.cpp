/**
 * @file tableau_test.cpp
 * @brief Pins every registered Runge-Kutta tableau: structural invariants, classical order
 * conditions and the imaginary-axis stability limit that sizes the default timestep.
 */

#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver/iterator/scheme_specs.hpp"

using namespace PHOENIX;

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

/// Tolerance of the order conditions; the published DP85 and NSRK78 coefficients carry about 11 digits.
static constexpr double kOrderTolerance = 1e-8;

/// Absolute tolerance of the stability-limit comparison.
static constexpr double kLimitTolerance = 0.05;

/**
 * @brief Checks the classical order conditions up to order min(@p order, 4) for one weight row.
 * @param[in] t [const RKTableau&] Tableau supplying `a` and `c`.
 * @param[in] weights [const std::vector<double>&] Weight row (`b` or `b_hat`) to check.
 * @param[in] order [int] Claimed order of the row.
 * @param[in] label [const std::string&] Scheme and row name for the failure message.
 */
static void checkOrderConditions( const RKTableau& t, const std::vector<double>& weights, int order, const std::string& label ) {
    const size_t s = weights.size();
    const auto A = [&]( size_t i, size_t j ) { return j < t.a[i + 1].size() ? t.a[i + 1][j] : 0.0; };
    const auto expect = [&]( double value, double target, const char* tree ) {
        ++g_checks;
        if ( std::abs( value - target ) > kOrderTolerance ) {
            ++g_failures;
            std::printf( "FAIL %s: order condition %s = %.12g, expected %.12g\n", label.c_str(), tree, value, target );
        }
    };
    const int checked = std::min( order, 4 );
    double sum_b = 0, sum_bc = 0, sum_bc2 = 0, sum_bac = 0, sum_bc3 = 0, sum_bcac = 0, sum_bac2 = 0, sum_baac = 0;
    for ( size_t i = 0; i < s; ++i ) {
        sum_b += weights[i];
        sum_bc += weights[i] * t.c[i];
        sum_bc2 += weights[i] * t.c[i] * t.c[i];
        sum_bc3 += weights[i] * t.c[i] * t.c[i] * t.c[i];
        for ( size_t j = 0; j < s; ++j ) {
            const double aij = A( i, j );
            sum_bac += weights[i] * aij * t.c[j];
            sum_bcac += weights[i] * t.c[i] * aij * t.c[j];
            sum_bac2 += weights[i] * aij * t.c[j] * t.c[j];
            for ( size_t k = 0; k < s; ++k ) sum_baac += weights[i] * aij * A( j, k ) * t.c[k];
        }
    }
    if ( checked >= 1 ) expect( sum_b, 1.0, "sum b" );
    if ( checked >= 2 ) expect( sum_bc, 1.0 / 2, "sum b c" );
    if ( checked >= 3 ) {
        expect( sum_bc2, 1.0 / 3, "sum b c^2" );
        expect( sum_bac, 1.0 / 6, "sum b a c" );
    }
    if ( checked >= 4 ) {
        expect( sum_bc3, 1.0 / 4, "sum b c^3" );
        expect( sum_bcac, 1.0 / 8, "sum b c a c" );
        expect( sum_bac2, 1.0 / 12, "sum b a c^2" );
        expect( sum_baac, 1.0 / 24, "sum b a a c" );
    }
}

/**
 * @brief Runs the invariant and order checks on every registered scheme.
 */
static void testRegisteredTableaus() {
    const std::vector<std::string> keys = schemeKeys();
    CHECK( keys.size() >= 20, "the catalog lists every registered Runge-Kutta scheme" );
    for ( const std::string& key : keys ) {
        const RKTableau& t = schemeSpec( key ).tableau;
        bool valid = true;
        try {
            t.validate( key );
        } catch ( const std::exception& e ) {
            valid = false;
            std::printf( "FAIL %s: %s\n", key.c_str(), e.what() );
        }
        CHECK( valid, "tableau invariants hold" );
        if ( !valid ) continue;
        checkOrderConditions( t, t.b, t.order, key + " b" );
        if ( t.b_hat ) checkOrderConditions( t, *t.b_hat, t.embedded_order, key + " b_hat" );
        CHECK( schemeSpec( key ).adaptive == ( t.embedded_order > 0 ), "adaptive flag matches the embedded order" );
    }
}

/**
 * @brief Checks the computed imaginary-axis stability limits against independently derived values.
 */
static void testStabilityLimits() {
    const std::map<std::string, double> expected = {
        { "RK4", 2.83 }, { "DP45", 1.251 }, { "CashKarp", 1.127 }, { "Fehlberg5", 0.954 },
        { "Fehlberg2", 0.252 }, { "BoSha", 1.734 }, { "DP85", 5.961 }, { "NSRK78", 2.849 },
    };
    for ( const auto& [key, limit] : expected ) {
        const double y = schemeSpec( key ).tableau.imaginaryStabilityLimit();
        if ( std::abs( y - limit ) > kLimitTolerance )
            std::printf( "FAIL %s: y_lim = %.4f, expected %.4f\n", key.c_str(), y, limit );
        CHECK( std::abs( y - limit ) <= kLimitTolerance, "imaginary-axis stability limit" );
    }
    const RKTableau& rk4 = schemeSpec( "RK4" ).tableau;
    CHECK( rk4.imaginaryStabilityLimit() == rk4.imaginaryStabilityLimit(), "the limit is cached and repeatable" );
}

/**
 * @brief Checks the stable step that follows from the effective frequency omega_kin + omega_nl.
 */
static void testStableTimestep() {
    const RKTableau& rk4 = schemeSpec( "RK4" ).tableau;
    const double omega_kin = 7.47, omega_nl = 2.6, safety = 0.85;
    const double kinetic_only = rk4.stableTimestep( omega_kin, safety );
    const double combined     = rk4.stableTimestep( omega_kin + omega_nl, safety );
    CHECK( std::abs( kinetic_only - safety * rk4.imaginaryStabilityLimit() / omega_kin ) < 1e-12, "stable step is safety * y_lim / omega" );
    CHECK( combined < kinetic_only, "the nonlinear frequency tightens the stable step" );
    CHECK( std::abs( combined * ( omega_kin + omega_nl ) - safety * rk4.imaginaryStabilityLimit() ) < 1e-12,
           "the combined step sits at safety * y_lim" );
    CHECK( std::isinf( rk4.stableTimestep( 0.0, safety ) ), "no frequency puts no bound on the step" );
}

/**
 * @brief Checks that validate() rejects each kind of corrupted tableau and names the scheme.
 */
static void testValidationRejects() {
    const auto rejects = [&]( RKTableau t, const char* what ) {
        bool thrown = false;
        try {
            t.validate( "Broken" );
        } catch ( const std::runtime_error& e ) {
            thrown = std::string( e.what() ).find( "Broken" ) != std::string::npos;
        }
        CHECK( thrown, what );
    };
    const RKTableau good = schemeSpec( "DP45" ).tableau;
    RKTableau t = good;
    t.c[0] = 0.1;
    rejects( t, "c[0] != 0" );
    t = good;
    t.a[3][0] += 0.01;
    rejects( t, "row sum of a != c" );
    t = good;
    t.b[0] += 0.01;
    rejects( t, "sum of b != 1" );
    t = good;
    ( *t.b_hat )[0] += 0.01;
    rejects( t, "sum of b_hat != 1" );
    t = good;
    t.b_hat.reset();
    rejects( t, "embedded order without b_hat" );
    t = schemeSpec( "RK4" ).tableau;
    t.b_hat = t.b;
    rejects( t, "b_hat without embedded order" );
    t = good;
    t.c.pop_back();
    rejects( t, "size mismatch" );
}

/**
 * @brief Runs every tableau check and returns non-zero on any failed check.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testRegisteredTableaus();
    testStabilityLimits();
    testStableTimestep();
    testValidationRejects();
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
