#pragma once

/**
 * @file butcher_tableau.hpp
 * @brief Butcher tableau for the RK time integrators: the single numeric source of truth for a
 * method's coefficients.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHOENIX {

/**
 * @brief A single Runge-Kutta Butcher tableau.
 * a[stage] is the row that builds the input of stage `stage` (1-based) from the earlier K stages, with
 * exactly `stage - 1` entries positioned against K1..K(stage-1): a[3] = {0.0, 0.5} means
 * buffer = dt*(0.0*K1 + 0.5*K2). a[0] and a[1] are empty placeholders, so `a` has s + 1 rows.
 * b is the final solution row, b_hat the embedded lower-order one, and the adaptive error
 * estimate is b - b_hat. Explicit methods only: stage `i` uses K1..K(i-1).
 */
struct RKTableau {
    int order = 0;                              ///< method order
    int embedded_order = 0;                     ///< embedded order (0 = fixed-step)
    std::vector<double> c;                      ///< node times, size s, c[0] = 0
    std::vector<std::vector<double>> a;         ///< a[stage] for stage 1..s
    std::vector<double> b;                      ///< solution weights, size s
    std::optional<std::vector<double>> b_hat;   ///< embedded weights (adaptive)

    /// Largest |R(iy)| excess still counted as stable by imaginaryStabilityLimit().
    static constexpr double kStabilityGrowthTolerance = 5e-4;
    /// Scan step in y of imaginaryStabilityLimit().
    static constexpr double kStabilityScanStep = 1e-3;
    /// Upper end of the scan of imaginaryStabilityLimit().
    static constexpr double kStabilityScanMax = 12.0;

    /**
     * @brief Number of stages of the tableau.
     * @return [int] the number of stages (the solution-row length).
     */
    int stages() const { return (int)b.size(); }

    /**
     * @brief Error row of an embedded pair.
     * @return [std::vector<double>] b - b_hat, the adaptive error row (b_hat must be present).
     */
    std::vector<double> errorRow() const {
        std::vector<double> e( b.size() );
        for ( size_t i = 0; i < b.size(); ++i )
            e[i] = b[i] - ( b_hat ? ( *b_hat )[i] : 0.0 );
        return e;
    }

    /**
     * @brief Checks the tableau's structural and consistency invariants.
     * Verifies that the row lengths agree, that `c[0] = 0`, that every row sum of `a` equals its node
     * `c`, that `b` and `b_hat` sum to 1, and that `b_hat` is present exactly when `embedded_order > 0`.
     * @param[in] scheme [const std::string&] Scheme name used in the error message.
     * @param[in] tolerance [double] Absolute tolerance of the sum checks. The default admits the 11
     * significant digits of the published Dormand-Prince 8(5) and NSRK78 coefficients.
     * @throws std::runtime_error naming @p scheme when an invariant is violated.
     */
    void validate( const std::string& scheme, double tolerance = 1e-9 ) const {
        const auto fail = [&]( const std::string& what ) {
            throw std::runtime_error( "Butcher tableau of '" + scheme + "' is inconsistent: " + what );
        };
        const size_t s = b.size();
        if ( s == 0 ) fail( "no stages" );
        if ( order <= 0 ) fail( "order must be positive" );
        if ( c.size() != s ) fail( "c has " + std::to_string( c.size() ) + " entries, expected " + std::to_string( s ) );
        if ( a.size() != s + 1 ) fail( "a has " + std::to_string( a.size() ) + " rows, expected " + std::to_string( s + 1 ) );
        if ( std::abs( c[0] ) > tolerance ) fail( "c[0] is not 0" );
        for ( size_t i = 1; i <= s; ++i ) {
            if ( a[i].size() != i - 1 )
                fail( "row " + std::to_string( i ) + " of a has " + std::to_string( a[i].size() ) + " entries, expected " + std::to_string( i - 1 ) );
            double row_sum = 0.0;
            for ( double v : a[i] ) row_sum += v;
            if ( std::abs( row_sum - c[i - 1] ) > tolerance )
                fail( "row sum of a at stage " + std::to_string( i ) + " is " + std::to_string( row_sum ) + ", expected c = " + std::to_string( c[i - 1] ) );
        }
        double b_sum = 0.0;
        for ( double v : b ) b_sum += v;
        if ( std::abs( b_sum - 1.0 ) > tolerance ) fail( "sum of b is " + std::to_string( b_sum ) + ", expected 1" );
        if ( embedded_order < 0 ) fail( "negative embedded_order" );
        if ( ( embedded_order > 0 ) != b_hat.has_value() ) fail( "b_hat must be present exactly when embedded_order > 0" );
        if ( b_hat ) {
            if ( b_hat->size() != s ) fail( "b_hat has " + std::to_string( b_hat->size() ) + " entries, expected " + std::to_string( s ) );
            double bh_sum = 0.0;
            for ( double v : *b_hat ) bh_sum += v;
            if ( std::abs( bh_sum - 1.0 ) > tolerance ) fail( "sum of b_hat is " + std::to_string( bh_sum ) + ", expected 1" );
        }
    }

    /**
     * @brief Largest y up to which the method is stable on the imaginary axis.
     * The linear test problem u' = i*y*u has the stability function R(z) = 1 + z*b^T(I - zA)^-1 1,
     * which for an explicit method is a polynomial evaluated here by stage recursion. This is the
     * stability of the propagated solution `b`, which is what an adaptive scheme advances with. The
     * limit is the first scanned y with |R(iy)| > 1 + kStabilityGrowthTolerance: a method whose
     * |R| rises just above 1 right from the origin (the 5(4) pairs) is then judged by the y at which
     * the growth becomes material, not by 0. The kinetic term of a Schroedinger-type equation has
     * purely imaginary eigenvalues i*omega, so a step is stable for dt*omega below this value.
     * The result is computed on first use and cached.
     * @return [double] The imaginary-axis stability limit y_lim (kStabilityScanMax when no violation is found).
     */
    double imaginaryStabilityLimit() const {
        if ( stability_limit_ ) return *stability_limit_;
        const size_t s = b.size();
        std::vector<std::complex<double>> stage( s );
        double limit = kStabilityScanMax;
        for ( double y = kStabilityScanStep; y <= kStabilityScanMax; y += kStabilityScanStep ) {
            const std::complex<double> z( 0.0, y );
            std::complex<double> r = 1.0;
            for ( size_t i = 0; i < s; ++i ) {
                std::complex<double> acc = 0.0;
                if ( i + 1 < a.size() )
                    for ( size_t j = 0; j < a[i + 1].size(); ++j ) acc += a[i + 1][j] * stage[j];
                stage[i] = 1.0 + z * acc;
                r += z * b[i] * stage[i];
            }
            if ( std::abs( r ) > 1.0 + kStabilityGrowthTolerance ) {
                limit = y;
                break;
            }
        }
        stability_limit_ = limit;
        return limit;
    }

    /**
     * @brief Largest stable step for a Jacobian whose eigenvalues reach `omega` on the imaginary axis.
     * @param[in] omega [double] Largest angular frequency of the linearised right-hand side, 1/time (kinetic plus nonlinear).
     * @param[in] safety [double] Fraction of imaginaryStabilityLimit() to use, in (0, 1].
     * @return [double] `safety * y_lim / omega`; infinity for a non-positive `omega`.
     */
    double stableTimestep( double omega, double safety ) const {
        if ( !( omega > 0.0 ) ) return std::numeric_limits<double>::infinity();
        return safety * imaginaryStabilityLimit() / omega;
    }

    /**
     * @brief Truncates a coefficient row to its leading entries.
     * @param[in] v [const std::vector<double>&] Coefficient row to truncate.
     * @param[in] n [size_t] Number of leading entries to keep; clamped to the row length.
     * @return [std::vector<double>] the first `n` entries of `v`, e.g. the fixed-step row of an embedded pair.
     */
    static std::vector<double> firstN( const std::vector<double>& v, size_t n ) {
        return { v.begin(), v.begin() + std::min( n, v.size() ) };
    }

    /**
     * @brief Renders the tableau as aligned text.
     * @return [std::string] an aligned ASCII rendering of the tableau (the startup banner).
     */
    std::string format() const {
        const int s = stages();
        std::string out;
        char buf[32];
        for ( int i = 1; i <= s; ++i ) {
            std::snprintf( buf, sizeof( buf ), "%8.4g |", c[ i - 1 ] );
            out += buf;
            const auto& row = ( size_t( i ) < a.size() ) ? a[i] : std::vector<double>{};
            for ( int j = 0; j < s; ++j ) {
                const double v = ( j < (int)row.size() ) ? row[j] : 0.0;
                std::snprintf( buf, sizeof( buf ), " %7.4g", v );
                out += buf;
            }
            out += "\n";
        }
        out += "         |";
        for ( int j = 0; j < s; ++j ) out += " -------";
        out += "\n";
        out += "         |";
        for ( int j = 0; j < s; ++j ) {
            std::snprintf( buf, sizeof( buf ), " %7.4g", b[j] );
            out += buf;
        }
        out += "\n";
        if ( b_hat ) {
            out += "   b_hat |";
            for ( int j = 0; j < s; ++j ) {
                std::snprintf( buf, sizeof( buf ), " %7.4g", ( *b_hat )[j] );
                out += buf;
            }
            out += "\n";
        }
        return out;
    }

    mutable std::optional<double> stability_limit_; ///< Cache of imaginaryStabilityLimit(); stale if the coefficients are edited afterwards.
};

}
