#pragma once

/**
 * @file butcher_tableau.hpp
 * @brief Butcher tableau for the RK time integrators: the single numeric source
 *        of truth for a method's coefficients.
 *
 * The iterator's step() reads the stage weights and node times from it (passed
 * to the Dispatcher verbs as runtime vectors), and the startup banner is
 * formatted from it, so the displayed coefficients cannot drift from those that
 * actually run.
 */

#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace PHOENIX {

/**
 * @brief A single Runge-Kutta Butcher tableau.
 *
 * Convention (matches the Dispatcher weight contract): a[stage] is the row that
 * builds stage `stage` (1-based) from the K stages, with exactly `stage` entries
 * positioned against K1..Kstage, i.e. a[2] = {0.0, 0.5} means
 * buffer = dt*(0.0*K1 + 0.5*K2). b is the final solution row (s entries).
 * b_hat is the embedded lower-order solution used by adaptive methods; the error
 * estimate is b - b_hat.
 */
struct RKTableau {
    int order = 0;                              ///< method order
    int embedded_order = 0;                     ///< embedded order (0 = fixed-step)
    std::vector<double> c;                      ///< node times, size s, c[0] = 0
    std::vector<std::vector<double>> a;         ///< a[stage] for stage 1..s
    std::vector<double> b;                      ///< solution weights, size s
    std::optional<std::vector<double>> b_hat;   ///< embedded weights (adaptive)

    /** @return the number of stages (the solution-row length). */
    int stages() const { return (int)b.size(); }

    /** @return b - b_hat, the adaptive error row (b_hat must be present). */
    std::vector<double> errorRow() const {
        std::vector<double> e( b.size() );
        for ( size_t i = 0; i < b.size(); ++i )
            e[i] = b[i] - ( b_hat ? ( *b_hat )[i] : 0.0 );
        return e;
    }

    /** @return the first `n` entries of `v` (e.g. the fixed-step solution row of
     *          an embedded pair, which stops at the last computed K stage). */
    static std::vector<double> firstN( const std::vector<double>& v, size_t n ) {
        return { v.begin(), v.begin() + std::min( n, v.size() ) };
    }

    /** @return an aligned ASCII rendering of the tableau (the startup banner). */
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
};

} // namespace PHOENIX
