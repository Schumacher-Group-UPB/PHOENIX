#pragma once

/**
 * @file butcher_tableau.hpp
 * @brief Butcher tableau for the RK time integrators: the single numeric source of truth for a
 * method's coefficients.
 */

#include <algorithm>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

namespace PHOENIX {

/**
 * @brief A single Runge-Kutta Butcher tableau.
 * a[stage] is the row that builds stage `stage` (1-based) from the K stages, with exactly `stage`
 * entries positioned against K1..Kstage: a[2] = {0.0, 0.5} means buffer = dt*(0.0*K1 + 0.5*K2).
 * b is the final solution row, b_hat the embedded lower-order one, and the adaptive error
 * estimate is b - b_hat.
 */
struct RKTableau {
    int order = 0;                              ///< method order
    int embedded_order = 0;                     ///< embedded order (0 = fixed-step)
    std::vector<double> c;                      ///< node times, size s, c[0] = 0
    std::vector<std::vector<double>> a;         ///< a[stage] for stage 1..s
    std::vector<double> b;                      ///< solution weights, size s
    std::optional<std::vector<double>> b_hat;   ///< embedded weights (adaptive)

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
};

}
