#pragma once

/**
 * @file matrix_stats.hpp
 * @brief Per-matrix summary statistics and envelope temporal sums.
 */

#include <deque>
#include <string>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief One sampled statistics frame for a single matrix.
 */
struct MatrixStatsFrame {
    bool  valid   = false; ///< no data visited
    double max_abs  = 0.0; ///< max |z|
    double max_abs2 = 0.0; ///< max |z|²
    double min_re = 0.0, max_re = 0.0; ///< Re range
    double min_im = 0.0, max_im = 0.0; ///< Im range
    double mean_abs = 0.0;             ///< mean |z|
};

/**
 * @brief Reduces a strided sample of one matrix into min/max/mean magnitudes and ranges.
 * Caps the work at roughly 128x128 visited elements regardless of matrix size, so
 * the scan cost does not grow with the grid.
 * @param[in] complex_data [const Type::complex*] Complex matrix data, or null for a real matrix.
 * @param[in] real_data [const Type::real*] Real matrix data, or null for a complex matrix.
 * @param[in] n [size_t] Total number of elements in the matrix.
 * @param[out] out [MatrixStatsFrame&] Receives the statistics; reset to an invalid frame when nothing was visited.
 * @return [bool] false when nothing was visited.
 * @note Exactly one of @p complex_data and @p real_data must be non-null.
 */
bool scanMatrixStats( const Type::complex* complex_data, const Type::real* real_data,
                      size_t n, MatrixStatsFrame& out );

/**
 * @brief Sums |v|, Re(v) and Im(v) over all groups of a temporal envelope.
 * @param[in] temporal [const Type::complex*] Temporal-envelope values, one per group.
 * @param[in] n [size_t] Number of elements in @p temporal.
 * @param[out] out_abs [float*] Receives the sum of |v|; left untouched when null.
 * @param[out] out_re [float*] Receives the sum of Re(v); left untouched when null.
 * @param[out] out_im [float*] Receives the sum of Im(v); left untouched when null.
 */
void envelopeSums( const Type::complex* temporal, size_t n,
                   float* out_abs, float* out_re, float* out_im );

/**
 * @brief FIFO ring of the sampled stats for one matrix.
 */
struct MatrixStatsSeries {
    std::string matrix;              ///< matrix name this series tracks
    static constexpr int kMaxHist = 512; ///< FIFO capacity in samples
    std::deque<float> times, max_abs, max_abs2, min_re, max_re, min_im, max_im, mean_abs; ///< parallel sample rings

    /**
     * @brief Appends one valid frame, ignoring frames that visited no data.
     * @param[in] t [float] Sample time (ps).
     * @param[in] f [const MatrixStatsFrame&] Frame whose statistics are appended to the rings.
     */
    void push( float t, const MatrixStatsFrame& f );
    /**
     * @brief Whether any sample has been recorded.
     * @return [bool] True when at least one sample is stored.
     */
    bool hasData() const { return !times.empty(); }
    /**
     * @brief Drops the oldest samples of every ring down to @p cap.
     * @param[in] cap [int] Target capacity in samples.
     * @note @p cap is clamped to a minimum of 10 samples.
     */
    void trimTo( int cap );
    /**
     * @brief Discards every recorded sample.
     */
    void clear();
};

}
