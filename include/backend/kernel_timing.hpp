#pragma once

/**
 * @file kernel_timing.hpp
 * @brief Shared protocol for timing a kernel: batch launches, never time one alone.
 *
 * Warm up, record one plan holding `batch` copies of the launch, replay it `reps` times and
 * divide the wall time. A batched figure is cache-hot, which is the wrong number for a
 * kernel's cost inside a real step.
 */

#include <algorithm>
#include <vector>

namespace PHOENIX::KernelTiming {

inline constexpr unsigned kMaxTimestampSlots = 8192; ///< Timestamp slots a recorded plan reserves. @note One timed launch uses two (start and stop), so this bounds the launches per step that can be timed. Shared by every backend's Dispatcher so the capacity cannot drift.

/**
 * @brief How much work to do.
 * @note The defaults suit a kernel of a few microseconds; timing something long, such as a
 * 128 MB bandwidth sweep, wants a much smaller @p batch, since batching only has to drown
 * the submit cost.
 */
struct Options {
    int warmup = 5;  ///< untimed batch replays before measuring
    int batch = 32;  ///< launches recorded into one plan
    int reps = 20;   ///< timed replays of that plan
};

/**
 * @brief One measurement, already divided down to a single launch.
 */
struct Sample {
    double median_us = 0.0; ///< median per-launch time in microseconds
    double min_us = 0.0; ///< minimum per-launch time in microseconds
    double max_us = 0.0; ///< maximum per-launch time in microseconds
    int launches = 0; ///< Launches actually timed (batch * reps); 0 means nothing was measured.

    /**
     * @brief Whether the sample represents an actual measurement; never present 0.0 as "instant".
     * @return [bool] true when at least one launch was timed and the median is positive.
     */
    bool valid() const {
        return launches > 0 && median_us > 0.0;
    }
};

/**
 * @brief The summary statistic for a timing sample: the median.
 * Median rather than mean, because one outlier from a clock-boost transition or OS
 * scheduling would drag a mean far enough to flip an autotuner ranking. With an even count
 * the two central samples are averaged.
 * @param[in] v [std::vector<double>] Samples in microseconds; taken by value because the function sorts it. Must be non-empty.
 * @return [double] Median of @p v.
 */
inline double medianOf( std::vector<double> v ) {
    if ( v.empty() ) return 0.0;
    const auto mid = v.begin() + v.size() / 2;
    std::nth_element( v.begin(), mid, v.end() );
    if ( v.size() % 2 == 1 ) return *mid;
    return ( *std::max_element( v.begin(), mid ) + *mid ) / 2.0;
}

}
