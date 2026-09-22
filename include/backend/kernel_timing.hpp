#pragma once

/**
 * @file kernel_timing.hpp
 * @brief Shared kernel-timing protocol: the ONE way PHOENIX measures how long a
 *        GPU kernel takes.
 *
 * Three places need this — the launch-shape autotuner, the bandwidth probe and
 * the isolated kernel benchmark — and the measurement they want is identical, so
 * it lives here once.
 *
 * THE PROTOCOL: batch, never time individual launches.
 *
 *   warm up          (module/pipeline load, arglists, clock boost)
 *   record ONE plan holding `batch` copies of the launch
 *   replay that plan `reps` times, synchronizing once per replay
 *   per-launch time = replay wall time / batch
 *
 * Why batching rather than a GPU timer around each launch:
 *
 *   - On Vulkan a launch outside a recorded plan goes through
 *     Context::oneTimeSubmit, which submits a one-shot command buffer and
 *     blocks on a fence — on the order of 100 us on Windows, comparable to or
 *     larger than the kernels being measured. Recording `batch` launches into
 *     one plan pays that round trip once per batch instead of once per launch.
 *     This is amortisation instead of subtraction.
 *   - On CUDA the obvious alternative is a cudaEvent pair per launch. Inside a
 *     captured graph those become event-record nodes that the driver cannot
 *     pipeline across, which is precisely what makes the in-situ --benchmark
 *     mode cost +105% on CUDA while costing Vulkan +12%. A protocol that needs
 *     no GPU timer at all cannot develop that asymmetry.
 *   - It behaves identically on every backend, so numbers from different
 *     backends are comparable — which per-backend timers never guaranteed.
 *
 * The batch is a serial chain on both backends (CUDA captures onto a single
 * stream; Vulkan puts a compute->compute barrier before every dispatch), so the
 * launches do not overlap and the division is honest.
 *
 * CACHE WARMTH: consecutive launches of the same kernel leave its working set
 * in L2, so a batched number is cache-HOT. That is the right number for "how
 * fast can this kernel go" and the wrong one for "what does it cost inside a
 * real step", where neighbouring kernels evict it. Callers that care measure a
 * cold variant too; nothing here hides the distinction.
 */

#include <algorithm>
#include <vector>

namespace PHOENIX::KernelTiming {

/**
 * @brief Timestamp slots a recorded plan reserves. One timed launch uses TWO (a start
 * and a stop), so this bounds the launches per step that can be timed. Shared
 * by every backend's Dispatcher so the capacity cannot drift between them.
 */
inline constexpr unsigned kMaxTimestampSlots = 8192;

/**
 * @brief How much work to do.
 *
 * The defaults suit a short kernel (a few microseconds); a caller timing
 * something long (a 128 MB bandwidth sweep) wants a much smaller `batch`, since
 * the point of batching is only to drown the submit cost.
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
    /**
     * @brief Launches actually timed (batch * reps). 0 means the measurement did not
     * happen — the caller must not present a 0.0 median as "infinitely fast".
     */
    int launches = 0;

    /**
     * @brief Whether the sample represents an actual measurement.
     */
    bool valid() const {
        return launches > 0 && median_us > 0.0;
    }
};

/**
 * @brief The summary statistic for a timing sample, in ONE place.
 *
 * Median rather than mean: a timing run picks up occasional outliers from clock
 * boost transitions and OS scheduling, and a single 10x sample would drag a
 * mean far enough to flip an autotuner ranking. Every caller must reduce its
 * samples the same way or their numbers stop being comparable, which is why
 * this is not left to each of them.
 */
inline double medianOf( std::vector<double> v ) {
    if ( v.empty() ) return 0.0;
    const auto mid = v.begin() + v.size() / 2;
    std::nth_element( v.begin(), mid, v.end() );
    if ( v.size() % 2 == 1 ) return *mid;
    // Even count: average the two central samples. max_element over the lower
    // half is the element just below `mid` after nth_element's partial sort.
    return ( *std::max_element( v.begin(), mid ) + *mid ) / 2.0;
}

} // namespace PHOENIX::KernelTiming
