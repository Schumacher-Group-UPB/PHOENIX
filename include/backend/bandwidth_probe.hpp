#pragma once

/**
 * @file bandwidth_probe.hpp
 * @brief Measures the device's achievable memory bandwidth with a STREAM-style copy.
 *
 * The measured figure is the roofline denominator; the probe runs as an ordinary DSL
 * kernel through the Dispatcher, so every backend measures it the same way.
 */

#include <cstdint>

#include "dsl/kernel_format.hpp"

namespace PHOENIX {

class Dispatcher;

/**
 * @brief Achievable bandwidth in GB/s (10^9 bytes/s), or 0 when the probe could not run.
 * The element type follows the run's precision ceiling so the traffic shape matches the
 * solver's matrices. The source is zeroed before timing because an untouched allocation may be
 * mapped lazily and skew the first reps. A probe failure is a warning, not a run-ending error:
 * the benchmark only loses its percentages.
 * @param[in,out] dispatcher [Dispatcher&] Backend whose streaming-copy kernel is timed.
 * @param[in] precision [DSL::PrecisionCeiling] Precision ceiling selecting the element type of the probe buffers.
 * @param[in] block_size [std::uint32_t] Threads per block used for the probe launches.
 * @return [double] Achieved GB/s, or 0.0 when the allocations or the timed sample are unusable.
 * @note Costs a few tens of milliseconds, so call it only when the figure will be used.
 */
double measureBandwidthGBs( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, std::uint32_t block_size );

}
