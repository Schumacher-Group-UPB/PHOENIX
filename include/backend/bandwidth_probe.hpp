#pragma once

/**
 * @file bandwidth_probe.hpp
 * @brief Measures the device's achievable memory bandwidth with a STREAM-style
 *        copy.
 *
 * This is the denominator of the roofline. It is MEASURED rather than taken
 * from the device's spec sheet for two reasons: the spec figure
 * (2 x memory clock x bus width) is unreachable by any real kernel — 85-90% is
 * a good result — so percentages against it understate everything; and Vulkan
 * exposes no portable way to query it at all, while a copy kernel runs the same
 * way on every backend.
 *
 * Backend-neutral: it drives the DSL bandwidth_probe kernel through the ordinary
 * Dispatcher/KernelRuntime verbs, so it works on CUDA and Vulkan unchanged.
 */

#include <cstdint>

#include "dsl/kernel_format.hpp"

namespace PHOENIX {

class Dispatcher;

/**
 * @brief Achievable bandwidth in GB/s (10^9 bytes/s), or 0 when the probe could not
 * run. Costs a few tens of milliseconds; call once, only when the number will
 * actually be used.
 */
double measureBandwidthGBs( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, std::uint32_t block_size );

} // namespace PHOENIX
