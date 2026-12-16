#pragma once

/**
 * @file kernel_emitted.hpp
 * @brief The result of emitting one kernel and the memo entry that caches it.
 */

#include <string>

#include "dsl/kernel_format.hpp"

namespace PHOENIX {

/**
 * @brief Emitted kernel plus its identity, produced by KernelRuntime::emitKernel() and shared by
 * kernel(), prefetchKernel(), prewarm() and kernelSync() so there is one emission path.
 */
struct EmittedKernel {
    DSL::DslKernel meta; ///< the emitted DSL kernel
    std::string full_key; ///< its full identity key
    std::string family_geo; ///< its family+geometry key
};

/**
 * @brief Memoized emission result, keyed by the caller's KernelKey::cacheKey().
 * `fingerprint` is re-checked on every lookup; a change in the emit context or in the baked
 * scalar values discards the entry so a fresh variant is emitted and scheduled.
 * @note Re-emitting the DSL source is the dominant CPU cost of every non-recorded path, so
 * this is what makes `--benchmark` usable and keeps the GUI responsive while a live edit
 * recompiles. The key bounds the map by distinct kernels, not by launches.
 */
struct EmitMemo {
    EmittedKernel emitted;   ///< the memoized emission (source + identity keys)
    std::string fingerprint; ///< context + baked-value fingerprint it was built under
};

}
