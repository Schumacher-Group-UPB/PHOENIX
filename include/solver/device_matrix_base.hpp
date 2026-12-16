#pragma once

/**
 * @file device_matrix_base.hpp
 * @brief Base class holding the global device and host memory accounting counters.
 */

#include <atomic>
#include <cstdint>

namespace PHOENIX {

/**
 * @brief Base class for all device matrices, carrying the global device-memory counters.
 */
class DeviceMatrixBase {
   public:
    static inline double global_total_device_mb = 0;     ///< currently allocated device memory in MB
    static inline double global_total_device_mb_max = 0; ///< peak allocated device memory in MB
    static inline double global_total_host_mb = 0;       ///< currently allocated host memory in MB
    static inline double global_total_host_mb_max = 0;   ///< peak allocated host memory in MB

    static inline std::atomic<std::uint64_t> state_generation{ 0 }; ///< Monotonic clock of device-state changes, bumped once per solver batch. Kernels write the device state and cannot touch a per-matrix flag, so matrices cache the generation their host mirror matched and ensureHostCurrent() downloads at most once per generation, however many consumers ask.

    static inline std::atomic<std::uint64_t> host_sync_downloads{ 0 }; ///< Cumulative ensureHostCurrent() downloads.
    static inline std::atomic<std::uint64_t> host_sync_cache_hits{ 0 }; ///< Cumulative ensureHostCurrent() cache hits.
    static inline std::atomic<std::uint64_t> host_sync_reported_generation{ ~std::uint64_t( 0 ) }; ///< Generation of the last info-level sync summary (kNeverSynced = none).
    static inline std::atomic<std::uint64_t> host_sync_reported_downloads{ 0 }; ///< Download count at the last info-level sync summary.
    static inline std::atomic<std::uint64_t> host_sync_reported_hits{ 0 }; ///< Cache-hit count at the last info-level sync summary.
};

}
