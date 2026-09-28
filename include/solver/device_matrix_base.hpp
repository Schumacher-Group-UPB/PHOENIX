#pragma once

#include <atomic>
#include <cstdint>

/**
 * @file device_matrix_base.hpp
 * @brief Base class holding the global device/host memory accounting counters.
 */

namespace PHOENIX {

/**
 * @brief Base class for all device matrices. Mostly a gimmick to have a global
 * counter for the total amount of allocated device memory.
 */
class DeviceMatrixBase {
   public:
    static inline double global_total_device_mb = 0;     ///< currently allocated device memory in MB
    static inline double global_total_device_mb_max = 0; ///< peak allocated device memory in MB
    static inline double global_total_host_mb = 0;       ///< currently allocated host memory in MB
    static inline double global_total_host_mb_max = 0;   ///< peak allocated host memory in MB

    /**
     * @brief Monotonic clock of device-state changes, bumped once per solver
     *        batch (Solver::iterate).
     *
     * Device state changes every batch and most of it is written by kernels,
     * which cannot touch a DeviceMatrix flag. A shared clock lets each matrix
     * cache the generation its host mirror was last known to match, so
     * ensureHostCurrent() downloads at most once per generation no matter how
     * many consumers ask.
     */
    static inline std::atomic<std::uint64_t> state_generation{ 0 };

    /** @brief Cumulative ensureHostCurrent() downloads. */
    static inline std::atomic<std::uint64_t> host_sync_downloads{ 0 };
    /** @brief Cumulative ensureHostCurrent() cache hits. */
    static inline std::atomic<std::uint64_t> host_sync_cache_hits{ 0 };
    /** @brief Generation of the last info-level sync summary (kNeverSynced = none). */
    static inline std::atomic<std::uint64_t> host_sync_reported_generation{ ~std::uint64_t( 0 ) };
    /** @brief Download count at the last info-level sync summary. */
    static inline std::atomic<std::uint64_t> host_sync_reported_downloads{ 0 };
    /** @brief Cache-hit count at the last info-level sync summary. */
    static inline std::atomic<std::uint64_t> host_sync_reported_hits{ 0 };
};

} // namespace PHOENIX