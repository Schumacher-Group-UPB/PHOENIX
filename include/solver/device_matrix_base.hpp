#pragma once

/**
 * @file device_matrix_base.hpp
 * @brief Base class holding the global device/host memory accounting counters.
 */

namespace PHOENIX {

/** @brief When true, matrix allocation is logged via print::debug. */
static inline bool global_matrix_creation_log = false;
/** @brief When true, matrix transfer is logged via print::debug. */
static inline bool global_matrix_transfer_log = false;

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
};

} // namespace PHOENIX