#pragma once

/**
 * @file kernel_cost.hpp
 * @brief Per-kernel cost model: compulsory bytes and compiled op counts per launch.
 *
 * The peer of TimeIt: together they give an achieved bandwidth per kernel and a whole-step
 * roofline. Same threading contract, written by the solver thread and read through snapshot().
 */

#include <cstdint>
#include <map>
#include <string>

/**
 * @brief Process-wide store of per-kernel cost figures.
 */
namespace PHOENIX::KernelCostStore {

/**
 * @brief Cost of one launch of one kernel.
 */
struct Cost {
    std::uint64_t read_bytes = 0; ///< Compulsory read traffic, derived from the bound buffers and their element types. @note Real DRAM traffic can exceed it or undercut it through L2 reuse, so a bandwidth derived from it is a lower bound on traffic.
    std::uint64_t write_bytes = 0; ///< Compulsory write traffic; see read_bytes.

    std::uint64_t loads = 0; ///< Static loads, per thread and pre-optimiser.
    std::uint64_t stores = 0; ///< Static stores, per thread and pre-optimiser.
    std::uint64_t fp_ops = 0; ///< Static floating-point ops, per thread and pre-optimiser.
    std::uint64_t transcendentals = 0; ///< Static transcendental ops, per thread and pre-optimiser. @note Counted from PTX or SPIR-V; ptxas and the driver compiler re-optimise heavily, so these are for arithmetic intensity and relative comparison, never absolute FLOPs.

    std::uint64_t elements = 0; ///< Threads the launch dispatched; the op counts above are per thread.

    std::uint32_t launches_per_step = 0; ///< How many times this kernel runs in one solver step. @note Recorded by the timing drain, the only place that sees a whole step.

    /**
     * @brief Compulsory bytes moved by one call (read + write).
     * @return [std::uint64_t] Sum of read_bytes and write_bytes; 0 when the cost is unknown.
     */
    std::uint64_t bytes() const {
        return read_bytes + write_bytes;
    }
};

/**
 * @brief Records the cost of @p name, overwriting any previous entry.
 * Launches per step is measured by the timing drain, the only caller that sees a
 * whole step, so a re-record preserves the stored value instead of overwriting it.
 * @param[in] name [const std::string&] Kernel label, the same string used as the timing key.
 * @param[in] cost [const Cost&] Cost to store; its launches_per_step field is ignored in favour of the stored value.
 * @note A kernel's cost is fixed for a configuration, so every launch reports the same value; a
 * re-record after a parameter change is what replaces it.
 */
void record( const std::string& name, const Cost& cost );

/**
 * @brief Merges only the launches-per-step field, leaving the rest of the entry alone.
 * @param[in] name [const std::string&] Kernel label; an entry is created when absent.
 * @param[in] launches [std::uint32_t] Calls of the kernel per solver step.
 */
void recordLaunchesPerStep( const std::string& name, std::uint32_t launches );

/**
 * @brief Copies the whole cost table under the store lock.
 * @return [std::map<std::string, Cost>] Copy of every kernel's Cost, keyed by kernel label.
 */
std::map<std::string, Cost> snapshot();

/**
 * @brief Drops all per-kernel entries; the measured peak bandwidth is preserved.
 */
void clear();

/**
 * @brief Stores the achievable device bandwidth, measured once by the probe.
 * @param[in] gbs [double] bandwidth in GB/s; 0 means "not measured".
 */
void setPeakBandwidthGBs( double gbs );

/**
 * @brief Achievable device bandwidth in GB/s.
 * @return [double] 0 when not measured; every consumer must treat that as "report bytes,
 *         omit the percentages" rather than dividing by zero.
 */
double peakBandwidthGBs();

}
