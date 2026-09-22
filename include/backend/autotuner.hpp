#pragma once

/**
 * @file autotuner.hpp
 * @brief Launch-shape autotuner: for the current {device, driver, precision,
 *        grid, feature flags} pick the fastest {block size, subgrid layout} and
 *        persist it in the JIT disk cache so a device+grid only tunes once.
 *
 * Runs inside Solver::initialize BEFORE the subgrid geometry is derived, so the
 * winning layout flows into the real matrix allocation and halo map. The sweep
 * times a full per-step proxy per candidate on scratch buffers (physics stage-1
 * kernel, one representative summation kernel, one halo-sync) with a warm-up +
 * steady-state median. Tuning changes launch shape only, so results are
 * bit-identical. Manual --blocksize / --sg freeze their axis; --autotune off and
 * --jit nocache disable tuning.
 */

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <functional>

#include "backend/launch_types.hpp"
#include "core/types.hpp"

namespace PHOENIX {

class Solver;

/**
 * @brief Backend-agnostic launch-shape autotuner.
 *
 * The sweep, the candidate space, the per-step proxy, the cache and the apply
 * step are all expressed against the neutral KernelRuntime and Dispatcher, so
 * they are shared; only the device's block-size limit and the backend's name in
 * the cache key are backend-specific (the virtuals below). Backends provide a
 * concrete subclass via Dispatcher::makeAutotuner().
 *
 * Timing is not part of the seam: it goes through Dispatcher::timeBatched, which
 * is backend-neutral — see backend/kernel_timing.hpp.
 */
class Autotuner {
   public:
    /**
     * @brief The tuned launch configuration.
     */
    struct Result {
        Type::uint32 block_size = 0; ///< winning threads per block
        Type::uint32 subgrid_cols = 0; ///< winning subgrid count along x
        Type::uint32 subgrid_rows = 0; ///< winning subgrid count along y
    };

    /**
     * @brief Construct the autotuner for one solver.
     * @param solver  the solver whose system settings the sweep reads and applies.
     */
    explicit Autotuner( Solver& solver );
    /**
     * @brief Virtual destructor.
     */
    virtual ~Autotuner() = default;

    /**
     * @brief Non-copyable: holds a reference to the solver.
     */
    Autotuner( const Autotuner& ) = delete;
    /**
     * @brief Non-copyable: holds a reference to the solver.
     */
    Autotuner& operator=( const Autotuner& ) = delete;

    /**
     * @brief Run the sweep (or load a cached result) and apply the winner to
     * system.block_size + system.p.subgrids_columns/rows. Skips when tuning is
     * disabled, both axes are manually overridden, or the JIT disk cache is
     * absent. Best-effort: on any failure the solver's current settings stay
     * untouched.
     */
    void apply();

   protected:
    /**
     * @brief Largest launchable block size on the running device. Bounds the sweep:
     * a candidate above it is not merely slow, it fails to launch.
     */
    virtual Type::uint32 maxThreadsPerBlock() const = 0;

    /**
     * @brief The backend's identity in the tuning cache key, e.g. "cuda" / "spirv".
     * A tuning result is a launch shape for ONE backend's kernels; serving a
     * CUDA result to Vulkan would silently apply a meaningless block size.
     */
    virtual const char* backendTag() const = 0;

    Solver& solver_; ///< the solver the tuned result is applied to

   private:
    struct Candidate {
        Type::uint32 block = 0; ///< threads per block
        Type::uint32 cols = 0; ///< subgrid count along x
        Type::uint32 rows = 0; ///< subgrid count along y
    };

    /**
     * @brief Block sizes to sweep, bounded by maxThreadsPerBlock().
     */
    std::vector<Type::uint32> blockCandidates() const;
    /**
     * @brief Subgrid layouts to sweep, bounded by the backend's sizing hints.
     */
    std::vector<std::pair<Type::uint32, Type::uint32>> subgridCandidates() const;
    /**
     * @brief The cross product of the block and subgrid candidate sets.
     */
    std::vector<Candidate> candidates() const;

    /**
     * @brief Returns the full per-step proxy in µs: t_halo + S*k_max*(t_phys+t_sum)
     * for RK, t_nonlinear for SSFM.
     */
    double timeCandidate( const Candidate& c );

    /**
     * @brief The disk-cache key for this {device, driver, precision, grid, flags} run.
     */
    std::string cacheKey() const;
    /**
     * @brief Load a cached result for this run; false on a miss.
     */
    bool loadCached( Result& out ) const;
    /**
     * @brief Persist a result for this run.
     */
    void storeCached( const Result& r );

    /**
     * @brief Apply the winning layout to the solver's system settings.
     */
    void applyResult( const Result& r );

    // One timed candidate, kept so the report can show the whole sweep and not
    // just the winner — the runner-up's margin is what tells you whether the
    // choice was decisive or a coin flip.
    struct Timing {
        Candidate candidate; ///< the timed candidate
        double proxy_us = 0.0; ///< its measured per-step proxy in µs
    };

    /**
     * @brief Writes autotune.txt to `--autotune path <dir>`, or the run's --path when
     * that is empty. `rows` is empty on a cache hit, which the report says
     * explicitly rather than showing an empty table. Best-effort: a report that
     * cannot be written must never take the run down with it.
     */
    void writeReport( const Result& chosen, const std::vector<Timing>& rows, bool from_cache ) const;
};

} // namespace PHOENIX
