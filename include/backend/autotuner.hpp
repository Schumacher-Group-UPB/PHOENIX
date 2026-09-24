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
 * bit-identical. Manual `--solver ... blocksize` / `... subgrid` freeze their
 * axis; --autotune off and --jit nocache disable tuning.
 */

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <functional>

#include "backend/launch_types.hpp"
#include "core/types.hpp"
#include "system/system_parameters.hpp"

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

    /**
     * @brief Measure and cache the fused-RK launch shape, and (in `auto` mode)
     *        decide fused vs sequential (D1 subplan 09).
     *
     * Runs AFTER `apply()` and after the geometry is derived, because it times the
     * current configuration. With `--solver <scheme> fused` it sweeps fitting
     * tiles and caches the fastest one; with `--solver <scheme> auto` it also
     * compares the best fused step against the sequential step and selects
     * sequential unless fused is meaningfully faster. Without `--autotune` an
     * `auto` run resolves to sequential and an explicit `fused` run keeps the
     * budget-aware fit probe. Best-effort: on any failure the requested mode is
     * preserved and the strategy's own fallback applies.
     */
    void applyExecutionMode();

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
     * @brief The measured fused execution choice (D1 subplan 09).
     *
     * `fused` is the verdict; `tile_c/tile_r` are the winning tile when it is
     * true. In `auto` mode a false verdict means sequential won; for an explicit
     * `fused` request a false verdict means no tile fits and the strategy's own
     * fallback applies.
     */
    struct FusedResult {
        int tile_c = 0;      ///< winning interior tile width (0 when not fused)
        int tile_r = 0;      ///< winning interior tile height (0 when not fused)
        bool fused = false;  ///< whether fused won
    };

    /** @brief One timed fused tile candidate. */
    struct FusedTiming {
        int tile_c = 0;   ///< interior tile width
        int tile_r = 0;   ///< interior tile height
        double us = 0.0;  ///< measured per-subgrid fused step in µs
    };

    /**
     * @brief The decomposition of one timed candidate, in µs.
     *
     * `proxy_us` is what the sweep ranks on; the components let the fused `auto`
     * decision compare a fused subgrid step against the sequential one on equal
     * terms. For SSFM (no subgrids) only `physics_us` is meaningful.
     */
    struct StepTiming {
        double proxy_us = 0.0;   ///< t_halo + subgrids * k_max * (t_physics + t_sum)
        double physics_us = 0.0; ///< per-subgrid physics stage time
        double sum_us = 0.0;     ///< per-subgrid summation stage time
        double halo_us = 0.0;    ///< once-per-step halo sync
        int subgrids = 0;        ///< S = cols * rows
        int k_max = 0;           ///< stages per step
    };

    /**
     * @brief Times the full per-step proxy for @p c and returns its decomposition.
     */
    StepTiming timeCandidate( const Candidate& c );

    /**
     * @brief The disk-cache key for the fused execution result: the launch-shape
     *        key plus the requested mode (read from the solver) and plan identity.
     */
    std::string fusedCacheKey() const;
    /**
     * @brief Load a cached fused execution result; false on a miss.
     */
    bool loadCachedFused( FusedResult& out ) const;
    /**
     * @brief Persist a fused execution result.
     */
    void storeCachedFused( const FusedResult& r ) const;

    /**
     * @brief Sweep fitting fused tiles for the current configuration, time each,
     *        and fill @p out with the winner and the `fused` verdict.
     *
     * @param requested       `Fused` (take the fastest tile) or `Auto` (take it
     *                        only when meaningfully faster than sequential).
     * @param out             the verdict + winning tile.
     * @param rows            per-tile timings, for the report.
     * @param seq_step_us     out: sequential subgrid step time (single subgrid).
     * @param best_fused_us   out: fastest fused subgrid step time, 0 when none fit.
     * @return false when no tile fits at all (the caller falls back).
     */
    bool measureFusedExecution( ExecutionMode requested, FusedResult& out,
                                std::vector<FusedTiming>& rows, double& seq_step_us, double& best_fused_us );
    /**
     * @brief Apply a fused execution result to the solver: mode + dispatcher tile.
     */
    void applyFusedResult( const FusedResult& r, ExecutionMode requested );
    /**
     * @brief Write the fused section of the autotune report.
     */
    void writeFusedReport( const FusedResult& r, const std::vector<FusedTiming>& rows,
                           double seq_step_us, double best_fused_us, bool from_cache ) const;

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
