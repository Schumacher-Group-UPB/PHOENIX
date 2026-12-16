#pragma once

/**
 * @file autotuner.hpp
 * @brief Picks the fastest launch shape for the running device and grid, then caches it.
 *
 * Runs before the subgrid geometry is derived, so the winning layout flows into the real
 * matrix allocation. Tuning changes launch shape only, so results stay bit-identical.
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
 * @note Only the device's block-size limit and the backend's cache tag are backend-specific
 * (the virtuals below); the sweep, proxy, cache and apply step are shared.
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
     * @brief Constructs the autotuner for @p solver, whose settings the sweep reads and applies.
     * @param[in,out] solver [Solver&] Solver whose settings the sweep reads and mutates; must outlive the autotuner.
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
     * @return [Autotuner&] Never returns; the operator is deleted.
     */
    Autotuner& operator=( const Autotuner& ) = delete;

    /**
     * @brief Runs the sweep (or loads a cached result) and applies the winner to the system.
     * The launch config is saved first, so a mid-sweep failure leaves the run untouched. Afterwards the
     * sweep's scratch argument lists are dropped: they reference buffers freed with the sweep, while the
     * compiled winner kernel stays installed and is what the real run finds.
     * @note Skips when tuning is disabled, both axes are manually overridden, or the JIT disk
     * cache is absent. Best-effort: on any failure the current settings stay untouched.
     * @note `--autotune force` skips the cache lookup but not the store, so a forced sweep refreshes the
     * cached answer rather than bypassing the cache for good.
     */
    void apply();

    /**
     * @brief Measures and caches the fused-RK launch shape; in `auto` mode it also decides
     * fused versus sequential.
     * `auto` without tuning falls back to the default mode (fused) rather than to the slower baseline.
     * A pinned tile without tuning is only validated and selected, and an over-budget value is refused
     * so the plan-record fit probe decides. Results are cached only while tuning is on, and the sweep's
     * scratch argument lists are dropped before the first real plan.
     * @param[in] level [int] Refinement level whose fused tile is tuned; 0 is the base grid. The launch-shape
     * sweep of apply() (block size and subgrid layout) only ever concerns level 0, whose layout is `system.p`.
     * The fused-versus-sequential verdict and a user-pinned tile belong to level 0 as well, and the
     * sequential reference of `auto` is timed on the level-0 proxy.
     * @note Runs after apply() and after the geometry is derived, because it times the current
     * configuration. Best-effort: on failure the requested mode is preserved.
     */
    void applyExecutionMode( int level = 0 );

   protected:
    /**
     * @brief Largest launchable block size on the running device; bounds the sweep.
     * @return [Type::uint32] Device limit on threads per block.
     * @note A candidate above it does not merely run slow, it fails to launch.
     */
    virtual Type::uint32 maxThreadsPerBlock() const = 0;

    /**
     * @brief The backend's identity in the tuning cache key, e.g. "cuda" / "spirv".
     * @return [const char*] Static backend tag string.
     * @note A tuning result is a launch shape for one backend's kernels; serving a CUDA
     * result to Vulkan would silently apply a meaningless block size.
     */
    virtual const char* backendTag() const = 0;

    Solver& solver_; ///< the solver the tuned result is applied to

   private:
    /**
     * @brief One launch-shape candidate: block size and subgrid layout.
     */
    struct Candidate {
        Type::uint32 block = 0; ///< threads per block
        Type::uint32 cols = 0; ///< subgrid count along x
        Type::uint32 rows = 0; ///< subgrid count along y
    };

    /**
     * @brief Block sizes to sweep, clamped to the device's maximum.
     * Falls back to the configured block size when nothing survives the filter, so the sweep always
     * contains the status-quo candidate.
     * @return [std::vector<Type::uint32>] Ascending block sizes, never empty.
     */
    std::vector<Type::uint32> blockCandidates() const;
    /**
     * @brief Subgrid layouts to sweep, bounded by the backend's sizing hints.
     * The configured layout stays first — it is the "no change" option the sweep compares against, so
     * tuning can only improve the status quo. The list is capped at five because every layout is a
     * separately compiled kernel variant. A zero halo (SSFM) launches full-grid kernels on subgrid 0,
     * so only the current layout is returned there.
     * @return [std::vector<std::pair<Type::uint32, Type::uint32>>] (cols, rows) subgrid layouts, current layout first.
     */
    std::vector<std::pair<Type::uint32, Type::uint32>> subgridCandidates() const;
    /**
     * @brief The cross product of the block and subgrid candidate sets.
     * A pinned axis is filtered down to its configured value rather than dropped. The layout axis also
     * stays frozen for fused/auto, which pin a 1x1 layout internally, so a split would only stack halo
     * work on the tile overlap.
     * @return [std::vector<Candidate>] Every block/layout pair to time.
     */
    std::vector<Candidate> candidates() const;

    /**
     * @brief The measured fused execution choice.
     * @note `fused` is the verdict and `tile_c`/`tile_r` the winning tile when it holds. In
     * `auto` mode a false verdict means sequential won; for an explicit `fused` request it
     * means no tile fits and the strategy's own fallback applies.
     */
    struct FusedResult {
        int tile_c = 0;      ///< winning interior tile width (0 when not fused)
        int tile_r = 0;      ///< winning interior tile height (0 when not fused)
        bool fused = false;  ///< whether fused won
    };

    /**
     * @brief One timed fused tile candidate.
     */
    struct FusedTiming {
        int tile_c = 0;   ///< interior tile width
        int tile_r = 0;   ///< interior tile height
        double us = 0.0;  ///< measured per-subgrid fused step in µs
    };

    /**
     * @brief The decomposition of one timed candidate, in µs.
     * @note `proxy_us` is what the sweep ranks on; the components let the fused `auto`
     * decision compare a fused subgrid step against the sequential one on equal terms.
     * For SSFM, which has no subgrids, only `physics_us` is meaningful.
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
     * Installs the candidate's block size and layout, then re-derives the geometry, since kernel
     * emission and launch shape both read it. The proxy is
     * `t_halo + S * k_max * (t_physics + t_sum)`, matching a real step's launch sequence; SSFM has no
     * subgrids, so only its full-grid nonlinear kernel is timed. The physics halo is `halo - 1`, the
     * value currentHaloFor(halo, 1) returns. Envelope group counts arrive as
     * per-launch overrides because the oscillation device buffers are still empty at tuning time. The
     * summation kernel is timed over `ceil(domain / kSummationElementsPerThread)` threads rather than
     * the physics shape, or its cost would be overstated. Bindings use the device address, never
     * devicePtr(), which is null by design on Vulkan. The halo kernel bakes its copy-list length at
     * compile time, so the candidate's map is uploaded before kernelSync; initializeHaloMap overwrites
     * it afterwards and no stale state survives.
     * @param[in] c [const Candidate&] Block size and subgrid layout to install and time.
     * @return [StepTiming] Per-step time decomposed into halo, physics and summation parts.
     */
    StepTiming timeCandidate( const Candidate& c );

    /**
     * @brief The disk-cache key for a fused execution result: launch-shape key, requested
     * mode and plan identity.
     * Extends the launch-shape key with the requested mode, the fixed plan's action count and any
     * explicit tile, since all three are baked into the fused variant. JitCache uses the key verbatim as
     * a file name, so it must be hex rather than the readable string.
     * The refinement level is part of the key when it is not 0.
     * @param[in] level [int] Refinement level the result is for.
     * @return [std::string] Hex key string.
     */
    std::string fusedCacheKey( int level ) const;
    /**
     * @brief Loads the cached fused result; a fused verdict without a usable tile is a miss.
     * @param[in] level [int] Refinement level the result is for.
     * @param[out] out [FusedResult&] Receives the cached mode and tile. Untouched when there is no cache or
     * no cache entry; filled even when the entry is rejected for a fused verdict without a usable tile.
     * @return [bool] true on a usable cache hit, false on a miss or a rejected entry.
     */
    bool loadCachedFused( int level, FusedResult& out ) const;
    /**
     * @brief Persists a fused execution result under the fused cache key.
     * @param[in] level [int] Refinement level the result is for.
     * @param[in] r [const FusedResult&] Fused result to persist.
     */
    void storeCachedFused( int level, const FusedResult& r ) const;

    /**
     * @brief Times every fitting fused tile and fills @p out with the winner and verdict.
     * Only `auto` pays for the sequential reference step, measured through timeCandidate() so the two
     * figures are comparable. The sweep is capped at five tiles because every tile compiles its own
     * variant, and each is kernelSync()ed before timing so the number belongs to that variant rather
     * than an async fallback. An explicit tile that no longer fits warns and falls back to the fit probe
     * instead of failing the run, and the snapshot copy is timed with the kernel because it is part of a
     * real fused step.
     * @param[in] level [int] Refinement level whose subgrid size and key the tiles are measured for.
     * @param[in] requested [ExecutionMode] Fused takes the fastest tile; Auto takes it only when meaningfully
     * faster than sequential.
     * @param[in,out] out [FusedResult&] Receives the winning tile and the mode verdict.
     * @param[in,out] rows [std::vector<FusedTiming>&] Per-tile timings, for the report.
     * @param[in,out] seq_step_us [double&] Sequential subgrid step time.
     * @param[in,out] best_fused_us [double&] Fastest fused subgrid step time, 0 when none fit.
     * @return [bool] false when no tile fits at all, so the caller falls back.
     */
    bool measureFusedExecution( int level, ExecutionMode requested, FusedResult& out,
                                std::vector<FusedTiming>& rows, double& seq_step_us, double& best_fused_us );
    /**
     * @brief Applies a fused execution result to the solver: mode and dispatcher tile.
     * @param[in] level [int] Refinement level the tile is applied to; only level 0 changes the solver's execution mode.
     * @param[in] r [const FusedResult&] Fused result to apply.
     * @param[in] requested [ExecutionMode] Mode the user requested; Auto falls back to sequential when fused does not win.
     * @note An explicit fused request with no fitting tile keeps its mode and lets the plan-record fit
     * probe print the note, which is why only `auto` falls back here.
     */
    void applyFusedResult( int level, const FusedResult& r, ExecutionMode requested );
    /**
     * @brief Writes the fused section of the autotune report.
     * @param[in] level [int] Refinement level the report is for.
     * @param[in] r [const FusedResult&] Fused result being reported.
     * @param[in] rows [const std::vector<FusedTiming>&] Per-tile timings; empty on a cache hit.
     * @param[in] seq_step_us [double] Sequential subgrid step time in microseconds.
     * @param[in] best_fused_us [double] Fastest fused subgrid step time in microseconds, 0 when none fit.
     * @param[in] from_cache [bool] true when the result came from the disk cache rather than a fresh sweep.
     */
    void writeFusedReport( int level, const FusedResult& r, const std::vector<FusedTiming>& rows,
                           double seq_step_us, double best_fused_us, bool from_cache ) const;

    /**
     * @brief The disk-cache key for this {device, driver, precision, grid, flags} run.
     * Identity covers toolchain, precision, grid, halo, iterator, component count, guard defines and
     * the pinned-axis flags. Baked scalar values are deliberately absent: they only recompile a kernel,
     * they never change which launch shape wins.
     * @return [std::string] Key string.
     */
    std::string cacheKey() const;
    /**
     * @brief Loads the cached launch-shape result; an absent or incomplete entry is a miss.
     * @param[in,out] out [Result&] Receives the cached launch shape on a hit; untouched on a miss.
     * @return [bool] true on a usable cache hit, false on a miss.
     */
    bool loadCached( Result& out ) const;
    /**
     * @brief Persists a launch-shape result under this run's cache key.
     * @param[in] r [const Result&] Launch-shape result to persist.
     */
    void storeCached( const Result& r );

    /**
     * @brief Applies the winning layout, leaving any axis the user pinned untouched.
     * @param[in] r [const Result&] Winning launch-shape result to apply.
     */
    void applyResult( const Result& r );

    /**
     * @brief One timed candidate, kept so the report can show the whole sweep, not just the winner.
     */
    struct Timing {
        Candidate candidate; ///< the timed candidate
        double proxy_us = 0.0; ///< its measured per-step proxy in µs
    };

    /**
     * @brief Writes autotune.txt to the `--autotune path` directory, or to the run's `--path`.
     * The file records the conditions the result is valid for — exactly the cache-key fields — because
     * a block size tuned for another grid or device is meaningless rather than merely suboptimal. An
     * empty @p rows means a cache hit, which the report states instead of printing an empty table.
     * @param[in] chosen [const Result&] Launch-shape result being reported.
     * @param[in] rows [const std::vector<Timing>&] Empty on a cache hit, which the report states rather than showing an empty
     * table.
     * @param[in] from_cache [bool] true when the result came from the disk cache rather than a fresh sweep.
     * @note Best-effort: a report that cannot be written must never take the run down.
     */
    void writeReport( const Result& chosen, const std::vector<Timing>& rows, bool from_cache ) const;
};

}
