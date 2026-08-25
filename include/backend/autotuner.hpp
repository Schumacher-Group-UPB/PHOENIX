#pragma once

// The launch-shape autotuner (include/backend/autotuner.hpp +
// source/backend/autotuner.cu, subplan 19; made backend-agnostic in subplan 21).
//
// Single responsibility: for the current {device, driver, precision, grid,
// feature flags} pick the fastest {block size, subgrid layout} and persist it
// in the JIT disk cache so a device+grid only tunes once. Runs inside
// Solver::initialize BEFORE the subgrid geometry is derived, so the winning
// layout flows into the real matrix allocation and halo map.
//
// The sweep times a full per-step proxy per candidate on scratch buffers
// (physics stage-1 kernel, one representative summation kernel, one halo-sync)
// with a warm-up + steady-state median. Tuning changes launch shape only, so
// results are bit-identical (per-step proxy, D-41). Manual --blocksize / --sg
// freeze their axis; --autotune off and --jit nocache disable tuning.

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

// Backend-agnostic. The sweep, the candidate space, the per-step proxy, the
// cache and the apply step are all expressed against the neutral KernelRuntime
// and Dispatcher, so they are shared; only three things are genuinely
// backend-specific and they are the virtuals at the bottom of this class:
// the device's block-size limit, the wall-clock timer, and the backend's name
// in the cache key. Backends provide a concrete subclass via
// Dispatcher::makeAutotuner().
class Autotuner {
   public:
    // The tuned launch configuration.
    struct Result {
        Type::uint32 block_size = 0;
        Type::uint32 subgrid_cols = 0;
        Type::uint32 subgrid_rows = 0;
    };

    explicit Autotuner( Solver& solver );
    virtual ~Autotuner() = default;

    Autotuner( const Autotuner& ) = delete;
    Autotuner& operator=( const Autotuner& ) = delete;

    // Run the sweep (or load a cached result) and apply the winner to
    // system.block_size + system.p.subgrids_columns/rows. Skips when tuning is
    // disabled, both axes are manually overridden, or the JIT disk cache is
    // absent. Best-effort: on any failure the solver's current settings stay
    // untouched.
    void apply();

   protected:
    // ---- the backend seam ---------------------------------------------- //

    // Largest launchable block size on the running device. Bounds the sweep:
    // a candidate above it is not merely slow, it fails to launch.
    virtual Type::uint32 maxThreadsPerBlock() const = 0;

    // Median wall-clock microseconds for one `launch()`, over the configured
    // warm-up + repetition counts. The backend owns this because timing a GPU
    // launch means using its own event/query mechanism, and because it must
    // decide what "finished" means (CUDA: event + device sync).
    virtual double timeKernel( const std::function<void()>& launch ) = 0;

    // Median of a timing sample — the steady-state protocol's summary
    // statistic (robust to one-off clock/boost outliers). Lives here rather
    // than in the .cu's anonymous namespace so every backend's timeKernel()
    // reduces its samples the same way; a backend that used the mean instead
    // would make its numbers incomparable with the others'.
    static double medianOf( std::vector<double> samples );

    // The backend's identity in the tuning cache key, e.g. "cuda" / "spirv".
    // A tuning result is a launch shape for ONE backend's kernels; serving a
    // CUDA result to Vulkan would silently apply a meaningless block size.
    virtual const char* backendTag() const = 0;

    Solver& solver_;

   private:
    struct Candidate {
        Type::uint32 block = 0;
        Type::uint32 cols = 0;
        Type::uint32 rows = 0;
    };

    // ---- candidate space ---- //
    std::vector<Type::uint32> blockCandidates() const;
    std::vector<std::pair<Type::uint32, Type::uint32>> subgridCandidates() const;
    std::vector<Candidate> candidates() const;

    // ---- timing (warm-up + steady-state median, backend timer) ---- //
    // Returns the full per-step proxy in µs: t_halo + S*k_max*(t_phys+t_sum)
    // for RK, t_nonlinear for SSFM.
    double timeCandidate( const Candidate& c );

    // ---- cache ---- //
    std::string cacheKey() const;
    bool loadCached( Result& out ) const;
    void storeCached( const Result& r );

    void applyResult( const Result& r );

    // ---- report ---- //
    // One timed candidate, kept so the report can show the whole sweep and not
    // just the winner — the runner-up's margin is what tells you whether the
    // choice was decisive or a coin flip.
    struct Timing {
        Candidate candidate;
        double proxy_us = 0.0;
    };

    // Writes autotune.txt to `--autotune path <dir>`, or the run's --path when
    // that is empty. `rows` is empty on a cache hit, which the report says
    // explicitly rather than showing an empty table. Best-effort: a report that
    // cannot be written must never take the run down with it.
    void writeReport( const Result& chosen, const std::vector<Timing>& rows, bool from_cache ) const;
};

} // namespace PHOENIX
