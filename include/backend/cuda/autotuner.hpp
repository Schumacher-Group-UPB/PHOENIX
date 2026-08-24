#pragma once

// The launch-shape autotuner (include/backend/cuda/autotuner.hpp +
// source/backend/cuda/solver/autotuner.cu, subplan 19).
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

#include "cuda/typedef.cuh"

namespace PHOENIX {

class Solver;

class Autotuner {
   public:
    // The tuned launch configuration.
    struct Result {
        Type::uint32 block_size = 0;
        Type::uint32 subgrid_cols = 0;
        Type::uint32 subgrid_rows = 0;
    };

    explicit Autotuner( Solver& solver );

    // Run the sweep (or load a cached result) and apply the winner to
    // system.block_size + system.p.subgrids_columns/rows. Skips when tuning is
    // disabled, both axes are manually overridden, or the JIT disk cache is
    // absent. Best-effort: on any failure the solver's current settings stay
    // untouched.
    void apply();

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

    // ---- timing (CUDA events, warm-up + steady-state median) ---- //
    // Returns the full per-step proxy in µs: t_halo + S*k_max*(t_phys+t_sum)
    // for RK, t_nonlinear for SSFM.
    double timeCandidate( const Candidate& c );
    double timeKernel( const std::function<void()>& launch );

    // ---- cache ---- //
    std::string cacheKey() const;
    bool loadCached( Result& out ) const;
    void storeCached( const Result& r );

    void applyResult( const Result& r );

    Solver& solver_;
};

} // namespace PHOENIX
