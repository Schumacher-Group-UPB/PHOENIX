#pragma once

/**
 * @file fused_emitter.hpp
 * @brief The fused Runge-Kutta kernel generator (D1 subplan 07).
 *
 * Given the active system's physics body (a `DslSource`), a generated fixed-step
 * `StepPlan` and the per-component summation hook, emit ONE kernel that computes
 * the whole stage sequence for a subgrid tile locally and writes only the final
 * state. The intermediate K stages and the evolving state live in `groupshared`
 * tiles, so a step does one global load and one global store per cell instead of
 * the `2*s` (or more) of the global-intermediate path.
 *
 * @par Tiling
 * A block produces a `tile_c x tile_r` interior tile. It loads the full
 * `(tile_c + 2H) x (tile_r + 2H)` padded tile (H = the solver's `halo_size`)
 * into shared memory, computes stage `s` over the region still valid after the
 * stencil has been applied `s` times — `[s, P-1-s]` in padded coordinates,
 * exactly mirroring `Dispatcher::currentHaloFor` — and writes the final sum over
 * `[S, P-1-S]`. Blocks overlap by `2H`; only the interior of each tile is written
 * back, so the overlap is benign.
 *
 * @par The index model
 * The physics body is inlined verbatim once per stage. Its `out(<c>)` accesses
 * become the stage's shared tile and its `in(<c>)` accesses the previous stage's
 * working tile, so the body text is unchanged apart from a token rewrite inside
 * the `[...]` index. The body's `i` stays the GLOBAL padded index (the auxiliary
 * envelope matrices `pump`/`pulse`/`potential`/`dW` are laid out on that index
 * with the global `stage_stride`), while the shared tiles are indexed by the
 * tile-local `phx_li`. `row_stride` / `stage_stride` keep their global values.
 *
 * The per-stage valid regions shrink by one ring per stage, which is why the
 * generated source carries each stage's region bounds as compile-time literals.
 *
 * HOST-ONLY and backend-neutral (no device headers): it builds a `DslSource` and
 * hands it to `emitKernel`, so the fused kernel gets the same skeleton, ABI and
 * bake machinery as every other kernel.
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/summation_emitter.hpp"
#include "solver/iterator/step_plan.hpp"

namespace PHOENIX::DSL {

/**
 * @brief One active state component of the fused kernel plus its hook.
 *
 * The component list is normally derived by `emitFusedSource` from the physics
 * source's `out_<name>` declarations; `hook` is looked up by `name` when the
 * caller supplied one for this component.
 */
struct FusedComponent {
    std::string name;              ///< state matrix name (no `in_`/`out_` prefix)
    std::vector<VectorType> types; ///< declared complex type union (highest first)
    SummationOptions hook;         ///< summation hook for `out(<name>)`; empty = none
};

/** @brief Inputs for emitFusedSource(). */
struct FusedOptions {
    DslSource physics;             ///< physics body (accessors already `in_<c>`/`out_<c>`)
    StepPlan plan;                 ///< the FIXED-step plan to inline
    std::vector<FusedComponent> components; ///< active components (from the document)
    std::map<std::string, std::string> flags; ///< baked feature flags (active filter)

    int subgrid_N_c = 0;           ///< one subgrid's interior width
    int subgrid_N_r = 0;           ///< one subgrid's interior height
    int halo = 0;                  ///< solver halo_size (== the fused input halo)
    int row_offset = 0;            ///< padded subgrid row stride (N_c + 2*halo)
    int tile_c = 0;                ///< interior tile width (cells)
    int tile_r = 0;                ///< interior tile height (cells)
    /// Neighbour radius of the physics stencil (1 = the historical 5/3-point
    /// bodies; 2 = a 4th-order 9-cell/5-cell stencil). Each stage consumes this
    /// many rings, so the tile halo must be at least stages*radius.
    int stencil_radius = 1;

    bool complex_dt = false;       ///< apply the step as -i*dt (imaginary time)
    PrecisionCeiling ceiling = PrecisionCeiling::FP64; ///< run precision ceiling

    /// Type unions for the state tiles and the real scalars.
    std::vector<VectorType> complex_types = { VectorType::Complex64, VectorType::Complex32 };
    std::vector<VectorType> real_types = { VectorType::Float64, VectorType::Float32 };

    /// Static `groupshared` budget; `FusedGeometry::fits` reports against it.
    long long max_shared_bytes = 48 * 1024;
};

/** @brief The tiling/geometry the emitted source was generated for. */
struct FusedGeometry {
    int tile_c = 0;        ///< interior tile width
    int tile_r = 0;        ///< interior tile height
    int tw = 0;            ///< tile width including halo
    int th = 0;            ///< tile height including halo
    int halo = 0;          ///< solver halo_size
    int stencil_radius = 1;///< neighbour radius of the inlined physics stencil
    int blocks_c = 0;      ///< tiles along the width
    int blocks_r = 0;      ///< tiles along the height
    int stages = 0;        ///< number of RK stages inlined
    long long shared_bytes = 0; ///< groupshared bytes the emitted kernel requests
    bool fits = false;     ///< shared_bytes <= FusedOptions::max_shared_bytes
};

/** @brief The generated fused kernel source plus its tile geometry. */
struct FusedSpec {
    DslSource source;      ///< metadata + generated body
    FusedGeometry geometry;///< tiling the caller must bake into the EmitConfig
};

/**
 * @brief Build the fused fixed-step kernel source.
 *
 * @param opts  the physics body, fixed plan, components/hooks and tile geometry.
 * @return the generated source and the geometry the caller bakes into the
 *         `EmitConfig` (`kind = Fused`, `fused_*` fields, `geometry`).
 * @throws std::runtime_error when the plan is adaptive (fused is fixed-step
 *         only), when the physics source is empty, or when no state component is
 *         active under the baked flags.
 */
FusedSpec emitFusedSource( const FusedOptions& opts );

} // namespace PHOENIX::DSL
