#pragma once

/**
 * @file fused_emitter.hpp
 * @brief Fused Runge-Kutta kernel generator: one kernel per subgrid tile.
 *
 * The generated kernel computes the whole stage sequence locally and writes only
 * the final state, so a step costs one global load and one global store per cell
 * instead of the `2*s` of the global-intermediate path.
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"
#include "dsl/summation_emitter.hpp"
#include "solver/iterator/step_plan.hpp"

namespace PHOENIX::DSL {

/**
 * @brief One active state component of the fused kernel plus its summation hook.
 *
 * The caller derives the list from the physics source's `out_<name>` declarations
 * and supplies a hook only for the components that need one.
 */
struct FusedComponent {
    std::string name;              ///< state matrix name (no `in_`/`out_` prefix)
    std::vector<VectorType> types; ///< declared complex type union (highest first)
    SummationOptions hook;         ///< summation hook for `out(<name>)`; empty = none
};

/**
 * @brief Wall rule of one axis for the fused kernel's stage-input ghost cells.
 */
struct FusedWall {
    int rule = -1;       ///< -1 leaves the ghost cells to the stage region (periodic axis); 0 zero, 2 absorber, 3 Dirichlet, 4 Neumann, as in halo_sync.
    double value = 0.0;  ///< Dirichlet value, or the absorber coefficient c in [0, 1] (the ghost is (1 - c) times the adjacent interior cell, the factor rounded to the scalar type exactly like halo_sync's `PHOENIX_KEEP_*`).
    double slope = 0.0;  ///< Neumann flux times cell size.
};

/**
 * @brief Subgrid edges that lie on the physical domain boundary, as a bit set for FusedOptions::wall_edges.
 */
enum FusedWallEdge : int {
    FusedEdgeLeft = 1,   ///< First interior column of the subgrid is the domain's first column.
    FusedEdgeRight = 2,  ///< Last interior column of the subgrid is the domain's last column.
    FusedEdgeTop = 4,    ///< First interior row of the subgrid is the domain's first row.
    FusedEdgeBottom = 8  ///< Last interior row of the subgrid is the domain's last row.
};

/**
 * @brief Inputs for emitFusedSource().
 */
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
    int stencil_radius = 1; ///< Neighbour radius of the physics stencil (1 for 5/3-point bodies, 2 for a 4th-order 9-cell/5-cell one). Each stage consumes this many rings, so the tile halo must be at least stages*radius.

    FusedWall wall_x;              ///< Rule of the left and right edges.
    FusedWall wall_y;              ///< Rule of the top and bottom edges.
    int wall_edges = 0;            ///< FusedWallEdge bits of the subgrid's edges on a physical wall; each such edge's ghost cells are rewritten for every stage input after the first. 0 emits no fill (periodic, or an inner subgrid).
    bool complex_dt = false;       ///< apply the step as -i*dt (imaginary time)
    PrecisionCeiling ceiling = PrecisionCeiling::FP64; ///< run precision ceiling

    std::vector<VectorType> complex_types = { VectorType::Complex64, VectorType::Complex32 }; ///< Type unions for the state tiles and the real scalars.
    std::vector<VectorType> real_types = { VectorType::Float64, VectorType::Float32 }; ///< Type union for the real scalars (highest first).

    long long max_shared_bytes = 48 * 1024; ///< Static `groupshared` budget; `FusedGeometry::fits` reports against it.
};

/**
 * @brief The tiling/geometry the emitted source was generated for.
 */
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
    long long shared_bytes = 0; ///< groupshared bytes the emitted kernel requests: `(stages + 2) * tw * th` elements per tiled component, each at that component's resolved element size; point-local components add nothing
    bool fits = false;     ///< shared_bytes <= FusedOptions::max_shared_bytes
};

/**
 * @brief The generated fused kernel source plus its tile geometry.
 */
struct FusedSpec {
    DslSource source;      ///< metadata + generated body
    FusedGeometry geometry;///< tiling the caller must bake into the EmitConfig
};

/**
 * @brief Builds the fused kernel's source and geometry from @p opts.
 * A block loads the padded `(tile_c + 2H) x (tile_r + 2H)` tile into groupshared
 * memory and computes stage `s` over `[s, P-1-s]` in padded coordinates, mirroring
 * `Dispatcher::currentHaloFor`, so each stage's bounds are compile-time literals.
 * Blocks overlap by `2H` and only the tile interior is written back. The inlined
 * body keeps its global padded index `i` for the auxiliary envelope matrices while
 * the shared tiles are indexed by the tile-local `phx_li`.
 *
 * Each active component is classified on the flag-resolved body. A component whose every
 * `in_<c>[...]` / `out_<c>[...]` access indexes exactly `i` is point-local: no other cell
 * reads it, so its `cur`, `x` and K values live in per-thread arrays of
 * `PHOENIX_FUSED_CPT` slots indexed by the cell-loop iteration `phx_j`, take no
 * groupshared memory and skip the wall fill. Every other component gets `stages + 2`
 * groupshared tiles. All cell loops share one unrolled thread-to-cell mapping
 * (`phx_cell = phx_tid + phx_j * PHOENIX_BLOCK_SIZE`), so slot `phx_j` is the same cell in
 * every loop. Because the classification follows @p opts.flags, re-emitting under a
 * different guard state re-classifies. Each stage declares its own
 * abscissa `var w`; a summation hook runs with `w = 0`, so under `EmitConfig::stage_time`
 * it reads the step-start time like the sequential summation kernel. Host-only and
 * backend-neutral: it builds a `DslSource` and hands it to `emitKernel`.
 *
 * A radius-R derivative consumes R rings per stage, so the tile halo must satisfy
 * `halo >= stages * stencil_radius` or the first stage already reads outside the loaded
 * tile. The write region is the tile interior — the intersection of all K stages, and
 * never smaller than the tile's own halo.
 * @param[in] opts [const FusedOptions&] Physics body, step plan, components, tile geometry and flags.
 * @throws std::runtime_error When the options are inconsistent or the plan cannot be inlined.
 * @return [FusedSpec] The generated source and the geometry the caller bakes into the
 *         `EmitConfig` (`kind = Fused`, the `fused_*` fields and `geometry`).
 */
FusedSpec emitFusedSource( const FusedOptions& opts );

}
