#pragma once

/**
 * @file kernel_key.hpp
 * @brief Codegen identity of one JIT kernel: the family, element and reduce-map enums and the key.
 *
 * Backend-neutral. KernelRuntime re-exports every name as a nested alias (Key, Family, Elem,
 * ReduceMap), so callers keep spelling `KernelRuntime::Key`.
 */

#include <string>
#include <vector>

#include "backend/halo_types.hpp"
#include "solver/iterator/step_plan.hpp"

namespace PHOENIX {

/**
 * @brief Kernel family; selects the emitted DSL source and skeleton.
 */
enum class KernelFamily {
    Physics,        ///< gp_scalar (RK RHS, scalar + TE/TM, all features)
    SumToInput,     ///< intermediate K sums (out = in + dt * sum)
    AddToInput,     ///< final K sums (io += dt * sum)
    Error,          ///< adaptive error sums (rk_error += |dt * sum|^2)
    LinearFourier,  ///< SSFM linear half-step
    Nonlinear,      ///< SSFM nonlinear full-step
    Independent,    ///< SSFM pulse/stochastic/swap step
    FftMask,        ///< spectral-analysis mask: data/N * mask
    FftShift,       ///< 2-D quadrant swap of a real filter mask
    HaloSync,       ///< cross-subgrid halo copy via the halo map
    HaloToSubgrid,  ///< full grid -> halo-padded subgrids
    HaloToFull,     ///< halo-padded subgrids -> full grid
    ReduceBlocks,   ///< pass 1: per-block partials
    ReduceFinish,   ///< pass 2: single-block finish
    ReduceExtremaBlocks, ///< extrema pass 1: per-block {min, max} partials
    ReduceExtremaFinish, ///< extrema pass 2: single-block {min, max} fold
    ReduceStatsBlocks,  ///< stats pass 1: per-block {abs2 min/max, Re min/max, Im min/max, sum|z|}
    ReduceStatsFinish,  ///< stats pass 2: single-block stats fold
    RngGaussian,    ///< Philox Gaussian noise fill
    RngUniform,     ///< Philox uniform noise fill
    NoiseConvolve,  ///< separable Gaussian convolution pass
    NoiseScale,     ///< in-place per-channel rescale
    BandwidthProbe, ///< STREAM-style copy; measures achievable bandwidth
    FusedRK,        ///< whole fixed-step stage sequence in one tiled kernel
    Gather,         ///< full grid -> compact region/point/line gather
    EnvelopeFill,   ///< device-side envelope fill: matrix = phx_env_<slot>(...)
    SpectralExtend, ///< SSFM: compact field -> reflected spectral domain, odd or even per axis
    LevelTransfer,  ///< refinement zones: fill (zero / interpolate / copy) and restrict between level atlases, driven by index tables
};

/**
 * @brief The table-driven transfers of the level_transfer kernel.
 * @note `Fill` is one table of the three disjoint entry kinds zero, interpolate and copy (in this order); `Restrict` averages children into parents.
 * `Add` (`dst += src`) and `Diff` (`dst = src - dst`) act on the same cell of two matrices of one atlas, selected by a table of cells; they carry an
 * FFT filter's correction to the levels. `Copy` (`dst[dst_idx[e]] = src[src_idx[e]]`) moves cells between two atlases of one level, from the atlas a zone change replaces into the new one. The numeric values are the kernel's `PHOENIX_TRANSFER_MODE` and part of the codegen identity.
 */
enum class TransferMode { Fill = 0, Restrict = 1, Add = 2, Diff = 3, Copy = 4 };

/**
 * @brief Element type of the buffer a utility family operates on: Complex (two reals) or
 * Real (one real). The DSL source differs per element type.
 */
enum class KernelElem { Complex, Real };

/**
 * @brief Pre-reduction map for the reduce-family pass-1 kernels.
 * @note Sum keeps the element's own family; Abs2 is |x|^2, Abs is |x|, Re and Im are the
 * parts, all with a real accumulator. The map is baked into the emitted pass-1 source, so
 * one compiled variant serves exactly one map.
 */
enum class KernelReduceMap { Sum, Abs2, Abs, Re, Im };

/**
 * @brief Codegen identity of one kernel: family + baked parameters + flags.
 */
struct KernelKey {
    KernelFamily family = KernelFamily::Physics; ///< which kernel family to emit
    int level = 0;              ///< Refinement level whose geometry the kernel is emitted for (0 = the base grid, `system.p`). Part of the codegen identity because geometry and grid-dependent scalars are baked; level 0 leaves the selector string unchanged.
    int stage = 0;              ///< 1..k_max for physics/summation
    int ch = 0;                 ///< baked current halo (0 for full-grid kernels)
    double w = 0.0;             ///< baked RK stage abscissa (physics)
    bool complex_dt = false;    ///< summation: -i*dt update
    bool reset = true;          ///< error only: overwrite (true) vs accumulate
    std::vector<double> weights;///< summation: Butcher coefficients
    int components = 0; ///< Number of declared state components the kernel was emitted over. @note Part of the codegen identity: the emitted source carries every component's accessor, so two systems with different component counts cannot share a variant. LevelTransfer: the number (1..4) of component pairs one launch transfers; the launch then has `n` = table entries times components threads.
    std::string hook_target; ///< The state component a summation kernel writes. Selects the system summation-hook statements for `out(<hook_target>)` and is part of the kernel identity (plus and minus variants differ).
    KernelElem elem = KernelElem::Complex;  ///< halo / reduce element type
    KernelReduceMap map = KernelReduceMap::Sum; ///< reduce pass-1 map
    int axis = 0;               ///< noise_convolve: 0=horizontal, 1=vertical
    int n = 0;                  ///< linear domain (reduce count / RNG count / convolve area) — part of the cache identity
    int reduce_cols = 0; ///< Strided reduce pass 1: the reduction domain is `n` interior elements laid out as `rows x reduce_cols` with `reduce_stride` between rows (0/0 = contiguous). Part of the codegen identity because the index remap is baked.
    int reduce_stride = 0; ///< Strided reduce pass 1: element distance between consecutive rows of the reduction domain; see `reduce_cols`.
    int gather_x0 = 0, gather_y0 = 0, gather_sx = 1, gather_sy = 1; ///< Gather family: the global region (origin, strides) and the compact output shape. `gather_full_w` is the source full-grid row stride. Baked into the emitted body and part of the codegen identity.
    int gather_out_w = 0, gather_full_w = 0; ///< Gather family: row width of the compact output and row stride of the full-grid source.
    HaloTransferGeometry grid;  ///< halo scatter/gather: the MATRIX's own layout (may differ from the solver's, e.g. the 1x1 halo-0 fft display matrices)
    StepPlan fused_plan; ///< FusedRK: the fixed-step plan to inline, and the interior tile size (cells per block). Both are part of the codegen identity — the emitted source bakes every stage's abscissa/weights and the tile shape.
    int fused_tile_c = 0; ///< FusedRK: interior tile width in cells.
    int fused_tile_r = 0; ///< FusedRK: interior tile height in cells.
    bool halo_walls_only = false; ///< HaloSync: rewrite only the ghosts of a physical wall edge, leaving copied ghosts (periodic wrap, subgrid seams) as the stage launches evolved them. Part of the codegen identity.
    int fused_wall_edges = 0; ///< FusedRK: FusedWallEdge bits of the subgrid's edges on a physical wall (see fusedWallEdges()). Part of the codegen identity: the emitted wall fill is specific to the edge set.

    TransferMode transfer_mode = TransferMode::Fill; ///< LevelTransfer: which transfer the kernel performs.
    int transfer_taps = 0; ///< LevelTransfer: source cells per table entry (16 for the fill's interpolation, 4 or 16 for the restriction). Baked into the kernel body.
    int transfer_zeros = 0; ///< LevelTransfer fill: number of leading table entries that are zeroed. Baked into the kernel body.
    int transfer_interps = 0; ///< LevelTransfer fill: number of table entries after the zeroed ones that are interpolated; the remaining entries are copies. Baked into the kernel body.

    std::string env_fill_slot; ///< EnvelopeFill: the slot to materialize. Part of the codegen identity (the emitted helper and body are slot-specific).

    /**
     * @brief Deterministic codegen-selector key (family + stage + ch + w +
     * element/map/axis/n + weights + hook target + fused plan + component
     * count, plus the refinement level when it is not 0). The six legacy feature booleans are deliberately absent: the
     * feature identity lives in the evaluated guard define map, which
     * KernelRuntime::emitKernel() folds into the variant group. The full compiled kernel
     * identity additionally folds in geometry, block size, system and the
     * emitted-source hash.
     * Field order is part of the identity: the string is hashed into the kernel's entry name and the
     * disk-cache key, so reordering or reformatting a field invalidates every cached kernel.
     * @return [std::string] The selector string, deterministic for equal keys.
     */
    std::string cacheKey() const;
};

/**
 * @brief DSL entry-name stem of a kernel family.
 * @param[in] family [KernelFamily] The family to name.
 * @return [const char*] A static string such as "gp_scalar"; "kernel" for an out-of-range value.
 */
const char* kernelFamilyName( KernelFamily family );

/**
 * @brief Shortest round-trip decimal literal for a baked scalar.
 * Uses snprintf rather than a stream because KernelKey::cacheKey() runs on the per-launch hot path
 * in the non-recorded modes.
 * @param[in] value [double] The value to format.
 * @return [std::string] The value in `%.17g` form.
 */
std::string kernelLiteral( double value );

/**
 * @brief Slang fp64 literal for a baked scalar; the backend spelling of `DSL::doubleLiteral()`.
 * Slang's double suffix `lf` is only valid on a floating literal, so an integer-valued
 * `%.17g` result (`0`, `5`) gets a `.0` before the suffix.
 * @param[in] value [double] The value to format.
 * @return [std::string] `%.17g` form that always contains a decimal point or exponent, followed by `lf`.
 */
std::string kernelWideLiteral( double value );

/**
 * @brief "1" or "0", the form the emitted `#define`s expect.
 * @param[in] value [bool] The flag to render.
 * @return [const char*] A static string.
 */
const char* kernelFlagText( bool value );

}
