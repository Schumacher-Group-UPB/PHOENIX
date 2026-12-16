#pragma once

/**
 * @file kernel_format.hpp
 * @brief The PHOENIX DSL kernel source format — data model only.
 *
 * The contract between the hand-written parser and the JIT compile pipeline: a
 * metadata block plus a verbatim Slang body. No code generation lives here.
 */

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <cstddef>

namespace PHOENIX::DSL {

/**
 * @brief The datatype catalog used by DSL declarations.
 */
enum class VectorType : std::uint8_t {
    Int32,     ///< 32-bit signed integer.
    Int64,     ///< 64-bit signed integer.
    Float16,   ///< IEEE half.
    Float32,   ///< IEEE single.
    Float64,   ///< IEEE double.
    Complex32, ///< two fp32 lanes (8 bytes).
    Complex64, ///< two fp64 lanes (16 bytes).
};

inline constexpr VectorType kCanonicalVectorOrder[] = {
    VectorType::Int32, VectorType::Int64, VectorType::Float16,
    VectorType::Float32, VectorType::Float64,
    VectorType::Complex32, VectorType::Complex64,
}; ///< Canonical member order of the per-kernel Arguments struct: only the vectors a kernel actually uses are emitted, in this fixed order so output is deterministic.
inline constexpr std::size_t kVectorTypeCount = 7; ///< Number of entries in kCanonicalVectorOrder.

/**
 * @brief Metadata spelling of a catalog type ("int32", "complex64", ...).
 *
 * Header-only inline so the always-built main binary (DeviceArguments buffer
 * names) shares the catalog without depending on the DSL library.
 * @param[in] t [VectorType] Catalog type.
 * @return [const char*] Lower-case type token, or "?" for an invalid value.
 */
inline const char* vectorTypeName( VectorType t ) {
    switch ( t ) {
        case VectorType::Int32: return "int32";
        case VectorType::Int64: return "int64";
        case VectorType::Float16: return "float16";
        case VectorType::Float32: return "float32";
        case VectorType::Float64: return "float64";
        case VectorType::Complex32: return "complex32";
        case VectorType::Complex64: return "complex64";
    }
    return "?";
}

/**
 * @brief Slang element type for a StructuredBuffer of @p t ("int", "half",
 *        "complex<float>", ...).
 * @param[in] t [VectorType] Catalog type.
 * @return [std::string] Slang element type name.
 */
std::string slangElementType( VectorType t );

/**
 * @brief Slang fp64 literal for a baked constant.
 * Slang reads an unsuffixed floating literal as `float`, so `double(0.1)` rounds to fp32
 * before the cast; the `lf` suffix keeps the full double. The suffix is only valid on a
 * floating literal, so an integer-valued `%.17g` result (`0`, `5`) gets a `.0` first.
 * @param[in] value [double] The value to format.
 * @return [std::string] `%.17g` form that always contains a decimal point or exponent, followed by `lf`.
 */
std::string doubleLiteral( double value );

/**
 * @brief Arguments struct member name for @p t (the catalog spelling).
 *
 * Body access is `arguments.<member>[i]`.
 * @param[in] t [VectorType] Catalog type.
 * @return [const char*] Same string as vectorTypeName().
 */
inline const char* vectorMemberName( VectorType t ) {
    return vectorTypeName( t );
}

/**
 * @brief Parses a metadata type token into @p out; false when @p s is not a catalog type.
 * @param[in] s [const std::string&] Type token such as "complex64".
 * @param[in,out] out [VectorType&] Receives the parsed type on success.
 * @return [bool] true when @p s names a catalog type.
 */
bool vectorTypeFromString( const std::string& s, VectorType& out );

/**
 * @brief Element size in bytes of a catalog value.
 *
 * Header-only constexpr so the always-built main binary (DeviceArguments) can use
 * it even when the DSL library is not compiled in.
 * @param[in] t [VectorType] Catalog type.
 * @return [std::size_t] Size in bytes; 0 for an invalid value.
 */
inline constexpr std::size_t vectorTypeSize( VectorType t ) {
    switch ( t ) {
        case VectorType::Int32: return 4;
        case VectorType::Int64: return 8;
        case VectorType::Float16: return 2;
        case VectorType::Float32: return 4;
        case VectorType::Float64: return 8;
        case VectorType::Complex32: return 8;
        case VectorType::Complex64: return 16;
    }
    return 0;
}

/**
 * @brief Precision rank within a family: Int32<Int64, Float16<Float32<Float64,
 *        Complex32<Complex64.
 *
 * Used by the "highest allowed <= ceiling" rule.
 * @param[in] t [VectorType] Catalog type.
 * @return [int] Rank within the family (0 lowest), or -1 for an invalid value.
 * @note One shared scale covers real, integer and complex: rank is only compared within
 *       a family, and integer precision is not subject to the fp ceiling.
 */
int vectorRank( VectorType t );

/**
 * @brief True when @p a and @p b belong to the same family (integer, real or complex).
 * @param[in] a [VectorType] First type.
 * @param[in] b [VectorType] Second type.
 * @return [bool] True when both types are integer, both real or both complex.
 */
bool sameFamily( VectorType a, VectorType b );

/**
 * @brief Runtime precision ceiling for the DSL paths.
 */
enum class PrecisionCeiling {
    FP16, ///< half-precision ceiling.
    FP32, ///< single-precision ceiling.
    FP64, ///< double-precision ceiling.
};

/**
 * @brief Name of a precision ceiling ("fp16" / "fp32" / "fp64").
 * @param[in] c [PrecisionCeiling] Ceiling to name.
 * @return [const char*] Lower-case ceiling name.
 */
const char* precisionCeilingName( PrecisionCeiling c );

/**
 * @brief A parsed scalar declaration (`name : type | type ...`).
 */
struct DeclaredScalar {
    std::string name;              ///< declared name.
    std::vector<VectorType> types; ///< declared list, highest first
};

/**
 * @brief A parsed matrix declaration (`name : type | ... & matrix`).
 */
struct DeclaredMatrix {
    std::string name;              ///< declared name.
    std::vector<VectorType> types; ///< declared list, highest first
    bool pointer_array = false;    ///< `& matrix*`: binds the device array of per-subgrid base pointers (T**) instead of one subgrid's data (halo kernels)
};

/**
 * @brief A `-- Shared --` declaration: a per-block `groupshared` array.
 *
 * Slang only allows `groupshared` at file scope, so the skeleton emits it ahead
 * of the entry. Purely compile-time storage: no launch argument, no scalar buffer.
 */
struct DeclaredShared {
    std::string name;              ///< declared name.
    std::vector<VectorType> types; ///< declared list, highest first
    int extent = 0;                ///< element count; 0 = PHOENIX_BLOCK_SIZE
};

/**
 * @brief The parsed metadata model: declarations plus the verbatim body.
 *
 * Syntax: a `# PHOENIX DSL kernel` line, then `-- Input --` / `-- Output --` /
 * `-- Shared --` sections of `name : T1 | T2 ... [& matrix]`, then `-- Kernel --`
 * and the body verbatim.
 * @code -- Input --
 *   in_wf : complex64 | complex32 & matrix   // prefer fp64, accept fp32
 *   g_c : float64 | float32                  // scalar param -> arguments vector
 *   -- Kernel --
 *   <verbatim Slang body>
 * @endcode A `& matrix` name binds a device buffer; a bare name binds a scalar in the
 * per-kernel `Arguments` struct, read as `arguments.<type>[index]`. Type lists are
 * highest-first and must be family-homogeneous, and the emitter picks the highest
 * declared type the ceiling permits, refusing the kernel rather than demoting
 * below the declaration. A type position may instead be an alias token `$NAME`
 * from `EmitConfig::type_aliases`. Baked scalars become `#define name T(lit)`;
 * geometry is always baked via `PHOENIX_GEOM_*`.
 *
 * The body may reference the reserved names `i` (padded-subgrid index),
 * `row_stride` and `stage_stride` (padded width and area), `arguments`, and `tid`.
 */
struct DslSource {
    std::vector<DeclaredScalar> scalars; ///< parsed scalar declarations.
    std::vector<DeclaredMatrix> inputs;  ///< parsed input matrix declarations.
    std::vector<DeclaredMatrix> outputs; ///< parsed output matrix declarations.
    std::vector<DeclaredShared> shared;  ///< parsed -- Shared -- declarations.
    std::string body;                    ///< verbatim Slang body.

    /**
     * @brief Whether nothing at all was declared.
     * @return [bool] True when no scalar, matrix, shared declaration or body text is present.
     */
    bool empty() const {
        return scalars.empty() && inputs.empty() && outputs.empty() && shared.empty() && body.empty();
    }
};

/**
 * @brief Subgrid geometry baked into the skeleton.
 *
 * Values follow the solver's KernelParameters naming: row_offset =
 * N_c + 2*halo, N2_with_halo = row_offset * (N_r + 2*halo).
 *
 * The `subgrid_*` / `subgrids_*` fields are only set for the cross-subgrid halo
 * family and default to 0 (the skeleton omits the corresponding defines then).
 */
struct GridGeometry {
    int N_c = 0;          ///< interior width.
    int N_r = 0;          ///< interior height.
    int halo = 0;         ///< halo ring width.
    int ch = 0;           ///< current halo (0 for the first K stage)
    int row_offset = 0;   ///< N_c + 2*halo (padded row width).
    int subgrid_N_c = 0;       ///< one subgrid's interior width
    int subgrid_N_r = 0;       ///< one subgrid's interior height
    int subgrids_columns = 0;  ///< subgrids along the width
    int subgrids_rows = 0;     ///< subgrids along the height
    int subgrid_halo = 0; ///< The MATRIX's halo ring; the launch-domain `halo` stays 0 for full-grid and whole-grid kernels, so the subgrid halo needs its own define.
};

/**
 * @brief Skeleton addressing prologue shapes.
 *
 * All expose `i` (padded-subgrid index), `row_stride` and `stage_stride`; Linear
 * additionally exposes `local_tid` and `group_id` for block reductions.
 * Full-grid and whole-grid kernels pass the geometry {count, 1, 0, 0, count},
 * which degenerates the Subgrid prologue to `i = tid` over `count`.
 */
enum class SkeletonKind {
    Subgrid, ///< subgrid+halo addressing prologue.
    Linear,  ///< flat linear addressing prologue (exposes local_tid / group_id).
    Fused,   ///< tiled fused-RK prologue (multi-tile blocks + groupshared tiles).
};

/**
 * @brief Codegen target: which backend the emitted source is compiled for.
 *
 * Baked as `#define PHOENIX_TARGET_CUDA 0|1` / `PHOENIX_TARGET_VULKAN 0|1`, so a
 * body can carry backend-specialized sections behind `#if`. The same source still
 * takes one slangc invocation per target; the defines only steer the preprocessor.
 * @note The target is part of the emitted-source hash and the disk-cache tag, so
 * the two variants can never collide.
 */
enum class DslTarget {
    CUDA,   ///< CUDA codegen target.
    Vulkan, ///< Vulkan/SPIR-V codegen target.
};

/**
 * @brief The baked target flag defines for @p t.
 *
 * Always both symbols, exactly one of them 1, so `#elif` chains and
 * unknown-symbol-is-false resolution behave.
 * @param[in] t [DslTarget] Target backend.
 * @return [std::map<std::string, std::string>] PHOENIX_TARGET_CUDA and PHOENIX_TARGET_VULKAN mapped to "1" or "0".
 */
inline std::map<std::string, std::string> targetFlagDefines( DslTarget t ) {
    return { { "PHOENIX_TARGET_CUDA", t == DslTarget::CUDA ? "1" : "0" },
             { "PHOENIX_TARGET_VULKAN", t == DslTarget::Vulkan ? "1" : "0" } };
}

/**
 * @brief One movement of an envelope term over time.
 */
struct EnvMoveSpec {
    int kind = 0;                 ///< 0 none, 1 linear, 2 orbit, 3 oscillate, 4 rotate, 5 custom.
    double p1 = 0, p2 = 0, p3 = 0, p4 = 0; ///< kind-dependent parameters.
    std::vector<double> points; ///< Custom move: flat `t,x,y` triples (piecewise-linear). Empty otherwise.
};

/**
 * @brief One temporal component folded into a term of an inline operator chain.
 * @note Mirrors `Envelope::temporalComponentValue`; constant components are dropped and
 * file-loaded ones cannot be expressed.
 */
struct EnvTemporalSpec {
    int kind = 4;                         ///< resolved kind: 1 iexp, 2 cos, 4 gauss (the `Envelope::Temporal` bit).
    double t0 = 0, sigma = 1, freq = 0;   ///< Centre time, width and frequency (the power for gauss).
};

/**
 * @brief One spatial envelope term (mirrors the host `Envelope` term).
 */
struct EnvTermSpec {
    double amp = 0, width_x = 0, width_y = 0, x = 0, y = 0, exponent = 1, k0_x = 0, k0_y = 0; ///< Amplitude, widths along x and y, centre x and y, shape exponent and carrier wavevector components.
    int m = 0;                                  ///< topological charge.
    bool ring = false, normalize = false, outer_exponent = false, local = false; ///< Ring profile, area normalisation, exponent applied outside the exponential, and normalised [-1, 1] coordinates instead of physical ones.
    int  shape = 0;                             ///< 0 gauss, 1 sech, 2 lorentz, 3 disk, 4 parabola, 5 sinc, 6 exp, 7 lattice, 8 cross.
    int behavior = 1;                           ///< `Envelope::Behavior` bitmask: Add=1, Multiply=2, Replace=4, Adaptive=8, Complex=16, Subtract=32, Divide=64, Max=128, Min=256, Average=512, Conjugate=1024, Real=2048, Imag=4096.
    EnvMoveSpec move;                           ///< movement over time.
    std::vector<EnvTemporalSpec> temporals;     ///< Temporal factors multiplied into the term before its modifiers; only filled for a temporal operator chain, empty otherwise.
};

/**
 * @brief One spatial buffer (layer): its terms are summed per `calculate`.
 */
struct EnvLayerSpec {
    std::vector<EnvTermSpec> terms; ///< Terms combined per their behaviour masks.
    bool inline_layer = false; ///< True when this layer is computed inside the kernel, false when it is read from the (cached) matrix. A slot may mix both (per-layer hybrid): static layers are read, moving layers are computed inline.
};

/**
 * @brief One envelope slot emitted inline or as a fill kernel.
 *
 * The DSL function `phx_env_<slot>(idx, ox, oy, t)` is generated once from this
 * spec and used by both the device fill kernel and the physics-body inline
 * rewrite, so the cached matrix and the inlined computation cannot disagree.
 */
struct EnvSlotSpec {
    std::string slot;             ///< matrix name == kernel binding name.
    bool complex_family = true;   ///< target matrix element family.
    VectorType elem = VectorType::Complex64; ///< resolved device element type.
    std::vector<EnvLayerSpec> layers; ///< one entry per buffer/group.
};

/**
 * @brief Grid geometry the generated envelope function decodes into.
 * @note On a refinement level (`level > 0`) the extents, spacings and `N_c`, `N_r` are those of the base grid and only
 * `halo`, `row_offset` and `stage_stride` describe the level's atlas. The helper then reads the global cell of every
 * atlas cell from the `phx_env_cells` binding (global column and row, interleaved, indexed like one stage of the atlas;
 * `-1` marks an unused cell, which evaluates to zero) and places the cell centre at the fractional base node index
 * `(g + 1/2) / 2^level - 1/2`.
 */
struct EnvGeometry {
    double L_x = 0, L_y = 0, dx = 0, dy = 0; ///< Physical grid extents and cell spacings along x and y.
    int N_c = 0, N_r = 0;                  ///< FULL grid.
    int halo = 0, row_offset = 1, stage_stride = 1; ///< Halo width, padded row width and padded matrix stage size used to decode a linear index.
    int level = 0;                         ///< Refinement level of the kernel; 0 decodes the linear index into base node coordinates.
    bool periodic_x = false, periodic_y = false; ///< Periodic base-grid axes; a level-0 index beyond the grid on such an axis (halo cell of a tile or stage) evaluates at the wrapped node, like the periodic image the cached matrix holds.
};

/**
 * @brief Emit configuration.
 */
struct EmitConfig {
    std::string kernel_name;   ///< entry-point name.
    PrecisionCeiling ceiling = PrecisionCeiling::FP64; ///< run's precision ceiling.
    GridGeometry geometry;     ///< baked subgrid geometry.
    std::map<std::string, std::string> bake_set;   ///< scalar name -> literal text
    std::map<std::string, std::string> flag_defines; ///< Codegen feature-flag defines: name -> "0"/"1" text. Emitted as `#define <name> <value>` ahead of the body, which selects variants with `#if <name>`. This turns the runtime feature dispatch into baked booleans.
    std::map<std::string, std::string> type_aliases; ///< Metadata type aliases: alias token (written `$NAME` in a declaration's type position) -> the type-list text it stands for, e.g. `{"$T", "complex64 | complex32"}`. Substituted before any validation, so one .dsl file can serve a complex and a real instantiation of the same body. An alias used but not supplied here is a parse error; aliases do not affect kernel identity, which hashes the emitted source.
    int block_size = 256;      ///< threads per block.
    SkeletonKind kind = SkeletonKind::Subgrid; ///< addressing prologue shape
    int fused_tile_c = 0;      ///< Fused-RK tile geometry; only read when `kind == SkeletonKind::Fused`. Emitted as `PHOENIX_FUSED_*` defines so the body and the host launch shape agree.
    int fused_tile_r = 0;      ///< interior tile height (cells per block)
    int fused_blocks_c = 0;    ///< tiles along the width
    int fused_blocks_r = 0;    ///< tiles along the height
    int fused_stages = 0;      ///< number of RK stages executed
    int elements_per_thread = 1; ///< Elements each thread processes; 1 is the classic one-element shape. Above 1 selects the vectorized prologue, where the BODY runs its own loop over `phx_t = phx_tidx * ept + e` and maps each flat index to `i`, so the body must not assume the skeleton declares `i`. Only the summation emitter opts in (see kSummationElementsPerThread).
    DslTarget target = DslTarget::CUDA; ///< Which backend this emission is for; baked as the PHOENIX_TARGET_* defines. Defaults to CUDA.

    std::vector<EnvSlotSpec> env_slots; ///< Envelope slots to compute on the device: inline or fill kernel. Empty leaves the emitted source byte-identical to the cached path. When non-empty, `emitKernel` injects a `phx_env_<slot>` helper per slot and rewrites the body's `slot[...]` reads to calls into it; `env_geometry` must be set alongside.
    EnvGeometry env_geometry; ///< geometry for the generated envelope helpers.
    std::string env_prelude; ///< Extra file-scope Slang emitted after the baked defines: the generated envelope helpers. Filled by emitKernel(); an explicit value is preserved.
    bool stage_time = false; ///< The body evaluates one Runge-Kutta stage at abscissa `w`: emitKernel() rewrites every read of the time scalar `t` (including the injected envelope calls) to `(t + w * dt)`, so the uploaded step-start time becomes the stage time. Only applied when the source declares `t`; `dt` is declared when missing, and `w` too except in the fused skeleton, which declares `w` per stage itself.
};

/**
 * @brief A declared name and its resolved type/binding.
 */
struct Binding {
    std::string name;                 ///< declared name.
    std::vector<VectorType> declared; ///< as written
    VectorType selected = VectorType::Float32; ///< resolved type.
    bool is_matrix = false;           ///< binds a device buffer.
    bool is_pointer_array = false;    ///< matrix binds the T** pointer array
    bool is_shared = false;           ///< -- Shared -- groupshared storage
    int shared_extent = 0;            ///< shared only: element count (0 = PHOENIX_BLOCK_SIZE)
    bool readwrite = false;           ///< matrix emitted as RWStructuredBuffer
    int index = -1;                   ///< arguments vector index (-1 when baked/matrix)
    bool used = true; ///< Whether the body references this binding under the baked flags. False when the baked feature flags compiled this binding's only uses out of the body, such as a *_minus matrix outside twin mode. The binding is still declared and still bound — the kernel signature does not change — so only the resolved body can tell. Consumers reasoning about what the kernel touches (the benchmark traffic model) must skip these; defaults to true so anything not analysed is counted rather than silently dropped.
    std::string baked_value;          ///< non-empty when baked (literal text, already cast)
};

/**
 * @brief One ordered kernel parameter.
 */
struct ParamSpec {
    std::string name;       ///< kernel parameter name
    std::string slang_type; ///< full Slang type ("StructuredBuffer<complex<float>>", "Arguments")
    bool is_arguments = false; ///< the per-kernel Arguments struct.
    bool is_pointer = false;   ///< raw pointer param (Ptr<Ptr<T>>, 8-byte arg)
    bool readwrite = false;    ///< bound as a read-write buffer.
};

/**
 * @brief A fully emitted kernel: source plus the records consumers introspect.
 */
struct DslKernel {
    std::string entry_name;              ///< entry-point name.
    std::string source;                  ///< full emitted Slang source (pre-compile)
    std::vector<ParamSpec> params;       ///< ordered kernel params (matrices + Arguments struct)
    std::vector<VectorType> used_vectors;///< Arguments struct members, canonical order
    std::vector<Binding> bindings;       ///< every declared name with its resolution
    std::map<std::string, std::string> defines; ///< emitted #defines (geometry + baked scalars)
    PrecisionCeiling precision = PrecisionCeiling::FP64; ///< ceiling this kernel was emitted under
};

}
