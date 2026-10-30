#pragma once

/**
 * @file kernel_format.hpp
 * @brief The PHOENIX DSL kernel source format — data model only.
 *
 * The format is the contract between the hand-written parser (source/dsl/) and
 * the JIT compile pipeline.
 *
 * A DSL kernel source is a small metadata block followed by a verbatim Slang
 * body (the parser does NOT interpret math):
 *
 * @code
 *   # PHOENIX DSL kernel — scalar GPE RHS
 *   -- Input --
 *   in_wf : complex64 | complex32 & matrix   // matrix buffer, prefer fp64 accept fp32
 *   g_c : float64 | float32                  // scalar param -> arguments vector
 *   gamma_c : float32
 *   -- Output --
 *   out_wf : complex64 | complex32 & matrix
 *   -- Kernel --
 *   <verbatim Slang body>
 * @endcode
 *
 * Semantics:
 *  - Datatype catalog: int32, int64, float16, float32, float64, complex32,
 *    complex64. `& matrix` binds a logical name to a device buffer (any catalog
 *    type); a bare name binds to a scalar parameter stored in the per-kernel
 *    `Arguments` struct: name -> `arguments.<type>[index]`.
 *  - Precision ranges: `T1 | T2 | ...` lists the accepted types highest-first.
 *    The emitter picks the highest declared type the run's precision ceiling
 *    permits; if even the lowest declared type exceeds the ceiling the kernel
 *    is refused (a variable is never demoted below what its declaration
 *    allows). Declarations must be family-homogeneous (all real / all complex /
 *    all int).
 *  - Type aliases: a declaration's whole type position may instead be an alias
 *    token `$NAME`, resolved from `EmitConfig::type_aliases` before any
 *    validation. This is how one .dsl file serves both a complex and a real
 *    instantiation of an identical body (the halo transfer/sync family, the
 *    extrema block reduction); the alias only ever stands for a type list, so
 *    every rule above applies unchanged to the resolved list.
 *  - Baking: baked scalars are substituted as `#define name T(lit)` with the
 *    concrete-type cast; geometry (N_c/N_r/halo/ch/row_offset) is always baked
 *    via PHOENIX_GEOM_* defines. Unbaked scalars become `arguments.<type>[index]`
 *    vector loads.
 *  - The body is injected verbatim after the skeleton's addressing prologue and
 *    may reference the reserved names `i` (padded-subgrid index) and
 *    `row_stride` / `stage_stride` (padded width / padded area). `arguments` is
 *    reserved.
 *
 * Reserved identifiers in the body: `i`, `row_stride`, `stage_stride`,
 * `arguments`, `tid`.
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

/**
 * @brief Canonical member order of the per-kernel Arguments struct: only the vectors a
 * kernel actually uses are emitted, in this fixed order so output is
 * deterministic.
 */
inline constexpr VectorType kCanonicalVectorOrder[] = {
    VectorType::Int32, VectorType::Int64, VectorType::Float16,
    VectorType::Float32, VectorType::Float64,
    VectorType::Complex32, VectorType::Complex64,
};
/** @brief Number of entries in kCanonicalVectorOrder. */
inline constexpr std::size_t kVectorTypeCount = 7;

/**
 * @brief Metadata spelling of a catalog type ("int32", "complex64", ...).
 *
 * Header-only inline so the always-built main binary (DeviceArguments buffer
 * names) shares the catalog without depending on the DSL library.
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
 */
std::string slangElementType( VectorType t );

/**
 * @brief Arguments struct member name for @p t (the catalog spelling).
 *
 * Body access is `arguments.<member>[i]`.
 */
inline const char* vectorMemberName( VectorType t ) {
    return vectorTypeName( t ); // members are named after the catalog type
}

/**
 * @brief Parse a metadata type token ("float64", "complex32") into a VectorType.
 * @param s    the token to parse.
 * @param out  receives the parsed type on success.
 * @return true when @p s names a catalog type.
 */
bool vectorTypeFromString( const std::string& s, VectorType& out );

/**
 * @brief Element size in bytes of a catalog value.
 *
 * Header-only inline constexpr so the always-built main binary
 * (DeviceArguments) can use it even when the DSL library itself is not compiled
 * in.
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
 * @brief Precision rank within a family.
 *
 * Int32<Int64, Float16<Float32<Float64, Complex32<Complex64. Used by the
 * "highest allowed <= ceiling" rule.
 */
int vectorRank( VectorType t );

/** @brief Whether @p a and @p b belong to the same type family. */
bool sameFamily( VectorType a, VectorType b );

/**
 * @brief Runtime precision ceiling for the DSL paths.
 */
enum class PrecisionCeiling {
    FP16, ///< half-precision ceiling.
    FP32, ///< single-precision ceiling.
    FP64, ///< double-precision ceiling.
};

/** @brief Name of a precision ceiling ("fp16" / "fp32" / "fp64"). */
const char* precisionCeilingName( PrecisionCeiling c );

// Parsed metadata model

/** @brief A parsed scalar declaration (`name : type | type ...`). */
struct DeclaredScalar {
    std::string name;              ///< declared name.
    std::vector<VectorType> types; ///< declared list, highest first
};

/** @brief A parsed matrix declaration (`name : type | ... & matrix`). */
struct DeclaredMatrix {
    std::string name;              ///< declared name.
    std::vector<VectorType> types; ///< declared list, highest first
    bool pointer_array = false;    ///< `& matrix*`: binds the device array of
                                   ///< per-subgrid base pointers (T**) instead of
                                   ///< one subgrid's data (halo kernels)
};

/**
 * @brief A `-- Shared --` declaration: a per-block `groupshared` array.
 *
 * Slang only allows `groupshared` at file scope, so the skeleton emits it ahead
 * of the entry, sized by `extent` (0 = the baked PHOENIX_BLOCK_SIZE define). No
 * launch argument, no scalar buffer — purely compile-time storage for block
 * reductions and the fused-RK per-stage tiles.
 */
struct DeclaredShared {
    std::string name;              ///< declared name.
    std::vector<VectorType> types; ///< declared list, highest first
    /**
     * @brief Element count of the `groupshared` array; 0 = PHOENIX_BLOCK_SIZE.
     *
     * The fused-RK emitter requests explicit large tiles (tile area), which
     * cannot be expressed through the block-size define.
     */
    int extent = 0;                ///< declared element count (0 = PHOENIX_BLOCK_SIZE)
};

/** @brief The parsed metadata model: declarations plus the verbatim body. */
struct DslSource {
    std::vector<DeclaredScalar> scalars; ///< parsed scalar declarations.
    std::vector<DeclaredMatrix> inputs;  ///< parsed input matrix declarations.
    std::vector<DeclaredMatrix> outputs; ///< parsed output matrix declarations.
    std::vector<DeclaredShared> shared;  ///< parsed -- Shared -- declarations.
    std::string body;                    ///< verbatim Slang body.

    /** @brief Whether nothing at all was declared. */
    bool empty() const {
        return scalars.empty() && inputs.empty() && outputs.empty() && shared.empty() && body.empty();
    }
};

// Emit configuration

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
    // Cross-subgrid geometry (halo scatter/gather/sync kernels):
    int subgrid_N_c = 0;       ///< one subgrid's interior width
    int subgrid_N_r = 0;       ///< one subgrid's interior height
    int subgrids_columns = 0;  ///< subgrids along the width
    int subgrids_rows = 0;     ///< subgrids along the height
    /**
     * @brief The MATRIX's halo ring (the launch-domain `halo` stays 0 for
     * full-grid/whole-grid kernels, so the subgrid halo needs its own baked
     * define).
     */
    int subgrid_halo = 0;
};

/**
 * @brief Skeleton addressing prologue shapes.
 *
 * Both expose `i` (padded-subgrid index), `row_stride` and `stage_stride`;
 * Linear additionally exposes `local_tid` / `group_id` (thread-within-block /
 * block index) for block reductions. For full-grid and whole-grid kernels the
 * geometry is {count, 1, 0, 0, count}, which makes the Subgrid prologue
 * degenerate to `i = tid` over `count`.
 *
 * Fused is a tiled prologue of its own: a block covers a tile of the subgrid
 * interior plus a halo, the body sees the tile's global padded index through
 * `i` and the tile-local index through `phx_li`, and the per-stage state tiles
 * live in `-- Shared --` storage sized by `DeclaredShared::extent`.
 */
enum class SkeletonKind {
    Subgrid, ///< subgrid+halo addressing prologue.
    Linear,  ///< flat linear addressing prologue (exposes local_tid / group_id).
    Fused,   ///< tiled fused-RK prologue (multi-tile blocks + groupshared tiles).
};

/**
 * @brief Codegen target: which backend the emitted source is compiled for.
 *
 * Baked as `#define PHOENIX_TARGET_CUDA 0|1` / `PHOENIX_TARGET_VULKAN 0|1` so a
 * DSL body can carry backend-specialized sections:
 *
 * @code
 *   #if PHOENIX_TARGET_CUDA
 *       <CUDA-flavoured Slang>
 *   #elif PHOENIX_TARGET_VULKAN
 *       <Vulkan-flavoured Slang>
 *   #else
 *       <portable fallback>
 *   #endif
 * @endcode
 *
 * The same source still goes through one slangc invocation per target (`-target
 * cuda` vs `-target spirv`); the target defines just steer the preprocessor. The
 * target is part of the emitted-source hash and the disk-cache tag, so the two
 * variants can never collide.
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
 */
inline std::map<std::string, std::string> targetFlagDefines( DslTarget t ) {
    return { { "PHOENIX_TARGET_CUDA", t == DslTarget::CUDA ? "1" : "0" },
             { "PHOENIX_TARGET_VULKAN", t == DslTarget::Vulkan ? "1" : "0" } };
}

/** @brief One movement of an envelope term over time. */
struct EnvMoveSpec {
    int kind = 0;                 ///< 0 none, 1 linear, 2 orbit, 3 oscillate, 4 rotate, 5 custom.
    double p1 = 0, p2 = 0, p3 = 0, p4 = 0; ///< kind-dependent parameters.
    /** Custom move: flat `t,x,y` triples (piecewise-linear). Empty otherwise. */
    std::vector<double> points;
};

/** @brief One spatial envelope term (mirrors the host `Envelope` term). */
struct EnvTermSpec {
    double amp = 0, width_x = 0, width_y = 0, x = 0, y = 0, exponent = 1, k0_x = 0, k0_y = 0;
    int m = 0;                                  ///< topological charge.
    bool ring = false, normalize = false, outer_exponent = false, local = false;
    int  shape = 0;                             ///< 0 gauss, 1 sech, 2 lorentz, 3 disk, 4 parabola, 5 sinc, 6 exp, 7 lattice, 8 cross.
    int behavior = 1;                           ///< bitmask: Add=1,Multiply=2,Replace=4,Adaptive=8,Complex=16.
    EnvMoveSpec move;                           ///< movement over time.
};

/** @brief One spatial buffer (layer): its terms are summed per `calculate`. */
struct EnvLayerSpec {
    std::vector<EnvTermSpec> terms;
    /**
     * @brief True when this layer is computed inside the kernel, false when it
     * is read from the (cached) matrix. A slot may mix both (per-layer hybrid):
     * static layers are read, moving layers are computed inline.
     */
    bool inline_layer = false;
};

/**
 * @brief One envelope slot emitted inline / as a fill kernel.
 *
 * The DSL function `phx_env_<slot>(idx, ox, oy, t)` is generated ONCE from this
 * spec and used by BOTH the device fill kernel (which materializes the whole
 * cached matrix) and the physics-body inline rewrite. Single source of truth.
 */
struct EnvSlotSpec {
    std::string slot;             ///< matrix name == kernel binding name.
    bool complex_family = true;   ///< target matrix element family.
    VectorType elem = VectorType::Complex64; ///< resolved device element type.
    std::vector<EnvLayerSpec> layers; ///< one entry per buffer/group.
};

/** @brief Grid geometry the generated envelope function decodes into. */
struct EnvGeometry {
    double L_x = 0, L_y = 0, dx = 0, dy = 0;
    int N_c = 0, N_r = 0;                  ///< FULL grid.
    int halo = 0, row_offset = 1, stage_stride = 1;
};

/** @brief Emit configuration. */
struct EmitConfig {
    std::string kernel_name;   ///< entry-point name.
    PrecisionCeiling ceiling = PrecisionCeiling::FP64; ///< run's precision ceiling.
    GridGeometry geometry;     ///< baked subgrid geometry.
    std::map<std::string, std::string> bake_set;   ///< scalar name -> literal text
    /**
     * @brief Codegen feature-flag defines: name -> "0"/"1" text.
     *
     * Emitted as `#define <name> <value>` ahead of the body. The body selects
     * variants with `#if <name>` (the parser does not interpret the body, so the
     * preprocessor directives pass through verbatim). This turns the runtime
     * feature dispatch into baked booleans.
     */
    std::map<std::string, std::string> flag_defines; ///< name -> text (baked boolean)
    /** Metadata type aliases: alias token (written `$NAME` in a declaration's
     *  type position) -> the type-list text it stands for, e.g.
     *  `{"$T", "complex64 | complex32"}`. The parser substitutes the whole
     *  type-list text before any validation, so one .dsl file can serve both a
     *  complex and a real instantiation of the same body while every existing
     *  rule (family homogeneity, highest-first ordering, ceiling resolution)
     *  still runs on the resolved list. An alias used but not supplied here is
     *  a parse error. Aliases do not affect kernel identity by themselves: the
     *  identity hashes the EMITTED source, which carries the resolved Slang
     *  types. */
    std::map<std::string, std::string> type_aliases; ///< "$T" -> "complex64 | complex32"
    int block_size = 256;      ///< threads per block.
    SkeletonKind kind = SkeletonKind::Subgrid; ///< addressing prologue shape
    /**
     * @brief Fused-RK tile geometry (only read when `kind == SkeletonKind::Fused`).
     *
     * The fused prologue computes the block's tile origin from the block index
     * and the interior tile size; the emitted `PHOENIX_FUSED_*` defines carry
     * these so the body and the host launch shape agree. `stages` is the number
     * of RK stages the kernel executes (for the body's stage-count-dependent
     * generated code, if any).
     */
    int fused_tile_c = 0;      ///< interior tile width (cells per block)
    int fused_tile_r = 0;      ///< interior tile height (cells per block)
    int fused_blocks_c = 0;    ///< tiles along the width
    int fused_blocks_r = 0;    ///< tiles along the height
    int fused_stages = 0;      ///< number of RK stages executed
    /** Elements each thread processes (1 = one element per thread, the classic
     *  shape). >1 selects the vectorized prologue: the kernel is launched over
     *  ceil(domain/ept) threads and the BODY is responsible for its own loop over
     *  `phx_t = phx_tidx * ept + e`, mapping each flat domain index to `i`. Only
     *  the summation emitter opts in (see kSummationElementsPerThread); the
     *  body must therefore not assume the skeleton declares `i`. */
    int elements_per_thread = 1;
    /** Which backend this emission is for; baked as the PHOENIX_TARGET_* defines
     *  so the body can select a backend-specialized section. Defaults to CUDA so
     *  existing call sites keep their emitted source semantics. */
    DslTarget target = DslTarget::CUDA;

    /**
     * @brief Envelope slots to compute on the device (inline / fill kernel).
     *
     * Empty (the default) leaves the emitted source byte-identical to the
     * cached path. When non-empty, `emitKernel` injects a generated
     * `phx_env_<slot>` helper per slot and rewrites the body's `slot[...]`
     * reads to calls into it. `env_geometry` must be set alongside.
     */
    std::vector<EnvSlotSpec> env_slots;
    EnvGeometry env_geometry; ///< geometry for the generated envelope helpers.
    /**
     * @brief Extra file-scope Slang emitted after the baked defines (the
     * generated envelope helpers). Filled by emitKernel(); an explicit value is
     * preserved.
     */
    std::string env_prelude;
};

// Result model (what the JIT pipeline and DeviceArguments consume)

/** @brief A declared name and its resolved type/binding. */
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
    /**
     * @brief Whether the body actually references this binding under the baked flags.
     *
     * False when the baked feature flags compiled this binding's only uses out of
     * the body (a *_minus matrix outside twin mode, say). Such a binding is still
     * DECLARED and still BOUND -- the kernel signature does not change -- so it
     * can only be recognised by looking at the body with the flags resolved.
     * Consumers that reason about what the kernel actually touches (the benchmark
     * traffic model) must skip these; defaults to true so anything not analysed
     * is counted rather than silently dropped.
     */
    bool used = true;
    std::string baked_value;          ///< non-empty when baked (literal text, already cast)
};

/** @brief One ordered kernel parameter. */
struct ParamSpec {
    std::string name;       ///< kernel parameter name
    std::string slang_type; ///< full Slang type ("StructuredBuffer<complex<float>>", "Arguments")
    bool is_arguments = false; ///< the per-kernel Arguments struct.
    bool is_pointer = false;   ///< raw pointer param (Ptr<Ptr<T>>, 8-byte arg)
    bool readwrite = false;    ///< bound as a read-write buffer.
};

/** @brief A fully emitted kernel: source plus the records consumers introspect. */
struct DslKernel {
    std::string entry_name;              ///< entry-point name.
    std::string source;                  ///< full emitted Slang source (pre-compile)
    std::vector<ParamSpec> params;       ///< ordered kernel params (matrices + Arguments struct)
    std::vector<VectorType> used_vectors;///< Arguments struct members, canonical order
    std::vector<Binding> bindings;       ///< every declared name with its resolution
    std::map<std::string, std::string> defines; ///< emitted #defines (geometry + baked scalars)
    PrecisionCeiling precision = PrecisionCeiling::FP64; ///< ceiling this kernel was emitted under
};

} // namespace PHOENIX::DSL
