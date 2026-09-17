#pragma once

// The PHOENIX DSL kernel source format — data model only. The format is the
// contract between the hand-written parser (source/dsl/) and the JIT compile
// pipeline.
//
// A DSL kernel source is a small metadata block followed by a verbatim Slang
// body (the parser does NOT interpret math):
//
//   # PHOENIX DSL kernel — scalar GPE RHS
//   -- Input --
//   in_wf : complex64 | complex32 & matrix   // matrix buffer, prefer fp64 accept fp32
//   g_c : float64 | float32                  // scalar param -> arguments vector
//   gamma_c : float32
//   -- Output --
//   out_wf : complex64 | complex32 & matrix
//   -- Kernel --
//   <verbatim Slang body>
//
// Semantics:
//  - Datatype catalog: int32, int64, float16, float32, float64, complex32,
//    complex64. `& matrix` binds a logical name to a device buffer (any catalog
//    type); a bare name binds to a scalar parameter stored in the per-kernel
//    `Arguments` struct: name -> `arguments.<type>[index]`.
//  - Precision ranges: `T1 | T2 | ...` lists the accepted types highest-first.
//    The emitter picks the highest declared type the run's precision ceiling
//    permits; if even the lowest declared type exceeds the ceiling the kernel
//    is refused (a variable is never demoted below what its declaration
//    allows). Declarations must be family-homogeneous (all real / all complex /
//    all int).
//  - Type aliases: a declaration's whole type position may instead be an alias
//    token `$NAME`, resolved from `EmitConfig::type_aliases` before any
//    validation. This is how one .dsl file serves both a complex and a real
//    instantiation of an identical body (the halo transfer/sync family, the
//    extrema block reduction); the alias only ever stands for a type list, so
//    every rule above applies unchanged to the resolved list.
//  - Baking: baked scalars are substituted as `#define name T(lit)` with the
//    concrete-type cast; geometry (N_c/N_r/halo/ch/row_offset) is always baked
//    via PHOENIX_GEOM_* defines. Unbaked scalars become `arguments.<type>[index]`
//    vector loads.
//  - The body is injected verbatim after the skeleton's addressing prologue and
//    may reference the reserved names `i` (padded-subgrid index) and
//    `row_stride` / `stage_stride` (padded width / padded area). `arguments` is
//    reserved.
//
// Reserved identifiers in the body: `i`, `row_stride`, `stage_stride`,
// `arguments`, `tid`.

#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include <cstddef>

namespace PHOENIX::DSL {

// Datatype catalog

enum class VectorType : std::uint8_t {
    Int32,
    Int64,
    Float16,
    Float32,
    Float64,
    Complex32,
    Complex64,
};

// Canonical member order of the per-kernel Arguments struct: only the vectors a
// kernel actually uses are emitted, in this fixed order so output is
// deterministic.
inline constexpr VectorType kCanonicalVectorOrder[] = {
    VectorType::Int32, VectorType::Int64, VectorType::Float16,
    VectorType::Float32, VectorType::Float64,
    VectorType::Complex32, VectorType::Complex64,
};
inline constexpr std::size_t kVectorTypeCount = 7;

// Metadata spelling ("int32", "complex64", ...). Header-only inline so the
// always-built main binary (DeviceArguments buffer names) shares the catalog
// without depending on the DSL library (PHOENIX_DSL=OFF builds).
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

// Slang element type for a StructuredBuffer of this vector ("int", "half",
// "complex<float>", ...).
std::string slangElementType( VectorType t );

// Arguments struct member name ("float32", ...) -> `arguments.<member>[i]`.
inline const char* vectorMemberName( VectorType t ) {
    return vectorTypeName( t ); // members are named after the catalog type
}

// Parse a metadata type token ("float64", "complex32") into a VectorType.
bool vectorTypeFromString( const std::string& s, VectorType& out );

// Element size in bytes of a VectorType value. Header-only inline constexpr so
// the always-built main binary (DeviceArguments) can use it even when the DSL
// library itself is not compiled in (PHOENIX_DSL=OFF).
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

// Precision rank within a family (Int32<Int64, Float16<Float32<Float64,
// Complex32<Complex64). Used by the "highest allowed <= ceiling" rule.
int vectorRank( VectorType t );

bool sameFamily( VectorType a, VectorType b );

// Runtime precision ceiling (fp32/fp64 runtime-flexible for DSL paths).
enum class PrecisionCeiling { FP16, FP32, FP64 };
const char* precisionCeilingName( PrecisionCeiling c );

// Parsed metadata model

struct DeclaredScalar {
    std::string name;
    std::vector<VectorType> types; // declared list, highest first
};

struct DeclaredMatrix {
    std::string name;
    std::vector<VectorType> types; // declared list, highest first
    bool pointer_array = false;    // `& matrix*`: binds the device array of
                                   // per-subgrid base pointers (T**) instead of
                                   // one subgrid's data (halo kernels)
};

// A `-- Shared --` declaration: a per-block `groupshared` array. Slang only
// allows `groupshared` at file scope, so the skeleton emits it ahead of the
// entry, sized by the baked PHOENIX_BLOCK_SIZE define. No launch argument, no
// scalar buffer — purely compile-time storage for block reductions.
struct DeclaredShared {
    std::string name;
    std::vector<VectorType> types; // declared list, highest first
};

struct DslSource {
    std::vector<DeclaredScalar> scalars;
    std::vector<DeclaredMatrix> inputs;
    std::vector<DeclaredMatrix> outputs;
    std::vector<DeclaredShared> shared;
    std::string body;

    bool empty() const {
        return scalars.empty() && inputs.empty() && outputs.empty() && shared.empty() && body.empty();
    }
};

// Emit configuration

// Subgrid geometry (baked into the skeleton). Values follow the
// solver's KernelParameters naming (solver_initialization.cpp): row_offset =
// N_c + 2*halo, N2_with_halo = row_offset * (N_r + 2*halo).
//
// The `subgrid_*` / `subgrids_*` fields are only set for the cross-subgrid
// halo family and default to 0 (the skeleton omits the corresponding defines
// then, so existing kernels keep byte-identical output).
struct GridGeometry {
    int N_c = 0;
    int N_r = 0;
    int halo = 0;
    int ch = 0; // current halo (0 for the first K stage)
    int row_offset = 0;
    // Cross-subgrid geometry (halo scatter/gather/sync kernels):
    int subgrid_N_c = 0;       // one subgrid's interior width
    int subgrid_N_r = 0;       // one subgrid's interior height
    int subgrids_columns = 0;  // subgrids along the width
    int subgrids_rows = 0;     // subgrids along the height
    int subgrid_halo = 0;      // the MATRIX's halo ring (the launch-domain `halo`
                               // stays 0 for full-grid/whole-grid kernels, so the
                               // subgrid halo needs its own baked define)
};

// Skeleton addressing prologue shapes. Both expose `i` (padded-subgrid index),
// `row_stride` and `stage_stride`; Linear additionally exposes `local_tid` /
// `group_id` (thread-within-block / block index) for block reductions. For
// full-grid and whole-grid kernels the geometry is {count, 1, 0, 0, count},
// which makes the Subgrid prologue degenerate to `i = tid` over `count`.
enum class SkeletonKind { Subgrid, Linear };

// Codegen target: which backend the emitted source is being compiled for. It is
// baked as `#define PHOENIX_TARGET_CUDA 0|1` / `PHOENIX_TARGET_VULKAN 0|1` so a
// DSL body can carry backend-specialized sections:
//
//   -- Kernel --
//   #if PHOENIX_TARGET_CUDA
//       <CUDA-flavoured Slang>
//   #elif PHOENIX_TARGET_VULKAN
//       <Vulkan-flavoured Slang>
//   #else
//       <portable fallback>
//   #endif
//
// The same source still goes through one slangc invocation per target (`-target
// cuda` vs `-target spirv`); the target defines just steer the preprocessor. The
// target is part of the emitted-source hash and the disk-cache tag, so the two
// variants can never collide.
enum class DslTarget { CUDA, Vulkan };

// The baked target flag defines for `t`. Always both symbols, exactly one of
// them 1, so `#elif` chains and unknown-symbol-is-false resolution behave.
inline std::map<std::string, std::string> targetFlagDefines( DslTarget t ) {
    return { { "PHOENIX_TARGET_CUDA", t == DslTarget::CUDA ? "1" : "0" },
             { "PHOENIX_TARGET_VULKAN", t == DslTarget::Vulkan ? "1" : "0" } };
}

struct EmitConfig {
    std::string kernel_name;
    PrecisionCeiling ceiling = PrecisionCeiling::FP64;
    GridGeometry geometry;
    std::map<std::string, std::string> bake_set;   // scalar name -> literal text
    // Codegen feature-flag defines: name -> "0"/"1" text, emitted as
    // `#define <name> <value>` ahead of the body. The body selects variants
    // with `#if <name>` (the parser does not interpret the body, so the
    // preprocessor directives pass through verbatim). This turns the runtime
    // feature dispatch into baked booleans.
    std::map<std::string, std::string> flag_defines; // name -> text (baked boolean)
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
    std::map<std::string, std::string> type_aliases; // "$T" -> "complex64 | complex32"
    int block_size = 256;
    SkeletonKind kind = SkeletonKind::Subgrid; // addressing prologue shape
    /** Elements each thread processes (1 = one element per thread, the classic
     *  shape). >1 selects the vectorized prologue: the kernel is launched over
     *  ceil(domain/ept) threads and the BODY is responsible for its own loop over
     *  `phx_t = phx_tidx * ept + e`, mapping each flat domain index to `i`. Only
     *  the summation emitter opts in today (see kSummationElementsPerThread); the
     *  body must therefore not assume the skeleton declares `i`. */
    int elements_per_thread = 1;
    /** Which backend this emission is for; baked as the PHOENIX_TARGET_* defines
     *  so the body can select a backend-specialized section. Defaults to CUDA so
     *  existing call sites keep their emitted source semantics. */
    DslTarget target = DslTarget::CUDA;
};

// Result model (what the JIT pipeline and DeviceArguments consume)

struct Binding {
    std::string name;
    std::vector<VectorType> declared; // as written
    VectorType selected = VectorType::Float32;
    bool is_matrix = false;
    bool is_pointer_array = false;    // matrix binds the T** pointer array
    bool is_shared = false;           // -- Shared -- groupshared storage
    bool readwrite = false;           // matrix emitted as RWStructuredBuffer
    int index = -1;                   // arguments vector index (-1 when baked/matrix)
    // False when the baked feature flags compiled this binding's only uses out
    // of the body (a *_minus matrix outside twin mode, say). Such a binding is
    // still DECLARED and still BOUND -- the kernel signature does not change --
    // so it can only be recognised by looking at the body with the flags
    // resolved. Consumers that reason about what the kernel actually touches
    // (the benchmark traffic model) must skip these; defaults to true so
    // anything not analysed is counted rather than silently dropped.
    bool used = true;
    std::string baked_value;          // non-empty when baked (literal text, already cast)
};

struct ParamSpec {
    std::string name;       // kernel parameter name
    std::string slang_type; // full Slang type ("StructuredBuffer<complex<float>>", "Arguments")
    bool is_arguments = false;
    bool is_pointer = false; // raw pointer param (Ptr<Ptr<T>>, 8-byte arg)
    bool readwrite = false;
};

struct DslKernel {
    std::string entry_name;
    std::string source;                  // full emitted Slang source (pre-compile)
    std::vector<ParamSpec> params;       // ordered kernel params (matrices + Arguments struct)
    std::vector<VectorType> used_vectors;// Arguments struct members, canonical order
    std::vector<Binding> bindings;       // every declared name with its resolution
    std::map<std::string, std::string> defines; // emitted #defines (geometry + baked scalars)
    PrecisionCeiling precision = PrecisionCeiling::FP64; // ceiling this kernel was emitted under
};

} // namespace PHOENIX::DSL
