#include "dsl/skeleton.hpp"

#include <stdexcept>

#include "prelude_gen.hpp"

namespace PHOENIX::DSL {

namespace {

std::string bufferParam( const Binding& m ) {
    return std::string( m.readwrite ? "RWStructuredBuffer<" : "StructuredBuffer<" )
           + slangElementType( m.selected ) + "> " + m.name;
}

std::string bufferParamSlangType( const Binding& m ) {
    return std::string( m.readwrite ? "RWStructuredBuffer<" : "StructuredBuffer<" )
           + slangElementType( m.selected ) + ">";
}

// Pointer-array matrix (`& matrix*`): the per-subgrid pointer array as a Slang
// pointer-to-pointer (emits `T**` on the CUDA target). Always readwrite — the
// halo kernels write through it.
std::string pointerArrayParam( const Binding& m ) {
    return std::string( "Ptr<Ptr<" ) + slangElementType( m.selected ) + ">> " + m.name;
}

std::string pointerArraySlangType( const Binding& m ) {
    return std::string( "Ptr<Ptr<" ) + slangElementType( m.selected ) + ">>";
}

// The fixed addressing prologue shared by every CUDA kernel. Geometry comes
// from the baked PHOENIX_GEOM_* defines; `i`, `row_stride` and `stage_stride`
// are the body-visible names. With geometry {count, 1, 0, 0, count} it
// degenerates to `i = tid` over `count` (full-grid / whole-grid kernels).
const char* kCudaPrologue = R"SLANG(
    const int phx_N_c = PHOENIX_GEOM_N_C;
    const int phx_N_r = PHOENIX_GEOM_N_R;
    const int phx_halo = PHOENIX_GEOM_HALO;
    const int phx_ch = PHOENIX_GEOM_CH;
    const int phx_row_offset = PHOENIX_GEOM_ROW_OFFSET;

    const int phx_tidx = int(tid.x);
    const int phx_domain = (phx_N_c + 2 * phx_ch) * (phx_N_r + 2 * phx_ch);
    if (phx_tidx >= phx_domain) return;
    const int phx_r = phx_tidx / (phx_N_c + 2 * phx_ch);
    const int phx_c = phx_tidx % (phx_N_c + 2 * phx_ch);
    const int i = phx_row_offset * (phx_r + phx_halo - phx_ch) + (phx_halo - phx_ch) + phx_c;
    const int row_stride = phx_row_offset;
    const int stage_stride = phx_row_offset * (phx_N_r + 2 * phx_halo);
)SLANG";

// Linear prologue: the Subgrid prologue plus the block-reduction thread ids.
// `local_tid` / `group_id` map tid onto the baked block size. Unlike the other
// prologues it does NOT early-return out-of-range threads: a block reduction
// must have every thread of a partially-filled block reach the barriers, so the
// BODY guards its loads with `i < phx_domain` (and contributes the reduction's
// identity) — otherwise the trailing shared-memory slots stay uninitialized.
const char* kLinearPrologue = R"SLANG(
    const int phx_N_c = PHOENIX_GEOM_N_C;
    const int phx_N_r = PHOENIX_GEOM_N_R;
    const int phx_halo = PHOENIX_GEOM_HALO;
    const int phx_ch = PHOENIX_GEOM_CH;
    const int phx_row_offset = PHOENIX_GEOM_ROW_OFFSET;

    const int phx_tidx = int(tid.x);
    const int phx_domain = (phx_N_c + 2 * phx_ch) * (phx_N_r + 2 * phx_ch);
    const int phx_r = phx_tidx / (phx_N_c + 2 * phx_ch);
    const int phx_c = phx_tidx % (phx_N_c + 2 * phx_ch);
    const int i = phx_row_offset * (phx_r + phx_halo - phx_ch) + (phx_halo - phx_ch) + phx_c;
    const int row_stride = phx_row_offset;
    const int stage_stride = phx_row_offset * (phx_N_r + 2 * phx_halo);
    const int local_tid = phx_tidx % PHOENIX_BLOCK_SIZE;
    const int group_id = phx_tidx / PHOENIX_BLOCK_SIZE;
)SLANG";

// Vectorized prologue (EmitConfig::elements_per_thread > 1): the launch covers
// ceil(domain/ept) threads and the BODY loops over its own elements. It exposes
// the flat thread index `phx_tidx`, the flat domain size `phx_domain` and the
// two strides; it deliberately does NOT declare `i`, because each element has
// its own. Only the summation emitter opts in today.
const char* kVectorPrologue = R"SLANG(
    const int phx_N_c = PHOENIX_GEOM_N_C;
    const int phx_N_r = PHOENIX_GEOM_N_R;
    const int phx_halo = PHOENIX_GEOM_HALO;
    const int phx_ch = PHOENIX_GEOM_CH;
    const int phx_row_offset = PHOENIX_GEOM_ROW_OFFSET;

    const int phx_tidx = int(tid.x);
    const int phx_domain = (phx_N_c + 2 * phx_ch) * (phx_N_r + 2 * phx_ch);
    const int row_stride = phx_row_offset;
    const int stage_stride = phx_row_offset * (phx_N_r + 2 * phx_halo);
)SLANG";

// Fused prologue (SkeletonKind::Fused): a block covers one tile of the subgrid
// interior plus the fused halo. Unlike the other prologues it does NOT declare
// `i` or early-return: the generated body loops over the tile's cells, deriving
// both the tile-local index `phx_li` and the global padded index `i` per cell
// (the aux envelope matrices are indexed by the GLOBAL index, the groupshared
// state tiles by `phx_li`). `row_stride` / `stage_stride` keep the GLOBAL values
// the aux matrices were laid out with.
const char* kFusedPrologue = R"SLANG(
    const int phx_row = PHOENIX_GEOM_ROW_OFFSET;
    const int phx_P_r = PHOENIX_GEOM_N_R + 2 * PHOENIX_GEOM_HALO;
    const int phx_P_c = PHOENIX_GEOM_N_C + 2 * PHOENIX_GEOM_HALO;
    const int phx_TW = PHOENIX_FUSED_TW;
    const int phx_TH = PHOENIX_FUSED_TH;
    const int phx_elems = phx_TW * phx_TH;

    const int phx_tid = int(tid.x) % PHOENIX_BLOCK_SIZE;
    const int phx_block = int(tid.x) / PHOENIX_BLOCK_SIZE;
    const int phx_bx = phx_block % PHOENIX_FUSED_BC;
    const int phx_by = phx_block / PHOENIX_FUSED_BC;
    const int phx_r0 = phx_by * PHOENIX_FUSED_TILE_R;
    const int phx_c0 = phx_bx * PHOENIX_FUSED_TILE_C;

    const int row_stride = phx_row;
    const int stage_stride = phx_row * phx_P_r;
)SLANG";

const char* prologueFor( SkeletonKind kind, int elements_per_thread ) {
    if ( kind == SkeletonKind::Fused ) return kFusedPrologue;
    if ( kind == SkeletonKind::Linear ) return kLinearPrologue;
    return elements_per_thread > 1 ? kVectorPrologue : kCudaPrologue;
}

} // namespace

SkeletonOutput emitSkeleton( SkeletonBackend backend, const std::string& kernel_name,
                             const ResolvedBindings& bindings, const EmitConfig& cfg,
                             const std::string& body ) {
    if ( backend != SkeletonBackend::CUDA )
        throw std::runtime_error( "emitSkeleton: backend not implemented" );

    SkeletonOutput out;
    std::string& src = out.source;

    src = "// PHOENIX DSL emitted kernel -- ";
    src += kernel_name;
    src += "\n// generated by the PHOENIX DSL parser\n\n";
    // The prelude is baked in (see cmake/dsl.cmake), not #included: prepend it
    // so the emitted source is self-contained and needs no -I search path.
    src += kDslPrelude_complex;
    src += "\n";
    src += kDslPrelude_philox;
    src += "\n";
    src += kDslPrelude_spectral;
    src += "\n";

    // Geometry is always baked.
    out.defines["PHOENIX_GEOM_N_C"] = std::to_string( cfg.geometry.N_c );
    out.defines["PHOENIX_GEOM_N_R"] = std::to_string( cfg.geometry.N_r );
    out.defines["PHOENIX_GEOM_HALO"] = std::to_string( cfg.geometry.halo );
    out.defines["PHOENIX_GEOM_CH"] = std::to_string( cfg.geometry.ch );
    out.defines["PHOENIX_GEOM_ROW_OFFSET"] = std::to_string( cfg.geometry.row_offset );

    // Cross-subgrid geometry: emitted only when present, so existing kernels
    // keep byte-identical emitted source (the parser test pins it). The subgrid
    // halo is emitted even when 0 (the 1x1 / halo-0 fft display matrices) — the
    // halo bodies always reference it.
    if ( cfg.geometry.subgrid_N_c || cfg.geometry.subgrid_N_r ||
         cfg.geometry.subgrids_columns || cfg.geometry.subgrids_rows ||
         cfg.geometry.subgrid_halo ) {
        out.defines["PHOENIX_GEOM_SUBGRID_N_C"] = std::to_string( cfg.geometry.subgrid_N_c );
        out.defines["PHOENIX_GEOM_SUBGRID_N_R"] = std::to_string( cfg.geometry.subgrid_N_r );
        out.defines["PHOENIX_GEOM_SUBGRIDS_COLUMNS"] = std::to_string( cfg.geometry.subgrids_columns );
        out.defines["PHOENIX_GEOM_SUBGRIDS_ROWS"] = std::to_string( cfg.geometry.subgrids_rows );
        out.defines["PHOENIX_GEOM_SUBGRID_HALO"] = std::to_string( cfg.geometry.subgrid_halo );
    }

    // Block size (numthreads); the Linear prologue and the -- Shared -- arrays
    // size off the same baked define so the two always agree.
    out.defines["PHOENIX_BLOCK_SIZE"] = std::to_string( cfg.block_size );

    // Fused tiling geometry: the tile interior, its halo-inclusive extent and the
    // block grid. Only emitted for the fused prologue, so every existing kernel
    // keeps byte-identical source (the parser test pins it).
    if ( cfg.kind == SkeletonKind::Fused ) {
        out.defines["PHOENIX_FUSED_TILE_C"] = std::to_string( cfg.fused_tile_c );
        out.defines["PHOENIX_FUSED_TILE_R"] = std::to_string( cfg.fused_tile_r );
        out.defines["PHOENIX_FUSED_BC"] = std::to_string( cfg.fused_blocks_c );
        out.defines["PHOENIX_FUSED_BR"] = std::to_string( cfg.fused_blocks_r );
        out.defines["PHOENIX_FUSED_TW"] = std::to_string( cfg.fused_tile_c + 2 * cfg.geometry.halo );
        out.defines["PHOENIX_FUSED_TH"] = std::to_string( cfg.fused_tile_r + 2 * cfg.geometry.halo );
        out.defines["PHOENIX_FUSED_STAGES"] = std::to_string( cfg.fused_stages );
    }

    // Elements per thread: only meaningful (and only emitted) when the
    // vectorized prologue is in effect; the body reads it as its loop bound.
    if ( cfg.elements_per_thread > 1 )
        out.defines["PHOENIX_EPT"] = std::to_string( cfg.elements_per_thread );

    // Baked feature-flag booleans: `#define NAME 0|1` consumed by `#if NAME`
    // blocks in the body. Validated like baked scalars so no
    // comment/quote/paren injection reaches the emitted source.
    for ( const auto& [name, value] : cfg.flag_defines ) {
        if ( !isValidBakedLiteral( value ) )
            throw std::runtime_error( "emitSkeleton: invalid flag literal for '" + name + "': " + value );
        out.defines[name] = value;
    }

    // Backend target defines (PHOENIX_TARGET_CUDA / PHOENIX_TARGET_VULKAN,
    // exactly one = 1). Always emitted so a body can carry
    // `#if PHOENIX_TARGET_CUDA ... #elif PHOENIX_TARGET_VULKAN ... #endif`
    // sections and the host-side usage analysis (resolveFlagBlocks) resolves the
    // same branch the compiler will.
    for ( const auto& [name, value] : targetFlagDefines( cfg.target ) )
        out.defines[name] = value;

    for ( const auto& [name, value] : out.defines ) {
        src += "#define ";
        src += name;
        src += ' ';
        src += value;
        src += '\n';
    }

    // Baked scalars: `#define name T(literal)` with the concrete-type cast so
    // the precision choice is explicit and literal suffixes stay unambiguous.
    for ( const Binding& b : bindings.scalars )
        if ( !b.baked_value.empty() ) {
            const std::string def = slangElementType( b.selected ) + "(" + b.baked_value + ")";
            out.defines[b.name] = def;
            src += "#define ";
            src += b.name;
            src += ' ';
            src += def;
            src += '\n';
        }

    // Generated envelope helpers (`EmitConfig::env_prelude`): the single source
    // of truth for the spatial envelope math, shared by the inline physics body
    // and the device fill kernel. Empty on the pure-cached path.
    if ( !cfg.env_prelude.empty() ) {
        src += "\n";
        src += cfg.env_prelude;
    }

    // Per-kernel Arguments struct: only the vectors the kernel references, in
    // canonical order (keeps descriptors/params lean). Omitted entirely when
    // every scalar is baked (nothing reads it).
    if ( !bindings.used_vectors.empty() ) {
        src += "\nstruct Arguments\n{\n";
        for ( VectorType t : bindings.used_vectors ) {
            src += "    StructuredBuffer<";
            src += slangElementType( t );
            src += "> ";
            src += vectorMemberName( t );
            src += ";\n";
        }
        src += "};\n";
    }

    // -- Shared -- storage: Slang only allows `groupshared` at file scope, so
    // it is emitted ahead of the entry, sized by the baked PHOENIX_BLOCK_SIZE.
    // The body refers to the declared name directly.
    for ( const Binding& b : bindings.shared ) {
        src += "\ngroupshared ";
        src += slangElementType( b.selected );
        src += " ";
        src += b.name;
        src += "[";
        // An explicit extent (the fused-RK state/stage tiles) overrides the
        // block-size-sized reduction storage.
        src += b.shared_extent > 0 ? std::to_string( b.shared_extent ) : "PHOENIX_BLOCK_SIZE";
        src += "];\n";
    }

    src += "\n[shader(\"compute\")]\n";
    src += "[numthreads(" + std::to_string( cfg.block_size ) + ", 1, 1)]\n";
    src += "void ";
    src += kernel_name;
    src += "(\n";

    // Ordered params: input matrices (read), then output/inout (readwrite),
    // then the Arguments struct, then the thread-id system value. Pointer-array
    // matrices are raw Ptr<Ptr<T>> params (8-byte pointer argument). The
    // Arguments struct is spelled `uniform` explicitly: Slang implicitly adds
    // the modifier to a non-resource entry-point parameter and warns E38040
    // ("treated as uniform") otherwise. The modifier is already what the
    // compiler applies, so codegen/reflection/ABI are unchanged.
    for ( const Binding& m : bindings.matrices ) {
        ParamSpec p;
        p.name = m.name;
        p.is_arguments = false;
        p.readwrite = m.readwrite;
        if ( m.is_pointer_array ) {
            p.slang_type = pointerArraySlangType( m );
            p.is_pointer = true;
            src += "    ";
            src += pointerArrayParam( m );
        } else {
            p.slang_type = bufferParamSlangType( m );
            src += "    ";
            src += bufferParam( m );
        }
        src += ",\n";
        out.params.push_back( std::move( p ) );
    }
    ParamSpec args;
    args.name = "arguments";
    args.slang_type = "Arguments";
    args.is_arguments = true;
    if ( !bindings.used_vectors.empty() ) {
        out.params.push_back( std::move( args ) );
        src += "    uniform Arguments arguments,\n";
    }
    src += "    uint3 tid : SV_DispatchThreadID)\n{\n";

    src += prologueFor( cfg.kind, cfg.elements_per_thread );
    src += "\n";
    src += body;
    src += "\n}\n";

    return out;
}

} // namespace PHOENIX::DSL
