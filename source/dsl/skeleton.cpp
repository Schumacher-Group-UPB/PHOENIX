/**
 * @file skeleton.cpp
 * @brief Wraps an emitted body in the prologue, defines, bindings and entry point.
 */

#include "dsl/skeleton.hpp"

#include <stdexcept>

#include "prelude_gen.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief Slang parameter spelling for a structured-buffer matrix binding.
 * @param[in] m [const Binding&] Matrix binding.
 * @return [std::string] `[RW]StructuredBuffer<T> name`.
 */
std::string bufferParam( const Binding& m ) {
    return std::string( m.readwrite ? "RWStructuredBuffer<" : "StructuredBuffer<" )
           + slangElementType( m.selected ) + "> " + m.name;
}

/**
 * @brief Slang type of a structured-buffer matrix binding.
 * @param[in] m [const Binding&] Matrix binding.
 * @return [std::string] `[RW]StructuredBuffer<T>`.
 */
std::string bufferParamSlangType( const Binding& m ) {
    return std::string( m.readwrite ? "RWStructuredBuffer<" : "StructuredBuffer<" )
           + slangElementType( m.selected ) + ">";
}

/**
 * @brief Slang parameter spelling for a per-subgrid pointer array.
 * @param[in] m [const Binding&] Pointer-array binding.
 * @return [std::string] `Ptr<Ptr<T>> name`.
 * @note Always readwrite, because the halo kernels write through it.
 */
std::string pointerArrayParam( const Binding& m ) {
    return std::string( "Ptr<Ptr<" ) + slangElementType( m.selected ) + ">> " + m.name;
}

/**
 * @brief Slang type of a per-subgrid pointer array.
 * @param[in] m [const Binding&] Pointer-array binding.
 * @return [std::string] `Ptr<Ptr<T>>`.
 */
std::string pointerArraySlangType( const Binding& m ) {
    return std::string( "Ptr<Ptr<" ) + slangElementType( m.selected ) + ">>";
}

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
)SLANG"; ///< The addressing prologue for one-element-per-thread kernels. Geometry arrives as baked `PHOENIX_GEOM_*` defines; `i`, `row_stride` and `stage_stride` are the body-visible names. A {count, 1, 0, 0, count} geometry degenerates to `i = tid` over `count`.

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
)SLANG"; ///< The prologue for block-reduction kernels: the subgrid prologue plus thread ids. `local_tid` / `group_id` map the thread id onto the baked block size. Unlike the other prologues this does not early-return out-of-range threads: every thread of a partially-filled block must reach the barriers, so the body guards its loads with `i < phx_domain`; otherwise the trailing shared-memory slots stay uninitialised.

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
)SLANG"; ///< The prologue for multi-element-per-thread kernels. The launch covers `ceil(domain/ept)` threads and the body loops over its own elements, so the prologue exposes the flat index, the flat domain size and the two strides but deliberately does not declare `i`; each element derives its own. Only the summation emitter opts in.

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
)SLANG"; ///< The prologue for fused stencil kernels, where a block covers one tile. The generated body loops over the tile and derives both the tile-local index `phx_li` and the global padded index `i` per cell: the aux envelope matrices are indexed by the global index and the groupshared state tiles by `phx_li`. `row_stride` and `stage_stride` keep the global values the aux matrices were laid out with, and no `i` is declared or thread early-returned here.

const char* const kVulkanMathRemap = R"SLANG(
#define sin phx_sin
#define cos phx_cos
#define tan phx_tan
#define exp phx_exp
#define log phx_log
#define pow phx_pow
#define cosh phx_cosh
#define atan2 phx_atan2
)SLANG"; ///< Routes the elementary functions of every kernel body, envelope function and user expression to the prelude's phx_* overloads on the SPIR-V target, where a double argument to the native GLSL.std.450 instruction is undefined. Float arguments resolve to the native call inside the overload, so fp32 results are unchanged.

/**
 * @brief Selects the prologue for @p kind and @p elements_per_thread.
 * @param[in] kind [SkeletonKind] Addressing prologue shape.
 * @param[in] elements_per_thread [int] Elements per thread; above 1 selects the vectorized prologue for Subgrid kernels.
 * @return [const char*] Prologue text for @p kind.
 */
const char* prologueFor( SkeletonKind kind, int elements_per_thread ) {
    if ( kind == SkeletonKind::Fused ) return kFusedPrologue;
    if ( kind == SkeletonKind::Linear ) return kLinearPrologue;
    return elements_per_thread > 1 ? kVectorPrologue : kCudaPrologue;
}

}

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
    src += kDslPrelude_complex;
    src += "\n";
    src += kDslPrelude_philox;
    src += "\n";
    src += kDslPrelude_spectral;
    src += "\n";
    if ( cfg.target == DslTarget::Vulkan )
        src += kVulkanMathRemap;

    out.defines["PHOENIX_GEOM_N_C"] = std::to_string( cfg.geometry.N_c );
    out.defines["PHOENIX_GEOM_N_R"] = std::to_string( cfg.geometry.N_r );
    out.defines["PHOENIX_GEOM_HALO"] = std::to_string( cfg.geometry.halo );
    out.defines["PHOENIX_GEOM_CH"] = std::to_string( cfg.geometry.ch );
    out.defines["PHOENIX_GEOM_ROW_OFFSET"] = std::to_string( cfg.geometry.row_offset );

    if ( cfg.geometry.subgrid_N_c || cfg.geometry.subgrid_N_r ||
         cfg.geometry.subgrids_columns || cfg.geometry.subgrids_rows ||
         cfg.geometry.subgrid_halo ) {
        out.defines["PHOENIX_GEOM_SUBGRID_N_C"] = std::to_string( cfg.geometry.subgrid_N_c );
        out.defines["PHOENIX_GEOM_SUBGRID_N_R"] = std::to_string( cfg.geometry.subgrid_N_r );
        out.defines["PHOENIX_GEOM_SUBGRIDS_COLUMNS"] = std::to_string( cfg.geometry.subgrids_columns );
        out.defines["PHOENIX_GEOM_SUBGRIDS_ROWS"] = std::to_string( cfg.geometry.subgrids_rows );
        out.defines["PHOENIX_GEOM_SUBGRID_HALO"] = std::to_string( cfg.geometry.subgrid_halo );
    }

    out.defines["PHOENIX_BLOCK_SIZE"] = std::to_string( cfg.block_size );

    if ( cfg.kind == SkeletonKind::Fused ) {
        out.defines["PHOENIX_FUSED_TILE_C"] = std::to_string( cfg.fused_tile_c );
        out.defines["PHOENIX_FUSED_TILE_R"] = std::to_string( cfg.fused_tile_r );
        out.defines["PHOENIX_FUSED_BC"] = std::to_string( cfg.fused_blocks_c );
        out.defines["PHOENIX_FUSED_BR"] = std::to_string( cfg.fused_blocks_r );
        out.defines["PHOENIX_FUSED_TW"] = std::to_string( cfg.fused_tile_c + 2 * cfg.geometry.halo );
        out.defines["PHOENIX_FUSED_TH"] = std::to_string( cfg.fused_tile_r + 2 * cfg.geometry.halo );
        out.defines["PHOENIX_FUSED_STAGES"] = std::to_string( cfg.fused_stages );
        const int fused_elems = ( cfg.fused_tile_c + 2 * cfg.geometry.halo ) * ( cfg.fused_tile_r + 2 * cfg.geometry.halo );
        out.defines["PHOENIX_FUSED_CPT"] = std::to_string( ( fused_elems + cfg.block_size - 1 ) / cfg.block_size );
    }

    if ( cfg.elements_per_thread > 1 )
        out.defines["PHOENIX_EPT"] = std::to_string( cfg.elements_per_thread );

    for ( const auto& [name, value] : cfg.flag_defines ) {
        if ( !isValidBakedLiteral( value ) )
            throw std::runtime_error( "emitSkeleton: invalid flag literal for '" + name + "': " + value );
        out.defines[name] = value;
    }

    for ( const auto& [name, value] : targetFlagDefines( cfg.target ) )
        out.defines[name] = value;

    for ( const auto& [name, value] : out.defines ) {
        src += "#define ";
        src += name;
        src += ' ';
        src += value;
        src += '\n';
    }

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

    if ( !cfg.env_prelude.empty() ) {
        src += "\n";
        src += cfg.env_prelude;
    }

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

    for ( const Binding& b : bindings.shared ) {
        src += "\ngroupshared ";
        src += slangElementType( b.selected );
        src += " ";
        src += b.name;
        src += "[";
        src += b.shared_extent > 0 ? std::to_string( b.shared_extent ) : "PHOENIX_BLOCK_SIZE";
        src += "];\n";
    }

    src += "\n[shader(\"compute\")]\n";
    src += "[numthreads(" + std::to_string( cfg.block_size ) + ", 1, 1)]\n";
    src += "void ";
    src += kernel_name;
    src += "(\n";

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

}
