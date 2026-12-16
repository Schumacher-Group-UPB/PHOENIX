/**
 * @file kernel_debug_dump.cpp
 * @brief Writes the `--jit debug` kernel, intermediate and assembly dumps.
 */

#include "backend/kernel_debug_dump.hpp"

#include <filesystem>
#include <fstream>
#include <system_error>

#include "dsl/hash.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief File-name stem shared by the .slang, .cu and index entries of one kernel.
 * @param[in] key [const KernelKey&] The codegen identity of the kernel.
 * @param[in] meta [const DSL::DslKernel&] The emitted kernel, for its entry name and source hash.
 * @return [std::string] `<family>_s<stage>_<entry>_<source hash>`.
 */
std::string sourceStem( const KernelKey& key, const DSL::DslKernel& meta ) {
    return std::string( kernelFamilyName( key.family ) ) + "_s" + std::to_string( key.stage )
           + "_" + meta.entry_name + "_" + DSL::hex64( DSL::fnv1a64( meta.source ) );
}

}

KernelDebugDump::KernelDebugDump( Solver& solver ) : solver_( solver ) {}

std::string KernelDebugDump::directory() const {
    auto& system = solverSystem( solver_ );
    const auto& dbg = system.jit.debug;
    if ( dbg.path.empty() ) return system.filehandler.outputPath + "debug/kernels/";
    const char last = dbg.path.back();
    return ( last == '/' || last == '\\' ) ? dbg.path : dbg.path + "/";
}

bool KernelDebugDump::selects( const KernelKey& key, const DSL::DslKernel& meta ) const {
    const auto& dbg = solverSystem( solver_ ).jit.debug;
    if ( !dbg.dump_kernels ) return false;
    if ( dbg.filter.empty() ) return true;
    return CLIO::globMatch( dbg.filter, kernelFamilyName( key.family ) ) || CLIO::globMatch( dbg.filter, meta.entry_name );
}

void KernelDebugDump::dumpSource( const KernelKey& key, const std::string& key_str, const DSL::DslKernel& meta ) const {
    if ( !selects( key, meta ) ) return;

    const std::string dir = directory();
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec ) {
        PHOENIX::print::error( "--debug kernels: cannot create '" + dir + "': " + ec.message() );
        return;
    }

    const std::string stem = sourceStem( key, meta );
    const std::string file = dir + stem + ".slang";
    {
        std::ofstream out( file, std::ios::binary );
        if ( !out ) {
            PHOENIX::print::error( "--debug kernels: cannot write '" + file + "'" );
            return;
        }
        out << meta.source;
    }
    {
        std::ofstream idx( dir + "index.txt", std::ios::app );
        if ( idx ) idx << stem << ".slang\t" << key_str << "\n";
    }

    if ( solverSystem( solver_ ).jit.debug.to_stdout )
        PHOENIX::print::plain( "\n// ===== " + stem + " =====\n" + meta.source );

    PHOENIX::print::debug( "Dumped kernel " + stem + ".slang", PHOENIX::print::Style::Secondary );
}

void KernelDebugDump::dumpCuda( const KernelKey& key, const DSL::DslKernel& meta, const std::string& aux_source ) const {
    if ( aux_source.empty() || !selects( key, meta ) ) return;
    const std::string dir = directory();
    std::ofstream out( dir + sourceStem( key, meta ) + ".cu", std::ios::binary );
    if ( out ) out << aux_source;
}

void KernelDebugDump::dumpAsm( const KernelKey& key, const DSL::DslKernel& meta,
                               const std::vector<KernelAsmArtifact>& artifacts ) const {
    if ( artifacts.empty() || !selects( key, meta ) ) return;
    const std::string dir = directory();
    const std::string stem = std::string( kernelFamilyName( key.family ) ) + "_s" + std::to_string( key.stage ) + "_" + meta.entry_name;
    for ( const KernelAsmArtifact& a : artifacts ) {
        if ( a.text.empty() ) continue;
        std::ofstream out( dir + stem + a.ext, std::ios::binary );
        if ( out ) out << a.text;
    }
    PHOENIX::print::debug( "Dumped assembly for " + stem, PHOENIX::print::Style::Secondary );
}

void KernelDebugDump::warnWarmCacheOnce() const {
    if ( warned_.exchange( true ) ) return;
    PHOENIX::print::warn( "--jit debug: the kernel came from the JIT disk cache, so only the .slang source and index.txt were written; "
                          "the CUDA translation (.cu) and assembly (.ptx/.sass, or .spvasm on Vulkan) are only produced by an actual compile. "
                          "Re-run with `--jit alwaysrecompile` (or `--jit nocache`, or a fresh `--jit cache <dir>`) to emit them. "
                          "This warning is printed once per run." );
}

}
