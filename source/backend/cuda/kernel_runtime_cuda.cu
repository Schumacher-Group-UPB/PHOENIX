/**
 * @file kernel_runtime_cuda.cu
 * @brief The CUDA half of the JIT kernel runtime: toolchain probe, worker context, compile.
 *
 * Everything else lives in the backend-neutral base class.
 */

#include "backend/cuda/kernel_runtime_cuda.hpp"

#include "backend/cuda/cuda_availability.hpp"
#include "backend/cuda/primary_context.hpp"
#include "backend/cuda/ptx_opcount.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "backend/cuda/jit_compiler.hpp"
#include "backend/detail/tool_locator.hpp"
#include "misc/print.hpp"
#include "solver/solver.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Locates nvdisasm, the SASS disassembler shipped with the toolkit.
 * Searches the toolkit the runtime already targets first (toolkitRoot folds in PHOENIX_CUDA and
 * CUDA_PATH), then CUDA_HOME, then PATH.
 * @return [std::string] The path, or empty when it is absent.
 */
std::string resolveNvdisasm() {
    std::vector<std::string> dirs;
    const auto addBinDir = [&]( const std::string& root ) {
        if ( !root.empty() ) dirs.push_back( root + "/bin" );
    };
    addBinDir( PHOENIX::CUDA::toolkitRoot() );
    if ( const char* h = std::getenv( "CUDA_HOME" ); h && *h ) addBinDir( h );
    return Tool::findExecutable( "nvdisasm", dirs );
}

}

KernelRuntimeCUDA::KernelRuntimeCUDA( Solver& solver, Dispatcher& dispatcher )
    : KernelRuntime( solver, dispatcher ) {
    CUDA::bindCurrentThread( int( solver.system.cuda_device ) );
    startWorkers();
}

KernelRuntimeCUDA::~KernelRuntimeCUDA() {
    stopWorkers();
}

void KernelRuntimeCUDA::probeToolchain( DSL::JitToolchain& tool ) {
    const std::string cuda_root = PHOENIX::CUDA::toolkitRoot();
    if ( !cuda_root.empty() )
        tool.cuda_include = cuda_root + "/include";

    tool.disassembler = resolveNvdisasm();
    if ( solver_.system.jit.debug.dump_asm && tool.disassembler.empty() )
        PHOENIX::print::warn( "--jit debug asm: nvdisasm not found; CUDA SASS will be skipped "
                              "(install the CUDA toolkit or put nvdisasm on PATH)" );

    device_ = int( solver_.system.cuda_device );
    int major = 0, minor = 0;
    cudaDeviceGetAttribute( &major, cudaDevAttrComputeCapabilityMajor, device_ );
    cudaDeviceGetAttribute( &minor, cudaDevAttrComputeCapabilityMinor, device_ );
    tool.arch_flag = "-arch=sm_" + std::to_string( major * 10 + minor );

    cudaDeviceProp prop;
    cudaGetDeviceProperties( &prop, device_ );
    tool.device_name = prop.name;
    int driver_version = 0;
    cudaDriverGetVersion( &driver_version );
    tool.driver_version = std::to_string( driver_version );
}

void KernelRuntimeCUDA::bindWorkerThread() {
    CUDA::bindCurrentThread( device_ );
}

auto KernelRuntimeCUDA::compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool, bool want_asm )
    -> CompileOutcome {
    DSL::JitCompiler compiler;
    compiler.setCache( cache() );
    DSL::JitCompiler::Result res = compiler.compile( meta, tool );
    const CUfunction fn = res.module.kernel( meta.entry_name.c_str() );

    CompileOutcome out;
    out.program = std::make_unique<CudaKernelProgram>( std::move( res.module ), fn );
    out.aux_source = std::move( res.cuda );
    out.from_cache = res.from_cache;
    out.cost = countPtxOps( res.ptx );

    if ( want_asm && !out.from_cache ) {
        out.asm_artifacts.push_back( { ".ptx", res.ptx } );
        if ( !res.cubin.empty() && !tool.disassembler.empty() ) {
            const std::string cubin_path = tool.work_dir + "/" + meta.entry_name + ".cubin";
            const std::string sass_path = tool.work_dir + "/" + meta.entry_name + ".sass";
            {
                std::ofstream cf( cubin_path, std::ios::binary );
                if ( cf ) cf.write( res.cubin.data(), std::streamsize( res.cubin.size() ) );
            }
            const std::string cmd = "\"" + tool.disassembler + "\" -c \"" + cubin_path + "\" > \"" + sass_path + "\"";
            std::string sass = Tool::runToolToText( cmd, sass_path );
            if ( !sass.empty() ) out.asm_artifacts.push_back( { ".sass", std::move( sass ) } );
            std::remove( cubin_path.c_str() );
            std::remove( sass_path.c_str() );
        }
    }
    return out;
}

}
