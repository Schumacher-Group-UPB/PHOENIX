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
#include <sstream>
#include <string>
#include <vector>

#include "backend/cuda/jit_compiler.hpp"
#include "misc/print.hpp"
#include "solver/solver.hpp"

namespace PHOENIX {

namespace {

#if defined( _WIN32 )
constexpr const char* kExeSuffix = ".exe"; ///< TODO
#else
constexpr const char* kExeSuffix = ""; ///< TODO
#endif

/**
 * @brief Whether @p p can be opened as a file.
 * @param[in] p [const std::string&] TODO
 * @return [bool] TODO
 * @note Deliberately not std::filesystem: this translation unit is nvcc-compiled, and the
 * header-only filesystem machinery is a needless risk there. A directory fails to open on both
 * platforms.
 */
bool regularFile( const std::string& p ) {
    if ( p.empty() ) return false;
    std::ifstream f( p, std::ios::binary );
    return f.good();
}

/**
 * @brief The PATH entries in order, each with a trailing separator.
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> pathDirectories() {
    std::vector<std::string> out;
    const char* path = std::getenv( "PATH" );
    if ( !path || !*path ) return out;
    const std::string p( path );
#if defined( _WIN32 )
    const char sep = ';';
    const char slash = '\\';
#else
    const char sep = ':';
    const char slash = '/';
#endif
    std::size_t start = 0;
    for ( ;; ) {
        const std::size_t end = p.find( sep, start );
        std::string dir = p.substr( start, end == std::string::npos ? std::string::npos : end - start );
        if ( !dir.empty() && dir.back() != slash ) dir.push_back( slash );
        out.push_back( std::move( dir ) );
        if ( end == std::string::npos ) break;
        start = end + 1;
    }
    return out;
}

/**
 * @brief Reads a whole file as text; empty when it cannot be opened.
 * @param[in] path [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/**
 * @brief Locates nvdisasm, the SASS disassembler shipped with the toolkit.
 * Searches the toolkit the runtime already targets first (toolkitRoot folds in PHOENIX_CUDA and
 * CUDA_PATH), then CUDA_HOME, then PATH.
 * @return [std::string] The path, or empty when it is absent.
 */
std::string resolveNvdisasm() {
    std::vector<std::string> dirs;
#if defined( _WIN32 )
    const char slash = '\\';
#else
    const char slash = '/';
#endif
    const auto addBinDir = [&]( std::string d ) {
        if ( d.empty() ) return;
        if ( d.back() != slash ) d.push_back( slash );
        d += "bin";
        d.push_back( slash );
        dirs.push_back( std::move( d ) );
    };
    addBinDir( PHOENIX::CUDA::toolkitRoot() );
    if ( const char* h = std::getenv( "CUDA_HOME" ); h && *h ) addBinDir( h );
    for ( std::string& d : pathDirectories() ) dirs.push_back( std::move( d ) );

    const std::string exe = std::string( "nvdisasm" ) + kExeSuffix;
    for ( const std::string& d : dirs )
        if ( regularFile( d + exe ) ) return d + exe;
    return {};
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
            std::string cmd;
#if defined( _WIN32 )
            cmd = "call ";
#endif
            cmd += "\"" + tool.disassembler + "\" -c \"" + cubin_path + "\" > \"" + sass_path + "\"";
            if ( std::system( cmd.c_str() ) == 0 ) {
                std::string sass = readTextFile( sass_path );
                if ( !sass.empty() ) out.asm_artifacts.push_back( { ".sass", std::move( sass ) } );
            }
            std::remove( cubin_path.c_str() );
            std::remove( sass_path.c_str() );
        }
    }
    return out;
}

}
