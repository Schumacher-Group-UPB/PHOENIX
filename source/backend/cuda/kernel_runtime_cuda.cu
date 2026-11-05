// KernelRuntimeCUDA implementation (include/backend/cuda/kernel_runtime_cuda.hpp):
// the CUDA half of the JIT kernel runtime — toolchain probe, worker-thread
// context binding, and the slangc -> NVRTC compile that produces a
// CudaKernelProgram. Everything else is in the backend-neutral base class.

#include "backend/cuda/kernel_runtime_cuda.hpp"

#include "backend/cuda/cuda_availability.hpp"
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
constexpr const char* kExeSuffix = ".exe";
#else
constexpr const char* kExeSuffix = "";
#endif

// Existence check by opening the file, not std::filesystem: this translation
// unit is nvcc-compiled and the header-only filesystem machinery is a needless
// risk here. A directory fails to open on both Windows and Linux.
bool regularFile( const std::string& p ) {
    if ( p.empty() ) return false;
    std::ifstream f( p, std::ios::binary );
    return f.good();
}

// PATH entries, in order.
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

std::string readTextFile( const std::string& path ) {
    std::ifstream f( path, std::ios::binary );
    if ( !f ) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Locate nvdisasm (the SASS disassembler that ships with the CUDA toolkit).
// Prefer the toolkit the runtime already targets, then PATH. Empty when absent.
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
    // The toolkit the binary was built against first (toolkitRoot already folds
    // in PHOENIX_CUDA/CUDA_PATH), then CUDA_HOME and the PATH directories.
    addBinDir( PHOENIX::CUDA::toolkitRoot() );
    if ( const char* h = std::getenv( "CUDA_HOME" ); h && *h ) addBinDir( h );
    for ( std::string& d : pathDirectories() ) dirs.push_back( std::move( d ) );

    const std::string exe = std::string( "nvdisasm" ) + kExeSuffix;
    for ( const std::string& d : dirs )
        if ( regularFile( d + exe ) ) return d + exe;
    return {};
}

} // namespace

KernelRuntimeCUDA::KernelRuntimeCUDA( Solver& solver, Dispatcher& dispatcher )
    : KernelRuntime( solver, dispatcher ) {
    // Second construction phase, run here (not in the base constructor) so the
    // virtual probeToolchain() below resolves to this class.
    startWorkers();
}

KernelRuntimeCUDA::~KernelRuntimeCUDA() {
    // Stop the compile workers while this object's overrides still exist: a
    // worker may be inside compileProgram()/bindWorkerThread().
    stopWorkers();
}

void KernelRuntimeCUDA::probeToolchain( DSL::JitToolchain& tool ) {
    // The half path needs the CUDA toolkit headers (cuda_fp16.h) on NVRTC's
    // include path (JitCompiler adds --include-path <cuda_include> for kernels
    // that resolve to float16). Use the toolkit the binary was built against,
    // not CUDA_PATH: with 12.x and 13.x both installed, CUDA_PATH often names
    // the older one and NVRTC would then see mismatched headers.
    const std::string cuda_root = PHOENIX::CUDA::toolkitRoot();
    if ( !cuda_root.empty() )
        tool.cuda_include = cuda_root + "/include";

    // `--jit debug asm` disassembles NVRTC's cubin into SASS; nvdisasm ships
    // with the toolkit. Resolved here (solver thread) so a missing tool is
    // reported once, not from every compile worker.
    tool.disassembler = resolveNvdisasm();
    if ( solver_.system.jit.debug.dump_asm && tool.disassembler.empty() )
        PHOENIX::print::warn( "--jit debug asm: nvdisasm not found; CUDA SASS will be skipped "
                              "(install the CUDA toolkit or put nvdisasm on PATH)" );

    // The disk-cache identity needs the running device + driver. Use the
    // system's chosen device (the harness calls cudaSetDevice only after the
    // solver is constructed), so --gpu N picks the right arch, cache key and
    // worker context.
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
    cudaSetDevice( device_ );
    cudaFree( nullptr ); // initialize + make the primary context current on this thread (cuModuleLoadData needs it)
}

// slangc -> CUDA C++ -> NVRTC -> CUmodule, consulting the shared disk cache.
// Called from the solver thread (compileInline/kernelSync) and from every
// compile worker, so the JitCompiler is a local: it holds nothing but the cache
// pointer, and the per-thread scratch directory rides in `tool`.
// Trailing return type on purpose: CompileOutcome is protected, so it must be
// looked up in the class's scope, not the enclosing namespace's.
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
    // Static op mix from the PTX. Populated on a disk-cache hit too, because the
    // cache stores the PTX itself — if it were empty there, every cached kernel
    // would silently report zero ops.
    out.cost = countPtxOps( res.ptx );

    // --jit debug asm: PTX verbatim, plus SASS disassembled from the cubin NVRTC
    // emitted alongside it. Skipped on a disk-cache hit (only PTX is stored) and
    // when nvdisasm is unavailable.
    if ( want_asm && !out.from_cache ) {
        out.asm_artifacts.push_back( { ".ptx", res.ptx } );
        if ( !res.cubin.empty() && !tool.disassembler.empty() ) {
            const std::string cubin_path = tool.work_dir + "/" + meta.entry_name + ".cubin";
            const std::string sass_path = tool.work_dir + "/" + meta.entry_name + ".sass";
            {
                std::ofstream cf( cubin_path, std::ios::binary );
                if ( cf ) cf.write( res.cubin.data(), std::streamsize( res.cubin.size() ) );
            }
            // nvdisasm has no output-file option; redirect stdout. -c keeps the
            // dump to code sections only. The `call` prefix dodges cmd.exe's
            // /c leading-quote rule, which would otherwise split a quoted
            // "C:\Program Files\..." path at its first space.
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

} // namespace PHOENIX
