// KernelRuntimeCUDA implementation (include/backend/cuda/kernel_runtime_cuda.hpp):
// the CUDA half of the JIT kernel runtime — toolchain probe, worker-thread
// context binding, and the slangc -> NVRTC compile that produces a
// CudaKernelProgram. Everything else is in the backend-neutral base class.

#include "backend/cuda/kernel_runtime_cuda.hpp"

#include "backend/cuda/ptx_opcount.hpp"

#include <cstdlib>
#include <string>

#include "backend/cuda/jit_compiler.hpp"
#include "solver/solver.hpp"

namespace PHOENIX {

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
    // that resolve to float16). Derive the toolkit root from CUDA_PATH, which
    // the CUDA installer always sets on Windows.
    if ( const char* cuda_path = std::getenv( "CUDA_PATH" ); cuda_path && *cuda_path )
        tool.cuda_include = std::string( cuda_path ) + "/include";

    // The disk-cache identity needs the running device + driver. Use the
    // system's chosen device (the harness calls cudaSetDevice only after the
    // solver is constructed), so --gpu N picks the right arch, cache key and
    // worker context.
    device_ = int( solver_.system.cuda_device );
    int major = 0, minor = 0;
    cudaDeviceGetAttribute( &major, cudaDevAttrComputeCapabilityMajor, device_ );
    cudaDeviceGetAttribute( &minor, cudaDevAttrComputeCapabilityMinor, device_ );
    tool.arch_flag = "-arch=sm_" + std::to_string( major * 10 + minor );

    // The disk-cache identity needs the running device + driver.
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
auto KernelRuntimeCUDA::compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool )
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
    return out;
}

} // namespace PHOENIX
