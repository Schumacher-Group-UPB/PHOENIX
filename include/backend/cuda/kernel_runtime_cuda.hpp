#pragma once

/**
 * @file kernel_runtime_cuda.hpp
 * @brief CUDA realization of the backend-neutral KernelRuntime
 *        (include/backend/kernel_runtime.hpp + source/backend/kernel_runtime.cpp).
 *
 * Everything about the kernel lifecycle — key derivation, DSL emission, the disk
 * cache, the async compile + variant-fallback machinery, scalar packing, arglist
 * caching, debug dumping and the launch bookkeeping — lives in the base class.
 * What is genuinely CUDA is exactly three things:
 *   - the toolchain probe (compute capability -> -arch, device name + driver
 *     version for the cache identity, build toolkit -> NVRTC include path),
 *   - making the primary context current on each compile worker thread,
 *   - the compile itself (JitCompiler: slangc -> CUDA C++ -> NVRTC -> CudaModule)
 *     and the CudaKernelProgram that cuLaunchKernel's the resulting CUfunction.
 */

#include "backend/kernel_runtime.hpp"
#include "backend/cuda/nvrtc/nvrtc.hpp"
#include "core/types.hpp"

namespace PHOENIX {

class Solver;
class Dispatcher;

/**
 * @brief A loaded CUmodule plus the resolved CUfunction of its single entry point.
 * Destroying it unloads the module, which is why the base class parks replaced
 * variants in `retired_` until a re-record has happened (see install()).
 */
class CudaKernelProgram final : public KernelProgram {
   public:
    /**
     * @brief Wrap a loaded module and its resolved entry function.
     * @param module  the loaded CUmodule (moved in).
     * @param fn      the module's entry function.
     */
    CudaKernelProgram( DSL::NVRTC::CudaModule module, CUfunction fn )
        : module_( std::move( module ) ), fn_( fn ) {}

    /**
     * @brief Launch the kernel with cuLaunchKernel.
     */
    void launch( const LaunchShape& shape, DSL::KernelArgList& args, StreamHandle stream ) override {
        // The positional void** block is exactly what cuLaunchKernel wants.
        module_.launch( fn_, dim3( shape.gx, shape.gy, shape.gz ), dim3( shape.bx, shape.by, shape.bz ),
                        args.pointers(), static_cast<CUstream>( stream ) );
    }

   private:
    DSL::NVRTC::CudaModule module_; ///< the loaded module (unloaded on destruction)
    CUfunction fn_ = nullptr; ///< the resolved entry function
};

class KernelRuntimeCUDA final : public KernelRuntime {
   public:
    /**
     * @brief Construct the CUDA kernel runtime.
     * @param solver      the solver whose kernels this runtime serves.
     * @param dispatcher  the dispatcher the launches are submitted through.
     */
    KernelRuntimeCUDA( Solver& solver, Dispatcher& dispatcher );
    /**
     * @brief Virtual destructor; stops the workers before the CUDA state is torn down.
     */
    ~KernelRuntimeCUDA() override;

   protected:
    /**
     * @brief Fill in the CUDA half of the toolchain identity.
     */
    void probeToolchain( DSL::JitToolchain& tool ) override;
    /**
     * @brief Make the primary context current on a compile worker thread.
     */
    void bindWorkerThread() override;
    /**
     * @brief Compile one emitted kernel through JitCompiler.
     */
    CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool,
                                   bool want_asm = false ) override;

   private:
    int device_ = 0; ///< the workers' cudaSetDevice target (primary context)
};

} // namespace PHOENIX
