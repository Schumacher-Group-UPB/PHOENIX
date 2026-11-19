#pragma once

/**
 * @file kernel_runtime_cuda.hpp
 * @brief CUDA realisation of the backend-neutral KernelRuntime.
 *
 * Only the toolchain probe, the per-worker primary-context binding and the NVRTC compile are
 * CUDA-specific; the kernel lifecycle stays on the base class.
 */

#include "backend/kernel_runtime.hpp"
#include "backend/cuda/nvrtc/nvrtc.hpp"
#include "core/types.hpp"

namespace PHOENIX {

class Solver;
class Dispatcher;

/**
 * @brief A loaded CUmodule plus the resolved CUfunction of its single entry point.
 * @note Destroying it unloads the module, so a replaced variant must stay alive in `retired_`
 * until after the next re-record.
 */
class CudaKernelProgram final : public KernelProgram {
   public:
    /**
     * @brief Wraps a loaded @p module and its resolved entry function @p fn.
     * @param[in] module [DSL::NVRTC::CudaModule] Loaded module; ownership moves into the program.
     * @param[in] fn [CUfunction] Resolved entry function inside @p module.
     */
    CudaKernelProgram( DSL::NVRTC::CudaModule module, CUfunction fn )
        : module_( std::move( module ) ), fn_( fn ) {}

    /**
     * @brief Launches the kernel with cuLaunchKernel.
     * Passes args.pointers() as kernelParams: the positional void** block is already the layout
     * cuLaunchKernel expects.
     * @param[in] shape [const LaunchShape&] Grid and block dimensions.
     * @param[in,out] args [DSL::KernelArgList&] Positional kernel arguments.
     * @param[in] stream [StreamHandle] CUDA stream the launch is enqueued on.
     */
    void launch( const LaunchShape& shape, DSL::KernelArgList& args, StreamHandle stream ) override {
        module_.launch( fn_, dim3( shape.gx, shape.gy, shape.gz ), dim3( shape.bx, shape.by, shape.bz ),
                        args.pointers(), static_cast<CUstream>( stream ) );
    }

   private:
    DSL::NVRTC::CudaModule module_; ///< the loaded module (unloaded on destruction)
    CUfunction fn_ = nullptr; ///< the resolved entry function
};

/**
 * @brief CUDA kernel runtime: NVRTC compile and CUmodule launch.
 */
class KernelRuntimeCUDA final : public KernelRuntime {
   public:
    /**
     * @brief Constructs the runtime for @p solver; @p dispatcher must outlive it.
     * Retains the primary context of the configured device before any worker exists, so the
     * workers, the solver thread and the GUI frame loop all bind to one handle that outlives the
     * thread that happened to create it (see backend/cuda/primary_context.hpp).
     * @param[in,out] solver [Solver&] Solver the runtime serves.
     * @param[in,out] dispatcher [Dispatcher&] Dispatcher that owns the plan; must outlive the runtime.
     */
    KernelRuntimeCUDA( Solver& solver, Dispatcher& dispatcher );
    /**
     * @brief Stops the compile workers before the CUDA state is torn down.
     */
    ~KernelRuntimeCUDA() override;

   protected:
    /**
     * @brief Fills in the CUDA half of the toolchain identity.
     * The half path needs the toolkit headers on NVRTC's include path, and the baked toolkit is
     * preferred over CUDA_PATH: with 12.x and 13.x both installed, CUDA_PATH often names the older one
     * and NVRTC would see mismatched headers. The disassembler is resolved here, on the solver thread,
     * so a missing tool is reported once instead of from every worker. The arch and device name come
     * from the system's chosen device, since the harness calls cudaSetDevice only after this point.
     * @param[in,out] tool [DSL::JitToolchain&] Toolchain description whose CUDA fields are filled.
     */
    void probeToolchain( DSL::JitToolchain& tool ) override;
    /**
     * @brief Makes the tuned device and its retained primary context current on the calling worker.
     * @note cuModuleLoadData needs the primary context to be current on the calling thread; see
     * backend/cuda/primary_context.hpp for why it is retained process-wide instead of inherited
     * from whichever thread happened to create it.
     */
    void bindWorkerThread() override;
    /**
     * @brief Compiles one kernel: Slang to CUDA C++, NVRTC, then cuModuleLoadData.
     * Called from the solver thread and from every worker, so the JitCompiler is a local: it holds
     * nothing but the cache pointer, and the per-thread scratch directory rides in @p tool. The trailing
     * return type is required because CompileOutcome is protected and must resolve in class scope. The op
     * mix is counted even on a disk-cache hit, since the cache stores the PTX itself and an empty PTX
     * there would silently report zero operations. nvdisasm has no output-file option, so its stdout is
     * redirected and `-c` keeps the dump to code sections; on Windows the command needs a `call` prefix
     * to dodge cmd.exe's leading-quote rule, which would otherwise split a quoted path at its first space.
     * @param[in] meta [const DSL::DslKernel&] Emitted kernel: source, entry name and metadata.
     * @param[in] tool [const DSL::JitToolchain&] Toolchain identity and options.
     * @param[in] want_asm [bool] Also produce the PTX and disassembled SASS artifacts.
     * @return [CompileOutcome] Loaded program and its artefacts.
     */
    CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool,
                                   bool want_asm = false ) override;

   private:
    int device_ = 0; ///< the workers' bind target (the retained primary context of this device)
};

}
