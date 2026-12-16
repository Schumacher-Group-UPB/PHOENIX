#pragma once

/**
 * @file kernel_runtime_vulkan.hpp
 * @brief Vulkan realisation of the backend-neutral KernelRuntime.
 *
 * The emitted Slang source is identical to the CUDA one. Only the toolchain probe, the slangc
 * SPIR-V compile and the descriptor-set launch are Vulkan-specific.
 */

#include <memory>
#include <string>

#include "backend/kernel_runtime.hpp"
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

class Solver;
class Dispatcher;

namespace VK {
class Context;
}

/**
 * @brief SPIR-V kernel runtime: compiles through slangc and launches via descriptors.
 */
class KernelRuntimeVulkan final : public KernelRuntime {
   public:
    /**
     * @brief Constructs the runtime for @p solver in @p context.
     * The base constructor cannot call probeToolchain(), so the compile workers are
     * started here instead, at the same second-phase point as the CUDA runtime.
     * @param[in,out] solver [Solver&] Solver the runtime serves.
     * @param[in,out] dispatcher [Dispatcher&] Dispatcher that owns the plan; must outlive the runtime.
     * @param[in,out] context [VK::Context&] Context the pipelines are created in; must outlive the runtime.
     */
    KernelRuntimeVulkan( Solver& solver, Dispatcher& dispatcher, VK::Context& context );
    /**
     * @brief Stops the compile workers before the Vulkan state is torn down.
     */
    ~KernelRuntimeVulkan() override;

   protected:
    /**
     * @brief Fills in the Vulkan half of the toolchain identity.
     * SPIR-V has no `-arch`, but the field still has to identify the target uniquely
     * because it is part of the disk-cache key: a module built for one device's feature
     * set must not be served to another. The disassembler is resolved once here, on the
     * solver thread, so a missing tool is reported once rather than per compile worker.
     * @param[in,out] tool [DSL::JitToolchain&] Toolchain description whose Vulkan fields are filled.
     */
    void probeToolchain( DSL::JitToolchain& tool ) override;
    /**
     * @brief Vulkan emits SPIR-V, so DSL bodies get PHOENIX_TARGET_VULKAN 1.
     * @return [DSL::DslTarget] DslTarget::Vulkan.
     */
    DSL::DslTarget target() const override {
        return DSL::DslTarget::Vulkan;
    }
    /**
     * @brief Compiles one emitted kernel through slangc into a compute pipeline.
     * The cache key covers the emitted source and a tag whose first field is the backend,
     * so a CUDA PTX entry for the same source can never be loaded here; a module is only
     * reused together with its reflection, because one without the other cannot be bound.
     * The asm dump is skipped on a cache hit and when spirv-dis is missing, and its
     * command carries a `call` prefix so cmd.exe does not split a quoted
     * `C:\Program Files\...` path at its first space.
     * @param[in] meta [const DSL::DslKernel&] Emitted kernel: source, entry name and metadata.
     * @param[in] tool [const DSL::JitToolchain&] Toolchain identity and options.
     * @param[in] want_asm [bool] Also produce the disassembled SPIR-V artifact.
     * @return [CompileOutcome] Pipeline program and its artefacts.
     * @note There is no bindWorkerThread override: Vulkan has no per-thread current context, so
     * the base class's no-op is correct rather than merely unimplemented.
     */
    CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool,
                                   bool want_asm = false ) override;

   private:
    VK::Context& context_; ///< the Vulkan context pipelines are created in
};

}
