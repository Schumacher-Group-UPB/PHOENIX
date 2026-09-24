#pragma once

/**
 * @file kernel_runtime_vulkan.hpp
 * @brief Vulkan realization of the backend-neutral KernelRuntime
 *        (include/backend/kernel_runtime.hpp).
 *
 * Everything about the kernel lifecycle — key derivation, DSL emission, the disk
 * cache, the async compile + variant-fallback machinery, scalar packing, arglist
 * caching, debug dumping — lives in the base class and is shared verbatim with
 * CUDA. What is Vulkan is exactly three things:
 *   - the toolchain probe (device name + driver for the cache identity; the
 *     cache tag says "spirv" so a PTX entry can never be served here),
 *   - the compile: slangc -target spirv -> VkShaderModule -> descriptor set
 *     layout (from the reflection) -> pipeline layout -> compute pipeline,
 *   - the launch: write a descriptor set, push the pointer constants, dispatch.
 *
 * The emitted Slang source is IDENTICAL to the CUDA one — there is no Vulkan
 * skeleton. See vk_kernel_layout.hpp for the binding mapping this relies on and
 * how it was established (decoded out of the emitted SPIR-V, not assumed).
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
     * @brief Construct the Vulkan kernel runtime.
     * @param solver      the solver whose kernels this runtime serves.
     * @param dispatcher  the dispatcher the launches are submitted through.
     * @param context     the Vulkan context the pipelines are created in.
     */
    KernelRuntimeVulkan( Solver& solver, Dispatcher& dispatcher, VK::Context& context );
    /**
     * @brief Virtual destructor; stops the workers before the Vulkan state is torn down.
     */
    ~KernelRuntimeVulkan() override;

   protected:
    /**
     * @brief Fill in the Vulkan half of the toolchain identity.
     */
    void probeToolchain( DSL::JitToolchain& tool ) override;
    /**
     * @brief Vulkan emits SPIR-V, so DSL bodies get PHOENIX_TARGET_VULKAN 1.
     */
    DSL::DslTarget target() const override {
        return DSL::DslTarget::Vulkan;
    }
    /**
     * @brief Compile one emitted kernel through slangc into a pipeline. There is no
     * bindWorkerThread override: Vulkan has no per-thread current context to
     * make current (the device handle is shared), so the base class's no-op is
     * correct rather than merely unimplemented.
     */
    CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool,
                                   bool want_asm = false ) override;

   private:
    VK::Context& context_; ///< the Vulkan context pipelines are created in
};

} // namespace PHOENIX
