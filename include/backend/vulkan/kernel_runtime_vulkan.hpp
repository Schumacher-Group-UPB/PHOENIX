#pragma once

// Vulkan realization of the backend-neutral KernelRuntime
// (include/backend/kernel_runtime.hpp).
//
// Everything about the kernel lifecycle — key derivation, DSL emission, the disk
// cache, the async compile + variant-fallback machinery, scalar packing, arglist
// caching, debug dumping — lives in the base class and is shared verbatim with
// CUDA. What is Vulkan is exactly three things:
//   - the toolchain probe (device name + driver for the cache identity; the
//     cache tag says "spirv" so a PTX entry can never be served here),
//   - the compile: slangc -target spirv -> VkShaderModule -> descriptor set
//     layout (from the reflection) -> pipeline layout -> compute pipeline,
//   - the launch: write a descriptor set, push the pointer constants, dispatch.
//
// The emitted Slang source is IDENTICAL to the CUDA one — there is no Vulkan
// skeleton. See vk_kernel_layout.hpp for the binding mapping this relies on and
// how it was established (decoded out of the emitted SPIR-V, not assumed).

#include <memory>
#include <string>
#include <vector>

#include "backend/kernel_runtime.hpp"
#include "dsl/jit_toolchain.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

class Solver;
class Dispatcher;

namespace VK {
class Context;
}

// SPIR-V is a stream of 32-bit words, but both compile paths receive it as bytes
// (slangc writes a file; the disk cache stores a blob). Throws when the size is
// not a whole number of words — a truncated module would otherwise surface as an
// opaque driver error at pipeline creation.
std::vector<std::uint32_t> spirvWords( const void* data, std::size_t bytes, const std::string& name );

// Build a launchable program from an already-compiled SPIR-V module and its
// reflection JSON. Separated from KernelRuntimeVulkan (which adds the disk cache
// and the async-compile machinery around it) so the launch path — pipeline
// creation, descriptor writes, push constants, dispatch — can be exercised on a
// real device without standing up a Solver. That is the only way to test it in
// isolation, and it is the part most likely to fail silently.
std::unique_ptr<KernelProgram> makeVulkanProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                                                  const std::string& entry_name, const std::string& reflection_json );

// Same, starting from an emitted kernel: runs slangc (no disk cache) and then
// makeVulkanProgram. For tests and one-off checks.
std::unique_ptr<KernelProgram> compileVulkanKernel( VK::Context& context, const DSL::DslKernel& meta,
                                                    const DSL::JitToolchain& tool );

class KernelRuntimeVulkan final : public KernelRuntime {
   public:
    KernelRuntimeVulkan( Solver& solver, Dispatcher& dispatcher, VK::Context& context );
    ~KernelRuntimeVulkan() override;

   protected:
    void probeToolchain( DSL::JitToolchain& tool ) override;
    // No override for bindWorkerThread: Vulkan has no per-thread current
    // context to make current (the device handle is shared), so the base
    // class's no-op is correct rather than merely unimplemented.
    CompileOutcome compileProgram( const DSL::DslKernel& meta, const DSL::JitToolchain& tool ) override;

   private:
    VK::Context& context_;
};

} // namespace PHOENIX
