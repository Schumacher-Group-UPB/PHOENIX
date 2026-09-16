// KernelRuntimeVulkan (include/backend/vulkan/kernel_runtime_vulkan.hpp).
//
// The Solver-bound half: toolchain probe, the SPIR-V disk cache, and handing the
// compiled module to makeVulkanProgram. The launch path itself lives in
// vk_kernel_program.cpp so it can be tested without a Solver.

#include "backend/vulkan/kernel_runtime_vulkan.hpp"

#include "backend/vulkan/spirv_opcount.hpp"
#include "backend/vulkan/vk_kernel_program.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/vulkan/vk_capabilities.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/slang_frontend.hpp"

namespace PHOENIX {

KernelRuntimeVulkan::KernelRuntimeVulkan( Solver& solver, Dispatcher& dispatcher, VK::Context& context )
    : KernelRuntime( solver, dispatcher ), context_( context ) {
    // Same second-phase construction contract as KernelRuntimeCUDA: the base
    // cannot call probeToolchain() from its own constructor.
    startWorkers();
}

KernelRuntimeVulkan::~KernelRuntimeVulkan() {
    // A worker may be inside compileProgram(), which belongs to this class.
    stopWorkers();
}

void KernelRuntimeVulkan::probeToolchain( DSL::JitToolchain& tool ) {
    const VK::DeviceInfo& caps = context_.capabilities();
    // There is no -arch for SPIR-V. The field still has to identify the target
    // uniquely, because it is part of the disk-cache key: a module compiled for
    // one device's feature set must not be served to another.
    tool.arch_flag = "spirv";
    tool.device_name = caps.name;
    tool.driver_version = caps.driver_version;
    // No CUDA toolkit include path: nothing downstream of slangc here.
    tool.cuda_include.clear();
}

KernelRuntime::CompileOutcome KernelRuntimeVulkan::compileProgram( const DSL::DslKernel& meta,
                                                                   const DSL::JitToolchain& tool ) {
    CompileOutcome out;

    // The disk cache stores the SPIR-V module and its reflection. The backend is
    // the first field of the toolchain tag, so a CUDA PTX entry for the same
    // emitted source can never be loaded here.
    const std::string tag = DSL::jitToolchainTag( "spirv", tool.arch_flag, tool.device_name, tool.driver_version );
    const std::string key = DSL::JitCache::keyFor( meta.source, tag );

    std::string spirv_bytes;
    std::string reflection;
    DSL::JitCache* cache = this->cache();
    // Both halves must hit: a module without its reflection cannot be bound.
    const bool hit = cache && cache->loadText( key + ".refl", reflection ) && cache->load( key, spirv_bytes );

    if ( !hit ) {
        const DSL::SlangOutput slang = DSL::runSlang( meta, tool, DSL::SlangTarget::SpirV, /*want_reflection=*/true );
        spirv_bytes.assign( reinterpret_cast<const char*>( slang.spirv.data() ), slang.spirv.size() );
        reflection = slang.reflection_json;
        if ( cache ) {
            cache->store( key, spirv_bytes );
            cache->storeText( key + ".refl", reflection );
        }
    }
    out.from_cache = hit;

    const std::vector<std::uint32_t> words = spirvWords( spirv_bytes.data(), spirv_bytes.size(), meta.entry_name );
    // Static op mix from the SPIR-V. Counted from the same words the pipeline is
    // built from, cache hit or not.
    out.cost = VK::countSpirvOps( words.data(), words.size() );
    out.program = makeVulkanProgram( context_, words, meta.entry_name, reflection );
    return out;
}

} // namespace PHOENIX
