// The Vulkan launch path (declared in backend/vulkan/kernel_runtime_vulkan.hpp).
//
// Deliberately separate from KernelRuntimeVulkan: this unit depends only on the
// KernelProgram interface, Vulkan and the DSL, so the pipeline/descriptor/dispatch
// code can be built and tested against a real device WITHOUT linking the
// Solver-bound kernel runtime. That is what PHOENIX_vulkan_kernel_test does, and
// this path is the one most likely to fail silently, so being able to test it in
// isolation is worth the extra file.

#include "backend/vulkan/kernel_runtime_vulkan.hpp"

#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend/vulkan/vk_allocation_registry.hpp"
#include "backend/vulkan/vk_common.hpp"
#include "backend/vulkan/vk_context.hpp"
#include "backend/vulkan/vk_kernel_layout.hpp"
#include "dsl/hash.hpp"
#include "dsl/jit_cache.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/slang_frontend.hpp"

namespace PHOENIX {

namespace {

// A compiled SPIR-V kernel: shader module, layouts, pipeline, and the descriptor
// sets it has already written.
//
// Descriptor sets are CACHED PER BINDING SET, not rebuilt per launch. The
// dispatcher records its plan once and replays it every step, so a set that was
// bound during recording must still describe the right buffers at replay time —
// a set rewritten in place would silently repoint an already-recorded dispatch.
// The base runtime already caches one KernelArgList per (kernel, bindings,
// subgrid), so keying on the resolved addresses gives exactly one set per
// distinct launch, created once and then reused.
class VulkanKernelProgram final : public KernelProgram {
   public:
    VulkanKernelProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                         const std::string& entry, VK::KernelLayout layout )
        : context_( context ), layout_( std::move( layout ) ), entry_( entry ) {
        const vk::Device device = *context_.device();

        module_ = vk::raii::ShaderModule(
            context_.device(), vk::ShaderModuleCreateInfo{ .codeSize = spirv.size() * sizeof( std::uint32_t ),
                                                           .pCode = spirv.data() } );

        // One descriptor set layout, set 0, every binding a storage buffer.
        // (Measured: slangc emits StorageBuffer/Block for every StructuredBuffer
        // parameter, including the flattened Arguments members — see
        // vk_kernel_layout.hpp.)
        std::vector<vk::DescriptorSetLayoutBinding> bindings;
        bindings.reserve( layout_.bindings.size() );
        for ( const VK::KernelBinding& b : layout_.bindings )
            bindings.push_back( vk::DescriptorSetLayoutBinding{ .binding = b.binding,
                                                                .descriptorType = vk::DescriptorType::eStorageBuffer,
                                                                .descriptorCount = 1,
                                                                .stageFlags = vk::ShaderStageFlagBits::eCompute } );
        set_layout_ = vk::raii::DescriptorSetLayout(
            context_.device(), vk::DescriptorSetLayoutCreateInfo{ .bindingCount = std::uint32_t( bindings.size() ),
                                                                  .pBindings = bindings.data() } );

        const vk::DescriptorSetLayout raw_set_layout = *set_layout_;
        const vk::PushConstantRange push_range{ .stageFlags = vk::ShaderStageFlagBits::eCompute,
                                                .offset = 0,
                                                .size = layout_.push_constant_size };
        pipeline_layout_ = vk::raii::PipelineLayout(
            context_.device(), vk::PipelineLayoutCreateInfo{
                                   .setLayoutCount = 1,
                                   .pSetLayouts = &raw_set_layout,
                                   .pushConstantRangeCount = layout_.hasPushConstants() ? 1u : 0u,
                                   .pPushConstantRanges = layout_.hasPushConstants() ? &push_range : nullptr } );

        const vk::PipelineShaderStageCreateInfo stage{ .stage = vk::ShaderStageFlagBits::eCompute,
                                                       .module = *module_,
                                                       .pName = entry_.c_str() };
        pipeline_ = vk::raii::Pipeline(
            context_.device(), nullptr,
            vk::ComputePipelineCreateInfo{ .stage = stage, .layout = *pipeline_layout_ } );
        (void)device;
    }

    void launch( const LaunchShape& shape, DSL::KernelArgList& args, StreamHandle stream ) override {
        const vk::DescriptorSet set = setFor( args );

        // The push-constant payload: one device address per pointer parameter,
        // at the offset the reflection reported.
        std::vector<std::uint8_t> push( layout_.push_constant_size, 0 );
        if ( layout_.hasPushConstants() ) {
            for ( const VK::KernelPushConstant& pc : layout_.push_constants ) {
                const DSL::KernelArgList::NamedBuffer* nb = find( args, pc.name );
                if ( !nb )
                    throw std::runtime_error( "KernelRuntimeVulkan: kernel '" + entry_ +
                                              "' expects push constant '" + pc.name + "' but no binding supplied it" );
                const vk::DeviceAddress address = reinterpret_cast<vk::DeviceAddress>( nb->buffer.data );
                if ( pc.offset + pc.size > push.size() || pc.size != sizeof( address ) )
                    throw std::runtime_error( "KernelRuntimeVulkan: push constant '" + pc.name +
                                              "' has unexpected size/offset for a device address" );
                std::memcpy( push.data() + pc.offset, &address, sizeof( address ) );
            }
        }

        const auto record = [&]( vk::CommandBuffer cmd ) {
            cmd.bindPipeline( vk::PipelineBindPoint::eCompute, *pipeline_ );
            cmd.bindDescriptorSets( vk::PipelineBindPoint::eCompute, *pipeline_layout_, 0, { set }, {} );
            if ( layout_.hasPushConstants() )
                cmd.pushConstants<std::uint8_t>( *pipeline_layout_, vk::ShaderStageFlagBits::eCompute, 0, push );
            cmd.dispatch( shape.gx, shape.gy, shape.gz );
        };

        if ( stream != nullptr ) {
            // Recording into the dispatcher's plan command buffer (StreamHandle
            // carries the raw VkCommandBuffer).
            //
            // A compute->compute barrier goes BEFORE every dispatch, which makes
            // the recorded plan a strictly serial chain. That is not
            // over-caution: it reproduces CUDA's semantics exactly. The CUDA plan
            // is captured on a SINGLE stream, so its graph is already a linear
            // dependency chain — every kernel sees the previous one's writes.
            // Vulkan gives no such ordering between dispatches in one command
            // buffer, so without this the RK stages race and the physics is
            // subtly wrong rather than obviously broken.
            //
            // Recovering the parallelism CUDA also forgoes (independent subgrids,
            // say) would mean modelling the real dependency graph — worth doing
            // only against a measurement, and never before the results are right.
            const vk::CommandBuffer cmd( static_cast<VkCommandBuffer>( stream ) );
            const vk::MemoryBarrier2 barrier{
                .srcStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .srcAccessMask = vk::AccessFlagBits2::eShaderWrite,
                .dstStageMask = vk::PipelineStageFlagBits2::eComputeShader,
                .dstAccessMask = vk::AccessFlagBits2::eShaderRead | vk::AccessFlagBits2::eShaderWrite };
            cmd.pipelineBarrier2( vk::DependencyInfo{ .memoryBarrierCount = 1, .pMemoryBarriers = &barrier } );
            record( cmd );
            return;
        }

        // No plan being recorded (the standalone/immediate path): submit and
        // wait, which matches what a CUDA launch on the default stream gives
        // every caller that does not hold a stream.
        context_.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& cmd ) { record( *cmd ); } );
    }

   private:
    // Identity of one launch's buffer set: the resolved addresses themselves.
    // Two launches of the same kernel on the same buffers may share a descriptor
    // set; two launches on different buffers must not.
    static std::uint64_t bindingHash( const DSL::KernelArgList& args ) {
        std::uint64_t h = 14695981039346656037ull;
        const auto mix = [&h]( std::uint64_t v ) { h ^= v; h *= 1099511628211ull; };
        for ( const auto& nb : args.named() ) {
            for ( unsigned char c : nb.name ) mix( c );
            mix( static_cast<std::uint64_t>( reinterpret_cast<std::uintptr_t>( nb.buffer.data ) ) );
            mix( static_cast<std::uint64_t>( nb.buffer.count ) );
        }
        return h;
    }

    static const DSL::KernelArgList::NamedBuffer* find( const DSL::KernelArgList& args, const std::string& name ) {
        for ( const auto& nb : args.named() )
            if ( nb.name == name ) return &nb;
        return nullptr;
    }

    vk::DescriptorSet setFor( const DSL::KernelArgList& args ) {
        const std::uint64_t key = bindingHash( args );
        const auto it = sets_.find( key );
        if ( it != sets_.end() ) return it->second;

        // One pool per program, grown by adding another pool when a set cannot
        // be allocated. Sets are never freed individually: they live as long as
        // the program, because a recorded plan may still reference them.
        const std::uint32_t per_set = std::uint32_t( layout_.bindings.size() );
        if ( pools_.empty() || sets_in_pool_ >= kSetsPerPool ) {
            const vk::DescriptorPoolSize size{ .type = vk::DescriptorType::eStorageBuffer,
                                               .descriptorCount = std::max( 1u, per_set ) * kSetsPerPool };
            // eFreeDescriptorSet because the sets are held as RAII objects, which
            // free themselves individually when the program is destroyed. Without
            // the flag that free is a spec violation (the validation layer says so)
            // even though the pool is about to be destroyed anyway.
            pools_.emplace_back( context_.device(),
                                 vk::DescriptorPoolCreateInfo{ .flags = vk::DescriptorPoolCreateFlagBits::eFreeDescriptorSet,
                                                               .maxSets = kSetsPerPool,
                                                               .poolSizeCount = 1,
                                                               .pPoolSizes = &size } );
            sets_in_pool_ = 0;
        }

        const vk::DescriptorSetLayout raw_layout = *set_layout_;
        vk::raii::DescriptorSets allocated(
            context_.device(),
            vk::DescriptorSetAllocateInfo{ .descriptorPool = *pools_.back(), .descriptorSetCount = 1, .pSetLayouts = &raw_layout } );
        // The RAII object is kept, not released: a recorded plan may reference
        // this set for the lifetime of the program, so it must outlive the call.
        owned_sets_.push_back( std::move( allocated.front() ) );
        const vk::DescriptorSet set = *owned_sets_.back();
        sets_in_pool_++;

        // Write one descriptor per binding, resolving each address back to the
        // VkBuffer that owns it. The range runs to the end of the allocation
        // rather than count*elem_size: a CUDA pointer carries no length, so the
        // kernels index freely within their allocation and a tight range would
        // turn a legal access into a validation error.
        std::vector<vk::DescriptorBufferInfo> infos;
        std::vector<vk::WriteDescriptorSet> writes;
        infos.reserve( layout_.bindings.size() );
        writes.reserve( layout_.bindings.size() );
        for ( const VK::KernelBinding& b : layout_.bindings ) {
            const DSL::KernelArgList::NamedBuffer* nb = find( args, b.name );
            if ( !nb )
                throw std::runtime_error( "KernelRuntimeVulkan: kernel '" + entry_ + "' declares binding '" +
                                          b.name + "' but no buffer was supplied for it" );
            const auto address = static_cast<vk::DeviceAddress>( reinterpret_cast<std::uintptr_t>( nb->buffer.data ) );
            if ( address == 0 ) {
                // A binding the kernel declares but does not read: the matrix is
                // absent for this feature combination (a *_minus matrix outside
                // twin mode, say), and the code that would touch it is compiled
                // out by the baked flags. The set still has to be complete, so
                // bind the placeholder. See Context::placeholderBuffer().
                infos.push_back( vk::DescriptorBufferInfo{ .buffer = context_.placeholderBuffer(),
                                                           .offset = 0,
                                                           .range = VK_WHOLE_SIZE } );
            } else {
                const VK::BufferSlice slice =
                    VK::AllocationRegistry::instance().resolve( address, ( entry_ + " binding " + b.name ).c_str() );
                infos.push_back( vk::DescriptorBufferInfo{ .buffer = slice.buffer,
                                                           .offset = slice.offset,
                                                           .range = slice.remaining } );
            }
            writes.push_back( vk::WriteDescriptorSet{ .dstSet = set,
                                                      .dstBinding = b.binding,
                                                      .descriptorCount = 1,
                                                      .descriptorType = vk::DescriptorType::eStorageBuffer,
                                                      .pBufferInfo = &infos.back() } );
        }
        if ( !writes.empty() ) context_.device().updateDescriptorSets( writes, {} );

        sets_.emplace( key, set );
        return set;
    }

    static constexpr std::uint32_t kSetsPerPool = 64;

    VK::Context& context_;
    VK::KernelLayout layout_;
    std::string entry_;
    vk::raii::ShaderModule module_ = nullptr;
    vk::raii::DescriptorSetLayout set_layout_ = nullptr;
    vk::raii::PipelineLayout pipeline_layout_ = nullptr;
    vk::raii::Pipeline pipeline_ = nullptr;
    std::vector<vk::raii::DescriptorPool> pools_;
    std::vector<vk::raii::DescriptorSet> owned_sets_;
    std::uint32_t sets_in_pool_ = 0;
    std::map<std::uint64_t, vk::DescriptorSet> sets_;
};

} // namespace

std::vector<std::uint32_t> spirvWords( const void* data, std::size_t bytes, const std::string& name ) {
    if ( bytes == 0 || bytes % sizeof( std::uint32_t ) != 0 )
        throw std::runtime_error( "KernelRuntimeVulkan: '" + name + "' produced a SPIR-V module of invalid size " +
                                  std::to_string( bytes ) );
    std::vector<std::uint32_t> words( bytes / sizeof( std::uint32_t ) );
    std::memcpy( words.data(), data, bytes );
    return words;
}

// The SPIR-V module's own entry-point name, read from its OpEntryPoint.
//
// It is NOT the DSL kernel name: slangc renames the entry to "main" when it
// targets SPIR-V. Passing the DSL name to vkCreateComputePipelines fails with
// "entry point not found", and only the validation layer says so clearly — with
// layers off it is an opaque pipeline-creation failure. Reading the name out of
// the module is immune to that renaming policy changing.
std::string spirvEntryName( const std::vector<std::uint32_t>& words, const std::string& fallback ) {
    // Header is 5 words; then instructions: word0 = (wordCount << 16) | opcode.
    // OpEntryPoint (15) = [execution model][entry id][literal string...][interfaces].
    constexpr std::uint32_t kOpEntryPoint = 15;
    for ( std::size_t i = 5; i < words.size(); ) {
        const std::uint32_t count = words[i] >> 16;
        const std::uint32_t opcode = words[i] & 0xFFFFu;
        if ( count == 0 ) break;
        if ( opcode == kOpEntryPoint && i + 3 < words.size() ) {
            std::string name;
            for ( std::size_t w = i + 3; w < i + count && w < words.size(); ++w ) {
                const std::uint32_t packed = words[w];
                for ( int b = 0; b < 4; ++b ) {
                    const char c = char( ( packed >> ( 8 * b ) ) & 0xFFu );
                    if ( c == char( 0 ) ) return name;
                    name.push_back( c );
                }
            }
            return name.empty() ? fallback : name;
        }
        i += count;
    }
    return fallback;
}

std::unique_ptr<KernelProgram> makeVulkanProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                                                  const std::string& entry_name, const std::string& reflection_json ) {
    return std::make_unique<VulkanKernelProgram>( context, spirv, spirvEntryName( spirv, entry_name ),
                                                  VK::parseKernelLayout( reflection_json ) );
}

std::unique_ptr<KernelProgram> compileVulkanKernel( VK::Context& context, const DSL::DslKernel& meta,
                                                    const DSL::JitToolchain& tool ) {
    const DSL::SlangOutput slang = DSL::runSlang( meta, tool, DSL::SlangTarget::SpirV, /*want_reflection=*/true );
    return makeVulkanProgram( context, spirvWords( slang.spirv.data(), slang.spirv.size(), meta.entry_name ),
                              meta.entry_name, slang.reflection_json );
}

} // namespace PHOENIX
