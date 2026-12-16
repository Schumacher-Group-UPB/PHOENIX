/**
 * @file vk_kernel_program.cpp
 * @brief Builds a launchable pipeline from SPIR-V and dispatches it into a recorded plan.
 */

#include "backend/vulkan/vk_kernel_program.hpp"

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

/**
 * @brief A compiled SPIR-V kernel: module, layouts, pipeline and its descriptor sets.
 * Descriptor sets are cached per binding set rather than rebuilt per launch. The
 * dispatcher records its plan once and replays it every step, so a set bound during
 * recording must still describe the same buffers at replay time; rewriting one in place
 * would silently repoint an already-recorded dispatch. The base runtime already caches
 * one KernelArgList per (kernel, bindings, subgrid), so keying on the resolved addresses
 * yields exactly one set per distinct launch.
 */
class VulkanKernelProgram final : public KernelProgram {
   public:
    /**
     * @brief Creates the shader module, descriptor and pipeline layouts, and the pipeline.
     * One descriptor set layout, set 0, every binding a storage buffer: slangc emits
     * `StorageBuffer`/`Block` for every StructuredBuffer parameter, the flattened
     * Arguments members included. The push-constant range covers the whole reflected
     * block and exists only when the kernel declares one.
     * @param[in,out] context [VK::Context&] Context the pipeline is created in; must outlive the program.
     * @param[in] spirv [const std::vector<std::uint32_t>&] SPIR-V module words.
     * @param[in] entry [const std::string&] Entry-point name inside the module.
     * @param[in] layout [VK::KernelLayout] Reflected bindings and push constants.
     */
    VulkanKernelProgram( VK::Context& context, const std::vector<std::uint32_t>& spirv,
                         const std::string& entry, VK::KernelLayout layout )
        : context_( context ), layout_( std::move( layout ) ), entry_( entry ) {
        const vk::Device device = *context_.device();

        module_ = vk::raii::ShaderModule(
            context_.device(), vk::ShaderModuleCreateInfo{ .codeSize = spirv.size() * sizeof( std::uint32_t ),
                                                           .pCode = spirv.data() } );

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

    /**
     * @brief Binds the pipeline and descriptors and dispatches @p shape.
     * Recording into the plan inserts a compute-to-compute barrier before every
     * dispatch, making the plan a strictly serial chain. Vulkan orders nothing between
     * dispatches in one command buffer, and the CUDA plan is captured on a single
     * stream, so without the barrier the RK stages race and the physics is subtly
     * wrong. The push-constant payload is one device address per pointer parameter at
     * the offset the reflection reported; a null binding is an error here.
     * @param[in] shape [const LaunchShape&] Grid and block dimensions; the grid is dispatched in workgroups.
     * @param[in,out] args [DSL::KernelArgList&] Named device buffers supplying every reflected binding and push constant.
     * @param[in] stream [StreamHandle] Raw VkCommandBuffer of the plan being recorded, or null for the
     *        immediate path.
     * @throws std::runtime_error when a declared binding or push constant has no supplied buffer, or a push constant is not a device address that fits the block.
     */
    void launch( const LaunchShape& shape, DSL::KernelArgList& args, StreamHandle stream ) override {
        const vk::DescriptorSet set = setFor( args );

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

        context_.oneTimeSubmit( [&]( const vk::raii::CommandBuffer& cmd ) { record( *cmd ); } );
    }

   private:
    /**
     * @brief FNV-1a hash of the resolved addresses and byte counts of @p args.
     * @param[in] args [const DSL::KernelArgList&] Arguments whose addresses and sizes are hashed.
     * @return [std::uint64_t] Hash used as the descriptor-set cache key.
     */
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

    /**
     * @brief Finds the named buffer in @p args, or null.
     * @param[in] args [const DSL::KernelArgList&] Arguments to search.
     * @param[in] name [const std::string&] Binding name.
     * @return [const DSL::KernelArgList::NamedBuffer*] Matching entry, or nullptr.
     */
    static const DSL::KernelArgList::NamedBuffer* find( const DSL::KernelArgList& args, const std::string& name ) {
        for ( const auto& nb : args.named() )
            if ( nb.name == name ) return &nb;
        return nullptr;
    }

    /**
     * @brief Returns the descriptor set for @p args, allocating and writing it on first use.
     * Pools grow by adding another pool when a set cannot be allocated, and individual
     * sets are never freed: they live as long as the program because a recorded plan may
     * still reference them, which is also why the RAII objects are kept instead of
     * released. `eFreeDescriptorSet` is required so their individual destruction is not
     * a spec violation. Each descriptor's range runs to the end of its allocation rather
     * than count times element size, because a CUDA pointer carries no length and the
     * kernels index freely; a tight range would turn a legal access into a validation
     * error. A declared binding whose address is null is pointed at the context's
     * placeholder buffer: the matrix is absent for that feature combination and the
     * code that would touch it is compiled out, but the set still has to be complete.
     * @param[in] args [const DSL::KernelArgList&] Arguments whose buffers fill the descriptors; hashed to look up a cached set.
     * @throws std::runtime_error when a declared binding has no supplied buffer.
     * @return [vk::DescriptorSet] Descriptor set with every binding written.
     */
    vk::DescriptorSet setFor( const DSL::KernelArgList& args ) {
        const std::uint64_t key = bindingHash( args );
        const auto it = sets_.find( key );
        if ( it != sets_.end() ) return it->second;

        const std::uint32_t per_set = std::uint32_t( layout_.bindings.size() );
        if ( pools_.empty() || sets_in_pool_ >= kSetsPerPool ) {
            const vk::DescriptorPoolSize size{ .type = vk::DescriptorType::eStorageBuffer,
                                               .descriptorCount = std::max( 1u, per_set ) * kSetsPerPool };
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
        owned_sets_.push_back( std::move( allocated.front() ) );
        const vk::DescriptorSet set = *owned_sets_.back();
        sets_in_pool_++;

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

    static constexpr std::uint32_t kSetsPerPool = 64; ///< descriptor sets per pool before another is added

    VK::Context& context_; ///< Context that owns the device.
    VK::KernelLayout layout_; ///< Reflected bindings and push constants.
    std::string entry_; ///< Entry-point name inside the module.
    vk::raii::ShaderModule module_ = nullptr; ///< Shader module created from the SPIR-V.
    vk::raii::DescriptorSetLayout set_layout_ = nullptr; ///< Layout of descriptor set 0.
    vk::raii::PipelineLayout pipeline_layout_ = nullptr; ///< Pipeline layout: set 0 plus the push-constant range.
    vk::raii::Pipeline pipeline_ = nullptr; ///< The compute pipeline.
    std::vector<vk::raii::DescriptorPool> pools_; ///< Descriptor pools; another is appended when the current one is full.
    std::vector<vk::raii::DescriptorSet> owned_sets_; ///< Allocated descriptor sets, kept alive with the program.
    std::uint32_t sets_in_pool_ = 0; ///< Sets allocated from the newest pool.
    std::map<std::uint64_t, vk::DescriptorSet> sets_; ///< Descriptor sets keyed by binding hash.
};

}

std::vector<std::uint32_t> spirvWords( const void* data, std::size_t bytes, const std::string& name ) {
    if ( bytes == 0 || bytes % sizeof( std::uint32_t ) != 0 )
        throw std::runtime_error( "KernelRuntimeVulkan: '" + name + "' produced a SPIR-V module of invalid size " +
                                  std::to_string( bytes ) );
    std::vector<std::uint32_t> words( bytes / sizeof( std::uint32_t ) );
    std::memcpy( words.data(), data, bytes );
    return words;
}

/**
 * @brief Reads the module's own entry-point name from its `OpEntryPoint`.
 * The name is not the DSL kernel name: slangc renames the entry to `main` for SPIR-V,
 * and passing the DSL name to pipeline creation fails with "entry point not found" that
 * only the validation layer explains. Reading the name from the module survives a change
 * of that renaming policy.
 * @param[in] words [const std::vector<std::uint32_t>&] SPIR-V module words.
 * @param[in] fallback [const std::string&] Name returned when the module declares none.
 * @return [std::string] The declared name, or @p fallback when none is readable.
 */
std::string spirvEntryName( const std::vector<std::uint32_t>& words, const std::string& fallback ) {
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
    const DSL::SlangOutput slang = DSL::runSlang( meta, tool, DSL::SlangTarget::SpirV, true );
    return makeVulkanProgram( context, spirvWords( slang.spirv.data(), slang.spirv.size(), meta.entry_name ),
                              meta.entry_name, slang.reflection_json );
}

}
