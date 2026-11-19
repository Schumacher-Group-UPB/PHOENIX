#pragma once

/**
 * @file vk_kernel_layout.hpp
 * @brief How one compiled DSL kernel's parameters map onto Vulkan bindings.
 */

#include <cstdint>
#include <string>
#include <vector>

namespace PHOENIX::VK {

/**
 * @brief One storage-buffer descriptor the kernel expects.
 * @note Every StructuredBuffer parameter, the flattened Arguments members included, becomes a
 * STORAGE buffer in set 0, never a uniform buffer. @p name is `<struct>.<field>` for a flattened
 * member, which is what the launch path matches its buffers against.
 */
struct KernelBinding {
    std::string name; ///< parameter name (or `<struct>.<field>` when flattened)
    std::uint32_t set = 0; ///< descriptor set index
    std::uint32_t binding = 0; ///< binding index within the set
};

/**
 * @brief One device address the kernel reads from its push-constant block.
 * @note This is where a Ptr<Ptr<T>> parameter lands: an 8-byte physical-storage-buffer address,
 * which is why VK::Context requires bufferDeviceAddress.
 */
struct KernelPushConstant {
    std::string name; ///< the parameter's name
    std::uint32_t offset = 0; ///< byte offset within the push-constant block
    std::uint32_t size = 0; ///< 8 for a pointer
};

/**
 * @brief Full binding layout of one kernel, derived from slangc reflection.
 */
struct KernelLayout {
    std::vector<KernelBinding> bindings;          ///< sorted by (set, binding)
    std::vector<KernelPushConstant> push_constants; ///< device addresses in the push-constant block
    std::uint32_t push_constant_size = 0;         ///< 0 = no push-constant range

    /**
     * @brief Whether the kernel has a push-constant range.
     * @return [bool] true when the push-constant size is non-zero.
     */
    bool hasPushConstants() const {
        return push_constant_size > 0;
    }
};

/**
 * @brief Parses slangc's `-reflection-json` output for a single compute entry point.
 * Bindings are sorted by (set, binding) before the duplicate check, so a repeated
 * pair is reported rather than silently overwritten at bind time.
 * @param[in] reflection_json [const std::string&] slangc reflection JSON text.
 * @throws std::runtime_error when the JSON is malformed or describes a binding kind this mapping
 * does not cover; failing loudly beats a pipeline that silently binds nothing.
 * @return [KernelLayout] Bindings and push-constant range of the entry point.
 * @note Binding numbers come from the reflection, never from DslKernel::params order.
 */
KernelLayout parseKernelLayout( const std::string& reflection_json );

}
