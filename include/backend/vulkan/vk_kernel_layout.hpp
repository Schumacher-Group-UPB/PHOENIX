#pragma once

/**
 * @file vk_kernel_layout.hpp
 * @brief How one compiled DSL kernel's parameters map onto Vulkan bindings.
 *
 * The emitted Slang is shared verbatim with CUDA (there is no Vulkan skeleton),
 * so nothing in the source states where a parameter lands — slangc decides, and
 * the reflection JSON it emits alongside the SPIR-V is the authoritative answer.
 * This unit turns that JSON into the two things pipeline creation needs: the
 * descriptor bindings and the push-constant range.
 *
 * The mapping was established by decoding the emitted SPIR-V directly
 * (OpVariable storage classes + OpDecorate DescriptorSet/Binding), not from
 * documentation, because a wrong descriptor type is a silent GPU fault rather
 * than a compile error. What it showed, on the real kernel families:
 *
 *   * Every `StructuredBuffer<T>` / `RWStructuredBuffer<T>` parameter becomes a
 *     STORAGE buffer (`StorageBuffer` storage class, `Block`-decorated) in
 *     descriptor set 0. Not a uniform buffer — including the `Arguments` block,
 *     which is a struct of StructuredBuffers rather than a constant buffer.
 *   * The `Arguments` struct is FLATTENED: one binding per member vector type.
 *     The reflection reports the struct's own `descriptorTableSlot` index as the
 *     base and each field's index as a RELATIVE offset, so a field's absolute
 *     binding is base + field index (verified against the SPIR-V: `arguments`
 *     base 3, member `float32` +0, variable at binding 3).
 *   * A pointer parameter — `Ptr<Ptr<T>>`, i.e. the halo kernels' per-subgrid
 *     pointer array — is NOT a descriptor. Slang emits it into a PUSH CONSTANT
 *     block as an 8-byte physical-storage-buffer address (capability
 *     `PhysicalStorageBufferAddresses`, extension `SPV_KHR_physical_storage_buffer`).
 *     That is why VK::Context requires `bufferDeviceAddress`: without it these
 *     kernels cannot be given their subgrids at all.
 *
 * Binding NUMBERS come from the reflection, never from the order of
 * `DslKernel::params` — the two happen to agree today, and relying on that
 * would be a trap the moment slangc reorders anything.
 */

#include <cstdint>
#include <string>
#include <vector>

namespace PHOENIX::VK {

/**
 * @brief One storage-buffer descriptor the kernel expects. `name` is the parameter's
 * name, with `<struct>.<field>` for flattened Arguments members — it is what
 * the launch path matches its buffers against.
 */
struct KernelBinding {
    std::string name; ///< parameter name (or `<struct>.<field>` when flattened)
    std::uint32_t set = 0; ///< descriptor set index
    std::uint32_t binding = 0; ///< binding index within the set
};

/**
 * @brief One device address the kernel reads from its push-constant block.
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
     * @brief Convenience for pipeline creation / debugging.
     */
    bool hasPushConstants() const {
        return push_constant_size > 0;
    }
};

/**
 * @brief Parses slangc's `-reflection-json` output for a single compute entry point.
 * Throws std::runtime_error when the JSON is malformed or describes something
 * this mapping does not cover — an unhandled binding kind must fail loudly here
 * rather than silently produce a pipeline that binds nothing.
 */
KernelLayout parseKernelLayout( const std::string& reflection_json );

} // namespace PHOENIX::VK
