#pragma once

/**
 * @file vk_allocation_registry.hpp
 * @brief AllocationRegistry — the address -> VkBuffer lookup the Vulkan backend
 *        needs because Vulkan has two incompatible ways of naming device memory.
 *
 * PHOENIX's backend-neutral interfaces pass device memory around as a plain
 * `void*` (Compute::Device::FFT) or as a `DeviceAddress` (Buffer, the DSL
 * kernels). On CUDA both are the same 64-bit flat pointer. On Vulkan the value
 * is a VK_KHR_buffer_device_address: a shader can dereference it, but no
 * library that takes a `VkBuffer` handle — VkFFT, vkCmdCopyBuffer, any
 * descriptor write — can, and the Vulkan API offers NO way to go back from an
 * address to the buffer that owns it.
 *
 * So BufferVulkan records the mapping when it allocates its device side and
 * drops it when it frees it, and consumers resolve an incoming address here.
 * Lookup is by RANGE, not by exact match: a caller legitimately hands over an
 * address that points INTO an allocation (a matrix's per-subgrid or per-slot
 * offset), and it must resolve to that allocation plus the byte offset.
 *
 * Registration/lookup are mutex-guarded. Allocation happens lazily on first
 * use, which under the GUI means from a different thread than the solver's.
 *
 * This is a backend-local mechanism and deliberately NOT part of the neutral
 * Buffer interface: no other backend has the problem, and exposing it would
 * invite neutral code to depend on a Vulkan-only concept.
 */

#include <cstddef>
#include <cstdint>

#include "backend/vulkan/vk_common.hpp"

namespace PHOENIX::VK {

/**
 * @brief Where an address landed: the owning buffer and how far into it.
 */
struct BufferSlice {
    vk::Buffer buffer = nullptr; ///< the owning buffer handle
    vk::DeviceSize offset = 0; ///< bytes from the start of `buffer`
    vk::DeviceSize remaining = 0; ///< bytes from `offset` to the end of the allocation
};

/**
 * @brief Address -> owning VkBuffer range map; see the file comment.
 */
class AllocationRegistry {
   public:
    /**
     * @brief One registry per process. The alternative — one per VK::Context — would
     * have to be threaded through every interface that only carries an address,
     * which is exactly the plumbing this class exists to avoid. Addresses are
     * unique per device anyway, and PHOENIX creates a single context.
     */
    static AllocationRegistry& instance();

    /**
     * @brief Called by BufferVulkan when the device side is (de)allocated. Registering
     * a zero address or zero size is a no-op, so a failed allocation needs no
     * special case at the call site.
     */
    void add( vk::DeviceAddress base, vk::DeviceSize bytes, vk::Buffer buffer );
    /**
     * @brief Deregister the allocation registered at `base` (no-op when absent).
     */
    void remove( vk::DeviceAddress base );

    /**
     * @brief Resolves `address` to its allocation. Returns false when no registered
     * allocation contains it.
     */
    bool tryResolve( vk::DeviceAddress address, BufferSlice& out ) const;

    /**
     * @brief Same as tryResolve, but throws std::runtime_error naming the address and
     * `what` when it cannot be resolved. An unresolvable address means memory
     * reached a Vulkan consumer without going through BufferVulkan — a bug in
     * the caller, never something to paper over with a fallback, so this is
     * loud on purpose.
     */
    BufferSlice resolve( vk::DeviceAddress address, const char* what ) const;

    /**
     * @brief Live allocation count; for tests and diagnostics only.
     */
    std::size_t size() const;

   private:
    /**
     * @brief Singleton constructor.
     */
    AllocationRegistry() = default;
};

} // namespace PHOENIX::VK
