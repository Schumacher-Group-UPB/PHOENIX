#pragma once

/**
 * @file vk_allocation_registry.hpp
 * @brief Address to VkBuffer lookup, needed because Vulkan cannot get from a device address back
 *        to the buffer that owns it.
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
 * @brief Address to owning VkBuffer range map.
 * @note Lookup is by range, since a caller may hand over an address that points into an
 * allocation and must get back that allocation plus a byte offset. Registration and lookup are
 * mutex-guarded, as allocation is lazy and under the GUI runs off the solver thread. Backend
 * local by design: no other backend has the problem.
 */
class AllocationRegistry {
   public:
    /**
     * @brief One registry per process.
     * @return [AllocationRegistry&] TODO
     * @note Addresses are unique per device and PHOENIX creates a single context, so a per-context
     * registry would only add plumbing through interfaces that carry an address alone.
     */
    static AllocationRegistry& instance();

    /**
     * @brief Registers an allocation; a zero address or size is a no-op.
     * @param[in] base [vk::DeviceAddress] TODO
     * @param[in] bytes [vk::DeviceSize] TODO
     * @param[in] buffer [vk::Buffer] TODO
     */
    void add( vk::DeviceAddress base, vk::DeviceSize bytes, vk::Buffer buffer );
    /**
     * @brief Deregisters the allocation at @p base; a no-op when absent.
     * @param[in] base [vk::DeviceAddress] TODO
     */
    void remove( vk::DeviceAddress base );

    /**
     * @brief Resolves @p address to its allocation; false when none contains it.
     * @param[in] address [vk::DeviceAddress] Device address, which may point into the allocation.
     * @param[in,out] out [BufferSlice&] Receives the owning buffer, the byte offset and the bytes remaining.
     * @return [bool] TODO
     */
    bool tryResolve( vk::DeviceAddress address, BufferSlice& out ) const;

    /**
     * @brief Resolves @p address or throws naming it and @p what.
     * @param[in] address [vk::DeviceAddress] TODO
     * @param[in] what [const char*] TODO
     * @throws std::runtime_error TODO
     * @return [BufferSlice] TODO
     */
    BufferSlice resolve( vk::DeviceAddress address, const char* what ) const;

    /**
     * @brief Live allocation count; for tests and diagnostics only.
     * @return [std::size_t] TODO
     */
    std::size_t size() const;

   private:
    /**
     * @brief Singleton constructor.
     */
    AllocationRegistry() = default;
};

}
