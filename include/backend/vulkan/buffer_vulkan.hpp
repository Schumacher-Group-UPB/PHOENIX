#pragma once

#include <string>

#include "backend/buffer.hpp"
#include "backend/vulkan/vk_common.hpp"

namespace PHOENIX::VK {
class Context;
}

/**
 * @file buffer_vulkan.hpp
 * @brief Vulkan implementation of the backend-neutral Buffer.
 */

namespace PHOENIX {

/**
 * @brief Vulkan Buffer: one device-local VMA allocation plus an on-demand host mirror.
 * VMA owns the allocation and its mapping, released with the handle. Allocations at or below
 * kMappedThreshold request host-visible device-local memory and stay permanently mapped, so
 * copyIn is a memcpy plus flush; larger ones stage through a per-call buffer and blocking submit.
 * A mapped copy carries no synchronisation of its own: the caller must not touch it while the GPU
 * may still be reading or writing, and replayPlan() retires the plan before returning.
 */
class BufferVulkan final : public BufferBase {
   public:
    /**
     * @brief Constructs the buffer; at least one persistence side must be set.
     * @param[in,out] context [VK::Context&] Context that owns the device and allocator; must outlive the buffer.
     * @param[in] bytes [size_t] Size of the buffer in bytes.
     * @param[in] flags [BufferPersistence] Which sides (host, device) keep their contents across syncs.
     * @param[in] name [const std::string&] Label used in diagnostics.
     */
    BufferVulkan( VK::Context& context, size_t bytes, BufferPersistence flags, const std::string& name );
    /**
     * @brief Releases the device allocation and the host mirror.
     * Teardown must not throw, because a destructor unwinding into an active exception
     * terminates; allocation failures are already reported through fatal() in
     * ensureDevice(), so destroy failures are swallowed here.
     */
    ~BufferVulkan() override;

    /**
     * @brief Non-copyable: owns a device allocation.
     */
    BufferVulkan( const BufferVulkan& ) = delete;
    /**
     * @brief Non-copyable: owns a device allocation.
     * @return [BufferVulkan&] Never returns; the operator is deleted.
     */
    BufferVulkan& operator=( const BufferVulkan& ) = delete;

    /**
     * @brief Always nullptr: a VkBuffer is a handle, not a host-dereferenceable pointer.
     * @return [void*] nullptr.
     */
    void* devicePtr() override { return nullptr; }

    /**
     * @brief The allocation's device address, allocating the device side on demand.
     * @return [DeviceAddress] Buffer device address.
     * @note The address is published to VK::AllocationRegistry, the only way back from an address
     * to the VkBuffer handle.
     */
    DeviceAddress deviceAddress() override;

    /**
     * @brief Host-to-device copy of a byte range: staged submit, or memcpy when mapped.
     * A mapped allocation is written through the persistent pointer and flushed, which is
     * cheap enough for the per-step parameter uploads but carries no synchronisation: the
     * caller must not overlap it with GPU work on the same range. Unmapped allocations
     * stage through one buffer and a blocking one-time submit.
     * @param[in] offset [size_t] Byte offset into the device side.
     * @param[in] bytes [size_t] Number of bytes to copy.
     * @param[in] src [const void*] Host source holding at least @p bytes.
     */
    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    /**
     * @brief Device-to-host copy of a byte range: staged submit, or memcpy when mapped.
     * A mapped allocation is invalidated and read through the persistent pointer; the
     * memory was requested host-visible but may be uncached, so the read is not fast. A
     * mapped read does not retire GPU work the way the staged submit does, so the caller
     * must have already retired whatever produced the data.
     * @param[in] offset [size_t] Byte offset into the device side.
     * @param[in] bytes [size_t] Number of bytes to copy.
     * @param[in,out] dst [void*] Host destination for at least @p bytes.
     */
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    /**
     * @brief Zeros the whole device side; a no-op when it is not allocated.
     */
    void zeroDevice() override;

    /**
     * @brief Waits for the device to idle, deregisters the address and frees the allocation.
     * The address is deregistered before the buffer is destroyed: afterwards the range may
     * be handed out again, and a stale entry would resolve to a dead handle. The destroy
     * also releases the mapping VMA owns, so the cached pointer must not outlive it.
     */
    void freeDevice() override;

    /**
     * @brief The allocation's VkBuffer handle; null until the device side is allocated.
     * @return [vk::Buffer] Buffer handle, or a null handle.
     */
    vk::Buffer handle() const { return device_; }

    /**
     * @brief True when the allocation is host-visible and permanently mapped.
     * @return [bool] true when a persistent host mapping exists.
     */
    bool hostMapped() const { return mapped_ != nullptr; }

   protected:
    /**
     * @brief Whether the device side is allocated; reports only and never allocates.
     * @return [bool] true once the device side exists.
     */
    bool deviceAllocated() const override { return static_cast<bool>( device_ ); }

   private:
    static constexpr size_t kMappedThreshold = 64 * 1024; ///< Allocation size at or below which host-visible device-local memory is requested.

    /**
     * @brief Allocates the device side if absent and publishes its device address.
     * `eShaderDeviceAddress` is what makes deviceAddress() legal and the two transfer bits
     * what make the copy paths legal, so all four usages are unconditional. The request is
     * advisory for small buffers: `eHostAccessAllowTransferInstead` lets VMA hand back
     * plain device-local memory with no mapping, which is why the returned pMappedData is
     * checked against the real memory properties before it is trusted. The address is
     * registered as soon as the allocation exists, because Vulkan cannot map an address
     * back to its buffer.
     * @return [bool] false only when the buffer is empty; an allocation failure aborts the run.
     */
    bool ensureDevice();

    VK::Context& context_; ///< the context the allocation belongs to

    vk::Buffer device_ = nullptr; ///< the VMA buffer handle
    vma::Allocation allocation_ = nullptr; ///< the VMA allocation backing device_

    void* mapped_ = nullptr; ///< persistent VMA mapping, or null on the staging path

    vk::DeviceAddress address_ = 0; ///< cached allocation address, also the registry key
};

}
