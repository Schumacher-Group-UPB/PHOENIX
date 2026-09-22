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
 * @brief Vulkan Buffer: one device-local VMA allocation plus an on-demand host
 *        mirror.
 *
 * The same two-sided model as BufferCUDA, with the same lazy allocation and the
 * same free-after-sync behaviour driven by the persistence flags.
 *
 * Transfers go through a per-call staging buffer and a blocking one-time
 * submit. That is slower than cudaMemcpy, and acceptable for the bulk callers:
 * Buffer's contract is "blocking, ordered with the backend's default submission
 * context", and matrix host sync / file output / envelope upload are all off
 * the hot path. Matrices cache the device address at allocation time, so the
 * solver never dispatches a MATRIX through Buffer.
 *
 * Small buffers are the exception, and they ARE on the hot path: the solver's
 * named runtime parameters (t / dt / t_max) and the temporal-envelope amplitude
 * vectors are re-uploaded through Buffer::set() on EVERY step. Staging those
 * cost a VkBuffer create+destroy and a full queue round trip per iteration, for
 * twelve bytes. So an allocation at or below kMappedThreshold asks VMA for
 * host-visible device-local memory (ReBAR) and keeps it permanently mapped;
 * copyIn is then a memcpy plus a flush, with no submit and no allocation.
 * eHostAccessAllowTransferInstead keeps that request advisory: when no such
 * memory type exists, VMA hands back ordinary device-local memory and the
 * staging path below is used unchanged.
 *
 * ORDERING INVARIANT for the mapped path: a memcpy into or out of mapped memory
 * carries no synchronization, so the caller must not write while the GPU may
 * still be reading, nor read while the GPU may still be writing.
 * DispatcherVulkan::replayPlan() blocks on the plan's fence before returning, so
 * by the time a step's host-side parameter updates or readbacks run the previous
 * plan has retired. The staged transfer paths are additionally ordered through
 * oneTimeSubmit(); the mapped copyOut() readback of a plan-written buffer is the
 * caller's responsibility (the dispatcher retires the plan first).
 */
class BufferVulkan final : public BufferBase {
   public:
    /**
     * @brief Construct a Vulkan buffer.
     * @param context  the context the allocation belongs to.
     * @param bytes    size of the device region in bytes.
     * @param flags    persistence protocol; at least one side must be persistent.
     * @param name     diagnostic/memory-accounting label.
     */
    BufferVulkan( VK::Context& context, size_t bytes, BufferPersistence flags, const std::string& name );
    /**
     * @brief Virtual destructor; frees both allocations.
     */
    ~BufferVulkan() override;

    /**
     * @brief Non-copyable: owns a device allocation.
     */
    BufferVulkan( const BufferVulkan& ) = delete;
    /**
     * @brief Non-copyable: owns a device allocation.
     */
    BufferVulkan& operator=( const BufferVulkan& ) = delete;

    /**
     * @brief Always nullptr. Vulkan has no host-dereferenceable device pointer: a
     * VkBuffer is a handle, and its contents are only reachable from a shader
     * or through a transfer command. Neutral code that needs to NAME the
     * allocation to a kernel uses deviceAddress() instead, which is exactly why
     * that verb exists on the Buffer interface.
     */
    void* devicePtr() override { return nullptr; }

    /**
     * @brief The real VK_KHR_buffer_device_address of the allocation; allocates the
     * device side on demand. The address is also published to
     * VK::AllocationRegistry, which is how a consumer that needs the VkBuffer
     * handle (VkFFT, descriptor writes, vkCmdCopyBuffer) gets back from an
     * address to the allocation — Vulkan itself offers no such lookup.
     */
    DeviceAddress deviceAddress() override;

    // hostPtr(), get(), set(), freeHost(), persistentHost/Device() and
    // sizeBytes() come from BufferBase.

    /**
     * @brief host -> device copy of a byte range (staged submit, or memcpy when mapped).
     */
    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    /**
     * @brief device -> host copy of a byte range (staged submit, or memcpy when mapped).
     */
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    /**
     * @brief Zero the whole device side (no-op when it is not allocated).
     */
    void zeroDevice() override;

    /**
     * @brief Release the device allocation and deregister it.
     */
    void freeDevice() override;

    /**
     * @brief The underlying handle, for the descriptor/barrier work the dispatcher
     * will do. Null until the device side is allocated.
     */
    vk::Buffer handle() const { return device_; }

    /**
     * @brief True when the device allocation landed in host-visible memory and is
     * permanently mapped, so copyIn/copyOut are a memcpy rather than a staged
     * submit. Informational for callers; the transfer verbs take the right path
     * on their own.
     */
    bool hostMapped() const { return mapped_ != nullptr; }

   protected:
    /**
     * @brief Whether the device side is currently allocated. This only reports and
     * never allocates (unlike ensureDevice()). vk::Buffer's operator bool is
     * explicit, hence the cast.
     */
    bool deviceAllocated() const override { return static_cast<bool>( device_ ); }

   private:
    /**
     * @brief Allocations at or below this size ask for host-visible device-local
     * memory. Sized to cover the per-step parameter and oscillation vectors
     * (tens of bytes to a few KB) while never catching a matrix, so the total
     * claim on a small BAR stays negligible even with many such buffers.
     */
    static constexpr size_t kMappedThreshold = 64 * 1024;

    /**
     * @brief Allocates the device side if it is not there yet; returns false only when
     * the buffer is empty (bytes_ == 0). An allocation failure aborts the run
     * through PHOENIX::fatal rather than returning a half-built buffer.
     */
    bool ensureDevice();

    VK::Context& context_; ///< the context the allocation belongs to

    vk::Buffer device_ = nullptr; ///< the VMA buffer handle
    vma::Allocation allocation_ = nullptr; ///< the VMA allocation backing device_

    /**
     * @brief Persistent mapping of the device allocation, or nullptr when the
     * allocation is not host-visible (the staging path). Owned by VMA and
     * released with the allocation, so there is nothing to unmap.
     */
    void* mapped_ = nullptr;

    /**
     * @brief Cached at allocation time. It is also the registry key, so freeDevice()
     * can deregister without querying a handle it is about to destroy.
     */
    vk::DeviceAddress address_ = 0;
};

} // namespace PHOENIX
