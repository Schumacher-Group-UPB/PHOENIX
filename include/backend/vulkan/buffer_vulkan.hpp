#pragma once

#include <string>

#include "backend/buffer.hpp"
#include "backend/vulkan/vk_common.hpp"

namespace PHOENIX::VK {
class Context;
}

namespace PHOENIX {

// Vulkan implementation of the backend-neutral Buffer. Owns one device-local
// VMA allocation and, on demand, one plain malloc'd host mirror — the same
// two-sided model as BufferCUDA, with the same lazy allocation and the same
// free-after-sync behaviour driven by the persistence flags.
//
// Transfers go through a per-call staging buffer and a blocking one-time
// submit. That is slower than cudaMemcpy, and acceptable for the bulk callers:
// Buffer's contract is "blocking, ordered with the backend's default submission
// context", and matrix host sync / file output / envelope upload are all off
// the hot path. Matrices cache the device address at allocation time, so the
// solver never dispatches a MATRIX through Buffer.
//
// Small buffers are the exception, and they ARE on the hot path: the solver's
// named runtime parameters (t / dt / t_max) and the temporal-envelope amplitude
// vectors are re-uploaded through Buffer::set() on EVERY step. Staging those
// cost a VkBuffer create+destroy and a full queue round trip per iteration, for
// twelve bytes. So an allocation at or below kMappedThreshold asks VMA for
// host-visible device-local memory (ReBAR) and keeps it permanently mapped;
// copyIn is then a memcpy plus a flush, with no submit and no allocation.
// eHostAccessAllowTransferInstead keeps that request advisory: when no such
// memory type exists, VMA hands back ordinary device-local memory and the
// staging path below is used unchanged.
//
// ORDERING INVARIANT for the mapped path: a memcpy into or out of mapped memory
// carries no synchronization, so the caller must not write while the GPU may
// still be reading, nor read while the GPU may still be writing.
// DispatcherVulkan::replayPlan() blocks on the plan's fence before returning, so
// by the time a step's host-side parameter updates or readbacks run the previous
// plan has retired. The staged transfer paths are additionally ordered through
// oneTimeSubmit(); the mapped copyOut() readback of a plan-written buffer is the
// caller's responsibility (the dispatcher retires the plan first).
class BufferVulkan final : public BufferBase {
   public:
    BufferVulkan( VK::Context& context, size_t bytes, BufferPersistence flags, const std::string& name );
    ~BufferVulkan() override;

    BufferVulkan( const BufferVulkan& ) = delete;
    BufferVulkan& operator=( const BufferVulkan& ) = delete;

    // Always nullptr. Vulkan has no host-dereferenceable device pointer: a
    // VkBuffer is a handle, and its contents are only reachable from a shader
    // or through a transfer command. Neutral code that needs to NAME the
    // allocation to a kernel uses deviceAddress() instead, which is exactly why
    // that verb exists on the Buffer interface.
    void* devicePtr() override { return nullptr; }

    // The real VK_KHR_buffer_device_address of the allocation; allocates the
    // device side on demand. The address is also published to
    // VK::AllocationRegistry, which is how a consumer that needs the VkBuffer
    // handle (VkFFT, descriptor writes, vkCmdCopyBuffer) gets back from an
    // address to the allocation — Vulkan itself offers no such lookup.
    DeviceAddress deviceAddress() override;

    // hostPtr(), get(), set(), freeHost(), persistentHost/Device() and
    // sizeBytes() come from BufferBase.

    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    void zeroDevice() override;

    void freeDevice() override;

    // The underlying handle, for the descriptor/barrier work the dispatcher
    // will do. Null until the device side is allocated.
    vk::Buffer handle() const { return device_; }

    // True when the device allocation landed in host-visible memory and is
    // permanently mapped, so copyIn/copyOut are a memcpy rather than a staged
    // submit. Informational for callers; the transfer verbs take the right path
    // on their own.
    bool hostMapped() const { return mapped_ != nullptr; }

   protected:
    // Note: not ensureDevice() — this only reports, it never allocates.
    // vk::Buffer's operator bool is explicit, hence the cast.
    bool deviceAllocated() const override { return static_cast<bool>( device_ ); }

   private:
    // Allocations at or below this size ask for host-visible device-local
    // memory. Sized to cover the per-step parameter and oscillation vectors
    // (tens of bytes to a few KB) while never catching a matrix, so the total
    // claim on a small BAR stays negligible even with many such buffers.
    static constexpr size_t kMappedThreshold = 64 * 1024;

    // Allocates the device side if it is not there yet; returns false only when
    // the buffer is empty (bytes_ == 0). An allocation failure aborts the run
    // through PHOENIX::fatal rather than returning a half-built buffer.
    bool ensureDevice();

    VK::Context& context_;

    vk::Buffer device_ = nullptr;
    vma::Allocation allocation_ = nullptr;

    // Persistent mapping of the device allocation, or nullptr when the
    // allocation is not host-visible (the staging path). Owned by VMA and
    // released with the allocation, so there is nothing to unmap.
    void* mapped_ = nullptr;

    // Cached at allocation time. It is also the registry key, so freeDevice()
    // can deregister without querying a handle it is about to destroy.
    vk::DeviceAddress address_ = 0;
};

} // namespace PHOENIX
