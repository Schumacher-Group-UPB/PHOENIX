#pragma once

/**
 * @file buffer.hpp
 * @brief Backend-agnostic device/host memory handle and its persistence model.
 */

#include <cstddef>
#include <string>

#include "backend/launch_types.hpp"

namespace PHOENIX {

/**
 * @brief Persistence flags controlling which side of a buffer survives a sync.
 * @note `PersistentDevice` frees the host side after get(), `PersistentHost` frees the
 * device side after set(). At least one flag must be set, which the buffer factory enforces.
 */
enum class BufferPersistence : int {
    PersistentDevice   = 1,  ///< keep the device side; free the host side after a device->host sync
    PersistentHost     = 2,  ///< keep the host side; free the device side after a host->device sync
    PersistentBoth     = 3,  ///< keep both sides across syncs
};

/**
 * @brief Backend-agnostic memory handle: one contiguous device region plus an optional
 * host side.
 * @note Matrices built on Buffers cache raw device pointers at allocation time, so the
 * solver hot path never dispatches through Buffer.
 */
class Buffer {
   public:
    /**
     * @brief Virtual destructor; frees whichever side the persistence flags retain.
     */
    virtual ~Buffer() = default;

    /**
     * @brief Raw device pointer, or nullptr when the device side is not allocated yet.
     * @return [void*] Device pointer, or nullptr when not allocated.
     * @note CUDA-shaped: a backend without a flat address space has no meaningful answer
     * here, and neutral code uses deviceAddress() to name the allocation to a kernel.
     */
    virtual void* devicePtr() = 0;

    /**
     * @brief The allocation's device address, allocating the device side on demand.
     * @return [DeviceAddress] Device address usable in kernel argument lists.
     * @note The CUDA pointer value on CUDA, the VK_KHR_buffer_device_address on Vulkan;
     * this is what kernel argument lists carry.
     */
    virtual DeviceAddress deviceAddress() = 0;

    /**
     * @brief Raw host pointer; lazily allocates the host side on first access.
     * @return [void*] Host pointer to the buffer's host side.
     */
    virtual void* hostPtr() = 0;

    /**
     * @brief device -> host copy. The host side is (re)allocated on demand, then freed
     * unless persistentHost.
     */
    virtual void get() = 0;
    /**
     * @brief host -> device copy. The device side is (re)allocated on demand, then freed
     * unless persistentDevice.
     */
    virtual void set() = 0;

    /**
     * @brief Whether the host side survives a device->host sync.
     * @return [bool] true when device->host syncs leave the host copy valid.
     */
    virtual bool persistentHost() const = 0;
    /**
     * @brief Whether the device side survives a host->device sync.
     * @return [bool] true when host->device syncs leave the device copy valid.
     */
    virtual bool persistentDevice() const = 0;

    /**
     * @brief Size of the buffer in bytes (the full region, device and host alike).
     * @return [size_t] Size in bytes.
     */
    virtual size_t sizeBytes() const = 0;

    /**
     * @brief Partial host -> device transfer on the device side, bypassing the host allocation.
     * @param[in] offset [size_t] Byte offset into the device side.
     * @param[in] bytes [size_t] Number of bytes to copy.
     * @param[in] src [const void*] Host source; must hold at least @p bytes.
     * @note Blocking, and ordered with the backend's default submission context.
     */
    virtual void copyIn( size_t offset, size_t bytes, const void* src ) = 0;
    /**
     * @brief device -> host partial transfer; same contract as copyIn.
     * @param[in] offset [size_t] Byte offset into the device side.
     * @param[in] bytes [size_t] Number of bytes to copy.
     * @param[in,out] dst [void*] Host destination; must hold at least @p bytes.
     */
    virtual void copyOut( size_t offset, size_t bytes, void* dst ) = 0;

    /**
     * @brief Zeroes the whole device side (no-op when it is not allocated).
     */
    virtual void zeroDevice() = 0;

    /**
     * @brief Releases the device allocation (no-op when it is not allocated).
     */
    virtual void freeDevice() = 0;
    /**
     * @brief Releases the host allocation (no-op when it is not allocated).
     */
    virtual void freeHost() = 0;
};

/**
 * @brief Backend-neutral half of a Buffer: host mirror, persistence flags and whole-buffer syncs.
 * @note A backend Buffer derives from this and supplies only devicePtr/deviceAddress,
 * copyIn/copyOut, zeroDevice, freeDevice and deviceAllocated(), so the persistence contract
 * exists once and cannot drift between backends.
 */
class BufferBase : public Buffer {
   public:
    /**
     * @brief Constructs the neutral half of a buffer of @p bytes with @p flags and @p name.
     * Rejects a buffer that is transient on both sides, since it would have no home for its
     * contents. That is a programming error, so it aborts rather than handing back a handle
     * that cannot hold data.
     * @param[in] bytes [size_t] Size of the buffer in bytes.
     * @param[in] flags [BufferPersistence] Which sides (host, device) keep their contents across syncs.
     * @param[in] name [const std::string&] Label used in diagnostics.
     */
    BufferBase( size_t bytes, BufferPersistence flags, const std::string& name );

    /**
     * @brief Raw host pointer; lazily allocates the host side on first access.
     * @return [void*] nullptr for a zero-byte buffer, otherwise a region of sizeBytes().
     */
    void* hostPtr() final;
    /**
     * @brief Releases the host allocation (no-op when it is not allocated).
     */
    void freeHost() final;

    /**
     * @brief device -> host copy, honouring the persistence flags.
     * copyOut is blocking, so the host mirror may be freed as soon as this returns.
     */
    void get() final;
    /**
     * @brief host -> device copy, honouring the persistence flags.
     * copyIn allocates the device side on demand, which is what makes set() usable on a buffer
     * whose device side was released by a previous get().
     */
    void set() final;

    /**
     * @brief Whether the host side survives a device->host sync.
     * @return [bool] true when device->host syncs leave the host copy valid.
     */
    bool persistentHost() const final {
        return ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth );
    }
    /**
     * @brief Whether the device side survives a host->device sync.
     * @return [bool] true when host->device syncs leave the device copy valid.
     */
    bool persistentDevice() const final {
        return ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth );
    }

    /**
     * @brief Size of the buffer in bytes (the full region, device and host alike).
     * @return [size_t] Size in bytes.
     */
    size_t sizeBytes() const final {
        return bytes_;
    }

   protected:
    /**
     * @brief Whether the device side is allocated right now, without allocating it.
     * @return [bool] true when the device side already exists.
     * @note get() and copyOut must not allocate a device side just to read from it; the
     * backends answer this from different members.
     */
    virtual bool deviceAllocated() const = 0;

    void* host_ = nullptr; ///< host mirror, allocated on demand
    size_t bytes_ = 0; ///< region size in bytes
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth; ///< which side survives a sync
    std::string name_; ///< diagnostic/memory-accounting label
};

}
