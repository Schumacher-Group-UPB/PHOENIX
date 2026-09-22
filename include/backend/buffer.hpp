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
 *
 * A buffer may be transient on either side:
 *   - `persistent_device == false`: the device allocation is freed after a
 *     host->device sync (set()).
 *   - `persistent_host == false`: the host allocation is freed after a
 *     device->host sync (get()).
 *
 * At least one of the two must be true (enforced by the buffer factory); both
 * may be true.
 */
enum class BufferPersistence : int {
    PersistentDevice   = 1,  ///< keep the device side; free the host side after a device->host sync
    PersistentHost     = 2,  ///< keep the host side; free the device side after a host->device sync
    PersistentBoth     = 3,  ///< keep both sides across syncs
};

/**
 * @brief Backend-agnostic memory handle: one contiguous region on the device
 *        plus an optional host side.
 *
 * `get()` copies device -> host (allocating the host side on demand), `set()`
 * copies host -> device (allocating the device side on demand). Matrices built
 * on Buffers cache raw device pointers at allocation time so the solver hot path
 * never dispatches through Buffer.
 */
class Buffer {
   public:
    /**
     * @brief Virtual destructor; frees whichever side the persistence flags retain.
     */
    virtual ~Buffer() = default;

    /**
     * @brief Raw device pointer.
     *
     * May return nullptr when the device side has not been allocated yet;
     * callers use set()/ensureDevice (via the owning matrix) to guarantee device
     * residency before relying on the pointer.
     *
     * CUDA-shaped by nature: a backend without a flat address space (Vulkan
     * without buffer_device_address) has no meaningful answer here. Neutral
     * code that only needs to name the allocation to a kernel uses
     * deviceAddress() instead.
     */
    virtual void* devicePtr() = 0;

    /**
     * @brief The allocation's device address (CUDA: the pointer value; Vulkan:
     *        the VK_KHR_buffer_device_address).
     *
     * This is what goes into kernel argument lists, so both backends can share
     * one argument layout. Allocates the device side on demand, exactly like
     * devicePtr().
     */
    virtual DeviceAddress deviceAddress() = 0;

    /**
     * @brief Raw host pointer; lazily allocates the host side on first access.
     */
    virtual void* hostPtr() = 0;

    /**
     * @brief device -> host copy. The host side is (re)allocated on demand; after the
     * copy the host side is freed unless persistent_host.
     */
    virtual void get() = 0;
    /**
     * @brief host -> device copy. The device side is (re)allocated on demand; after
     * the copy the device side is freed unless persistent_device.
     */
    virtual void set() = 0;

    /**
     * @brief Whether the host side survives a device->host sync.
     */
    virtual bool persistentHost() const = 0;
    /**
     * @brief Whether the device side survives a host->device sync.
     */
    virtual bool persistentDevice() const = 0;

    /**
     * @brief Size of the buffer in bytes (the full region, device and host alike).
     */
    virtual size_t sizeBytes() const = 0;

    /**
     * @brief Partial host <-> device transfers on the DEVICE side, in bytes,
     *        without going through the buffer's own host allocation.
     *
     * These exist so buffer consumers (DeviceMatrix's precision-converting
     * staging path, the halo scratch, ...) never call a backend memcpy directly.
     * Blocking, and ordered with the backend's default submission context.
     */
    virtual void copyIn( size_t offset, size_t bytes, const void* src ) = 0;
    /**
     * @brief device -> host partial transfer; see copyIn for the contract.
     */
    virtual void copyOut( size_t offset, size_t bytes, void* dst ) = 0;

    /**
     * @brief Zero the whole device side (no-op when it is not allocated).
     */
    virtual void zeroDevice() = 0;

    /**
     * @brief Release the device allocation (no-op when it is not allocated).
     */
    virtual void freeDevice() = 0;
    /**
     * @brief Release the host allocation (no-op when it is not allocated).
     */
    virtual void freeHost() = 0;
};

/**
 * @brief Backend-neutral half of a Buffer: the host mirror (plain malloc), the
 *        persistence flags and the two whole-buffer sync verbs.
 *
 * Everything here is expressed in terms of the backend-specific transfer verbs
 * copyIn/copyOut and the one seam deviceAllocated(), so the persistence contract
 * — the "at least one flag must be set" invariant, the bytes_ == 0 guards, the
 * free-after-sync behaviour — exists exactly once and cannot drift between
 * backends.
 *
 * A backend Buffer derives from this and supplies only what is genuinely
 * backend-specific: devicePtr/deviceAddress, copyIn/copyOut, zeroDevice,
 * freeDevice, and deviceAllocated().
 */
class BufferBase : public Buffer {
   public:
    /**
     * @brief Construct the neutral half of a buffer.
     * @param bytes  size of the device/host region in bytes.
     * @param flags  persistence protocol; at least one side must be persistent.
     * @param name   label used in diagnostics and memory accounting.
     */
    BufferBase( size_t bytes, BufferPersistence flags, const std::string& name );

    /**
     * @brief Raw host pointer; lazily allocates the host side on first access.
     */
    void* hostPtr() final;
    /**
     * @brief Release the host allocation (no-op when it is not allocated).
     */
    void freeHost() final;

    /**
     * @brief device -> host copy, honouring the persistence flags.
     */
    void get() final;
    /**
     * @brief host -> device copy, honouring the persistence flags.
     */
    void set() final;

    /**
     * @brief Whether the host side survives a device->host sync.
     */
    bool persistentHost() const final {
        return ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth );
    }
    /**
     * @brief Whether the device side survives a host->device sync.
     */
    bool persistentDevice() const final {
        return ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth );
    }

    /**
     * @brief Size of the buffer in bytes (the full region, device and host alike).
     */
    size_t sizeBytes() const final {
        return bytes_;
    }

   protected:
    /**
     * @brief "Is the device side allocated RIGHT NOW", without allocating it.
     *
     * get()/copyOut must not allocate a device side just to read from it, and
     * the backends answer this from different members (a void* on CUDA, a
     * vk::Buffer handle on Vulkan).
     */
    virtual bool deviceAllocated() const = 0;

    void* host_ = nullptr; ///< host mirror, allocated on demand
    size_t bytes_ = 0; ///< region size in bytes
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth; ///< which side survives a sync
    std::string name_; ///< diagnostic/memory-accounting label
};

} // namespace PHOENIX
