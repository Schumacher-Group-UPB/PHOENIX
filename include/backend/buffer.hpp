#pragma once

#include <cstddef>
#include <string>

#include "backend/launch_types.hpp"

namespace PHOENIX {

// Persistence flags. A buffer may be transient on either side:
//   persistent_device == false  -> the device allocation is freed after a
//                                  host->device sync (set()).
//   persistent_host    == false  -> the host allocation is freed after a
//                                  device->host sync (get()).
// At least one of the two must be true (enforced by the buffer factory);
// both may be true.
enum class BufferPersistence : int {
    PersistentDevice   = 1,
    PersistentHost     = 2,
    PersistentBoth     = 3,
};

// Backend-agnostic memory handle: one contiguous region on the device plus an
// optional host side. `get()` copies device -> host (allocating the host side
// on demand), `set()` copies host -> device (allocating the device side on
// demand). Matrices built on Buffers cache raw device pointers at allocation
// time so the solver hot path never dispatches through Buffer.
class Buffer {
   public:
    virtual ~Buffer() = default;

    // Raw device pointer. May return nullptr when the device side has not been
    // allocated yet; callers use set()/ensureDevice (via the owning matrix)
    // to guarantee device residency before relying on the pointer.
    //
    // CUDA-shaped by nature: a backend without a flat address space (Vulkan
    // without buffer_device_address) has no meaningful answer here. Neutral
    // code that only needs to name the allocation to a kernel uses
    // deviceAddress() instead.
    virtual void* devicePtr() = 0;

    // The allocation's device address (CUDA: the pointer value; Vulkan: the
    // VK_KHR_buffer_device_address). This is what goes into kernel argument
    // lists, so both backends can share one argument layout. Allocates the
    // device side on demand, exactly like devicePtr().
    virtual DeviceAddress deviceAddress() = 0;

    // Raw host pointer; lazily allocates the host side on first access.
    virtual void* hostPtr() = 0;

    // device -> host copy. The host side is (re)allocated on demand; after the
    // copy the host side is freed unless persistent_host.
    virtual void get() = 0;
    // host -> device copy. The device side is (re)allocated on demand; after
    // the copy the device side is freed unless persistent_device.
    virtual void set() = 0;

    virtual bool persistentHost() const = 0;
    virtual bool persistentDevice() const = 0;

    // Size of the buffer in bytes (the full region, device and host alike).
    virtual size_t sizeBytes() const = 0;

    // Partial host <-> device transfers on the DEVICE side, in bytes, without
    // going through the buffer's own host allocation. These exist so buffer
    // consumers (DeviceMatrix's precision-converting staging path, the halo
    // scratch, ...) never call a backend memcpy directly. Blocking, and
    // ordered with the backend's default submission context.
    virtual void copyIn( size_t offset, size_t bytes, const void* src ) = 0;
    virtual void copyOut( size_t offset, size_t bytes, void* dst ) = 0;

    // Zero the whole device side (no-op when it is not allocated).
    virtual void zeroDevice() = 0;

    virtual void freeDevice() = 0;
    virtual void freeHost() = 0;
};

// Backend-neutral half of a Buffer: the host mirror (plain malloc), the
// persistence flags and the two whole-buffer sync verbs. Everything here is
// expressed in terms of the backend-specific transfer verbs copyIn/copyOut and
// the one new seam deviceAllocated(), so the persistence contract — the
// "at least one flag must be set" invariant, the bytes_ == 0 guards, the
// free-after-sync behaviour — exists exactly once and cannot drift between
// backends.
//
// A backend Buffer derives from this and supplies only what is genuinely
// backend-specific: devicePtr/deviceAddress, copyIn/copyOut, zeroDevice,
// freeDevice, and deviceAllocated().
class BufferBase : public Buffer {
   public:
    BufferBase( size_t bytes, BufferPersistence flags, const std::string& name );

    // Raw host pointer; lazily allocates the host side on first access.
    void* hostPtr() final;
    void freeHost() final;

    void get() final;
    void set() final;

    bool persistentHost() const final {
        return ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth );
    }
    bool persistentDevice() const final {
        return ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth );
    }

    size_t sizeBytes() const final {
        return bytes_;
    }

   protected:
    // The single new seam: "is the device side allocated RIGHT NOW", without
    // allocating it. get()/copyOut must not allocate a device side just to read
    // from it, and the backends answer this from different members (a void* on
    // CUDA, a vk::Buffer handle on Vulkan).
    virtual bool deviceAllocated() const = 0;

    void* host_ = nullptr;
    size_t bytes_ = 0;
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth;
    std::string name_;
};

} // namespace PHOENIX
