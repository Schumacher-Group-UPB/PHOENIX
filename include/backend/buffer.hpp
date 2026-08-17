#pragma once

#include <cstddef>

namespace PHOENIX {

// H6 persistence flags (D-36). A buffer may be transient on either side:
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

// Backend-agnostic memory handle (I-5): one contiguous region on the device
// plus an optional host side. `get()` copies device -> host (allocating the
// host side on demand), `set()` copies host -> device (allocating the device
// side on demand). Matrices built on Buffers (A6) cache raw device pointers at
// allocation time so the solver hot path never dispatches through Buffer.
class Buffer {
   public:
    virtual ~Buffer() = default;

    // Raw device pointer. May return nullptr when the device side has not been
    // allocated yet; callers use set()/ensureDevice (via the owning matrix)
    // to guarantee device residency before relying on the pointer.
    virtual void* devicePtr() = 0;
    // Raw host pointer; lazily allocates the host side on first access.
    virtual void* hostPtr() = 0;

    // device -> host copy. The host side is (re)allocated on demand; after the
    // copy the host side is freed unless persistent_host (H6 protocol).
    virtual void get() = 0;
    // host -> device copy. The device side is (re)allocated on demand; after
    // the copy the device side is freed unless persistent_device (H6 protocol).
    virtual void set() = 0;

    virtual bool persistentHost() const = 0;
    virtual bool persistentDevice() const = 0;

    // Size of the buffer in bytes (the full region, device and host alike).
    virtual size_t sizeBytes() const = 0;

    virtual void freeDevice() = 0;
    virtual void freeHost() = 0;
};

} // namespace PHOENIX
