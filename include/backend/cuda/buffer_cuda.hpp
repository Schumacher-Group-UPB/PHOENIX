#pragma once

#include <string>

#include "backend/buffer.hpp"
#include "backend/cuda/cuda_types.hpp" // Type::stream_t (left the neutral type header)
#include "core/types.hpp"

namespace PHOENIX {

// CUDA implementation of the backend-neutral Buffer. Owns one device
// allocation (cudaMalloc) and, on demand, one host allocation. Copies use the
// default stream (matching the current DeviceMatrix sync behavior).
class BufferCUDA final : public Buffer {
   public:
    BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream = 0 );
    ~BufferCUDA() override;

    BufferCUDA( const BufferCUDA& ) = delete;
    BufferCUDA& operator=( const BufferCUDA& ) = delete;

    // Raw device pointer; lazily allocates the device side on first access.
    void* devicePtr() override;
    // On CUDA the device address IS the device pointer.
    DeviceAddress deviceAddress() override {
        return reinterpret_cast<DeviceAddress>( devicePtr() );
    }
    // Raw host pointer; lazily allocates the host side on first access.
    void* hostPtr() override;

    void get() override;
    void set() override;

    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    void zeroDevice() override;

    bool persistentHost() const override { return ( persistence_ == BufferPersistence::PersistentHost || persistence_ == BufferPersistence::PersistentBoth ); }
    bool persistentDevice() const override { return ( persistence_ == BufferPersistence::PersistentDevice || persistence_ == BufferPersistence::PersistentBoth ); }

    size_t sizeBytes() const override { return bytes_; }

    void freeDevice() override;
    void freeHost() override;

   private:
    void*            device_      = nullptr;
    void*            host_        = nullptr;
    size_t           bytes_       = 0;
    BufferPersistence persistence_ = BufferPersistence::PersistentBoth;
    std::string      name_;
    Type::stream_t   stream_      = 0;
};

} // namespace PHOENIX
