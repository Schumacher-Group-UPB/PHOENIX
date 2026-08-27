#pragma once

#include <string>

#include "backend/buffer.hpp"
#include "backend/cuda/cuda_types.hpp" // Type::stream_t (left the neutral type header)
#include "core/types.hpp"

namespace PHOENIX {

// CUDA implementation of the backend-neutral Buffer. Owns one device
// allocation (cudaMalloc) and, on demand, one host allocation. Copies use the
// default stream (matching the current DeviceMatrix sync behavior).
class BufferCUDA final : public BufferBase {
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
    // hostPtr(), get(), set(), freeHost(), persistentHost/Device() and
    // sizeBytes() come from BufferBase.

    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    void zeroDevice() override;

    void freeDevice() override;

   protected:
    bool deviceAllocated() const override { return device_ != nullptr; }

   private:
    void*            device_      = nullptr;
    Type::stream_t   stream_      = 0;
};

} // namespace PHOENIX
