#pragma once

/**
 * @file buffer_cuda.hpp
 * @brief CUDA implementation of the backend-neutral Buffer.
 */

#include <string>

#include "backend/buffer.hpp"
#include "backend/cuda/cuda_types.hpp" // Type::stream_t
#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief CUDA implementation of the backend-neutral Buffer.
 *
 * Owns one device allocation (cudaMalloc) and, on demand, one host allocation.
 * Copies use the default stream, matching the DeviceMatrix sync behavior.
 */
class BufferCUDA final : public BufferBase {
   public:
    /**
     * @brief Construct a CUDA buffer.
     * @param bytes   size of the device region in bytes.
     * @param flags   persistence protocol; at least one side must be persistent.
     * @param name    diagnostic/memory-accounting label.
     * @param stream  stream the transfers use (0 = default stream).
     */
    BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream = 0 );
    /**
     * @brief Virtual destructor; frees both allocations.
     */
    ~BufferCUDA() override;

    /**
     * @brief Non-copyable: owns a device allocation.
     */
    BufferCUDA( const BufferCUDA& ) = delete;
    /**
     * @brief Non-copyable: owns a device allocation.
     */
    BufferCUDA& operator=( const BufferCUDA& ) = delete;

    /**
     * @brief Raw device pointer; lazily allocates the device side on first access.
     */
    void* devicePtr() override;
    /**
     * @brief On CUDA the device address IS the device pointer.
     */
    DeviceAddress deviceAddress() override {
        return reinterpret_cast<DeviceAddress>( devicePtr() );
    }
    // hostPtr(), get(), set(), freeHost(), persistentHost/Device() and
    // sizeBytes() come from BufferBase.

    /**
     * @brief host -> device copy of a byte range (blocking, on the buffer's stream).
     */
    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    /**
     * @brief device -> host copy of a byte range (blocking, on the buffer's stream).
     */
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    /**
     * @brief Zero the whole device side (no-op when it is not allocated).
     */
    void zeroDevice() override;

    /**
     * @brief Release the device allocation.
     */
    void freeDevice() override;

   protected:
    /**
     * @brief Whether the device side is currently allocated.
     */
    bool deviceAllocated() const override { return device_ != nullptr; }

   private:
    void*            device_      = nullptr; ///< the cudaMalloc'd region, or null
    Type::stream_t   stream_      = 0; ///< stream transfers run on (0 = default)
};

} // namespace PHOENIX
