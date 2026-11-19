#pragma once

/**
 * @file buffer_cuda.hpp
 * @brief CUDA implementation of the backend-neutral Buffer.
 */

#include <string>

#include "backend/buffer.hpp"
#include "backend/cuda/cuda_types.hpp"
#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief CUDA implementation of the backend-neutral Buffer.
 * Owns one cudaMalloc region and an on-demand host region. Transfers are blocking and run on the
 * buffer's stream, matching DeviceMatrix's synchronisation behaviour.
 */
class BufferCUDA final : public BufferBase {
   public:
    /**
     * @brief Allocates @p bytes of device storage; a stream of 0 means the default stream.
     * @param[in] bytes [size_t] Size of the allocation in bytes.
     * @param[in] flags [BufferPersistence] Which sides (host, device) keep their contents across syncs.
     * @param[in] name [const std::string&] Label used in diagnostics.
     * @param[in] stream [Type::stream_t] CUDA stream the buffer's transfers are issued on; 0 is the default stream.
     */
    BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream = 0 );
    /**
     * @brief Frees both sides, swallowing any error.
     * An exception escaping a destructor terminates the process, so the device free reports through
     * fatal() only when a caller invokes freeDevice() explicitly.
     */
    ~BufferCUDA() override;

    /**
     * @brief Non-copyable: owns a device allocation.
     */
    BufferCUDA( const BufferCUDA& ) = delete;
    /**
     * @brief Non-copyable: owns a device allocation.
     * @return [BufferCUDA&] Never returns; the operator is deleted.
     */
    BufferCUDA& operator=( const BufferCUDA& ) = delete;

    /**
     * @brief Raw device pointer; lazily allocates the device side on first access.
     * @return [void*] Device pointer, never null after the call.
     */
    void* devicePtr() override;
    /**
     * @brief On CUDA the device address is the device pointer.
     * @return [DeviceAddress] The device pointer as an address.
     */
    DeviceAddress deviceAddress() override {
        return reinterpret_cast<DeviceAddress>( devicePtr() );
    }

    /**
     * @brief Host-to-device copy of a byte range, blocking on the buffer's stream.
     * @param[in] offset [size_t] Byte offset into the device side.
     * @param[in] bytes [size_t] Number of bytes to copy.
     * @param[in] src [const void*] Host source holding at least @p bytes.
     */
    void copyIn( size_t offset, size_t bytes, const void* src ) override;
    /**
     * @brief Device-to-host copy of a byte range, blocking on the buffer's stream.
     * @param[in] offset [size_t] Byte offset into the device side.
     * @param[in] bytes [size_t] Number of bytes to copy.
     * @param[in,out] dst [void*] Host destination for at least @p bytes.
     * @note A device side that was never allocated is a no-op rather than an error, so get() can call
     * this unconditionally.
     */
    void copyOut( size_t offset, size_t bytes, void* dst ) override;
    /**
     * @brief Zeros the whole device side; a no-op when it is not allocated.
     */
    void zeroDevice() override;

    /**
     * @brief Releases the device allocation, if any.
     */
    void freeDevice() override;

   protected:
    /**
     * @brief Whether the device side is currently allocated.
     * @return [bool] true once the device side exists.
     */
    bool deviceAllocated() const override { return device_ != nullptr; }

   private:
    void*            device_      = nullptr; ///< the cudaMalloc'd region, or null
    Type::stream_t   stream_      = 0; ///< stream transfers run on (0 = default)
};

}
