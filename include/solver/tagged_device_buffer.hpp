#pragma once

// A small move-only, backend-neutral device buffer that carries an element-type
// tag (DSL::VectorType). Used for the MatrixContainer FFT/RNG staging buffers
// and for the CUDAMatrix full-grid staging: the byte size is derived from the
// tag, so a single storage layout serves every device precision.
//
// nvcc-compiled only (like cuda_matrix.cuh): it performs cudaMemcpy directly.
// The device side is allocated via the Dispatcher's getBuffer() verb and the
// persistence flags follow the usual Buffer protocol.

#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "dsl/kernel_format.hpp"
#include "cuda/typedef.cuh"

#include <cstddef>
#include <memory>
#include <string>

namespace PHOENIX {

class TaggedDeviceBuffer {
   public:
    TaggedDeviceBuffer() = default;
    ~TaggedDeviceBuffer() = default;

    TaggedDeviceBuffer( const TaggedDeviceBuffer& ) = delete;
    TaggedDeviceBuffer& operator=( const TaggedDeviceBuffer& ) = delete;
    TaggedDeviceBuffer( TaggedDeviceBuffer&& ) noexcept = default;
    TaggedDeviceBuffer& operator=( TaggedDeviceBuffer&& ) noexcept = default;

    // Creates one Buffer of `count * vectorTypeSize(elem)` bytes via the
    // dispatcher. Idempotent-free: must be called once before use.
    void construct( Dispatcher& dispatcher, DSL::VectorType elem, size_t count, const std::string& name, BufferPersistence flags ) {
        elem_ = elem;
        count_ = count;
        buffer_ = dispatcher.getBuffer( count * DSL::vectorTypeSize( elem ), flags, name );
    }

    DSL::VectorType elem() const {
        return elem_;
    }
    size_t count() const {
        return count_;
    }
    size_t elemSize() const {
        return DSL::vectorTypeSize( elem_ );
    }

    void* devicePtr() {
        return buffer_ ? buffer_->devicePtr() : nullptr;
    }
    void* hostPtr() {
        return buffer_ ? buffer_->hostPtr() : nullptr;
    }
    size_t sizeBytes() const {
        return count_ * elemSize();
    }

    // device -> host copy of `byte_count` bytes from the buffer start (0 = the
    // whole buffer).
    void toHost( void* dst, size_t byte_count = 0 ) const {
        if ( !buffer_ ) return;
        if ( byte_count == 0 ) byte_count = sizeBytes();
        cudaMemcpy( dst, buffer_->devicePtr(), byte_count, cudaMemcpyDeviceToHost );
    }

    // Re-allocates when the element type or count changed (otherwise keeps the
    // existing allocation). The per-step oscillation uploads call this every
    // step; the type/count rarely change, so it is normally a no-op.
    void ensure( Dispatcher& dispatcher, DSL::VectorType elem, size_t count, const std::string& name ) {
        if ( buffer_ && elem_ == elem && count_ == count ) return;
        construct( dispatcher, elem, count, name, BufferPersistence::PersistentDevice );
    }

    // host -> device copy of `byte_count` bytes to the buffer start (0 = the
    // whole buffer).
    void fromHost( const void* src, size_t byte_count = 0 ) {
        if ( !buffer_ ) return;
        if ( byte_count == 0 ) byte_count = sizeBytes();
        cudaMemcpy( buffer_->devicePtr(), src, byte_count, cudaMemcpyHostToDevice );
    }

    // Upload `n` host complex<double> values converted to the buffer's DEVICE
    // element type (complex64 -> direct copy, complex32 -> demote). The host is
    // always the fp64 source of truth; the temporal-envelope amplitude vectors
    // ride this path.
    void fromHostComplex( const thrust::complex<double>* src, size_t n ) {
        if ( !buffer_ ) return;
        if ( elem_ == DSL::VectorType::Complex64 ) {
            cudaMemcpy( buffer_->devicePtr(), src, n * sizeof( thrust::complex<double> ), cudaMemcpyHostToDevice );
        } else { // Complex32
            thrust::host_vector<thrust::complex<float>> staging( n );
            for ( size_t i = 0; i < n; i++ )
                staging[i] = thrust::complex<float>( float( src[i].real() ), float( src[i].imag() ) );
            cudaMemcpy( buffer_->devicePtr(), staging.data(), n * sizeof( thrust::complex<float> ), cudaMemcpyHostToDevice );
        }
    }

   private:
    std::unique_ptr<Buffer> buffer_;
    DSL::VectorType elem_ = DSL::VectorType::Float64;
    size_t count_ = 0;
};

} // namespace PHOENIX
