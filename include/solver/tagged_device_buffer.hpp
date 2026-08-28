#pragma once

// A small move-only, backend-neutral device buffer that carries an element-type
// tag (DSL::VectorType). Used for the MatrixContainer FFT/RNG staging buffers
// and for the DeviceMatrix full-grid staging: the byte size is derived from the
// tag, so a single storage layout serves every device precision.
//
// Backend-neutral and CUDA-free: all transfers go through Buffer::copyIn /
// copyOut, and the device side is allocated via the Dispatcher's getBuffer()
// verb, with the persistence flags following the usual Buffer protocol.

#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "dsl/kernel_format.hpp"
#include "core/types.hpp"

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>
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
        // Force the device allocation NOW for a persistent-device buffer, rather
        // than leaving it to the first devicePtr(). Buffers allocate lazily, and
        // for a buffer the solver only ever touches while building a plan that
        // first touch lands INSIDE the recording — where an allocation is
        // illegal (a cudaMalloc during stream capture crashes the process).
        // DeviceMatrix eagerly allocates its persistent device side for exactly
        // this reason; TaggedDeviceBuffer must match it.
        if ( flags == BufferPersistence::PersistentDevice || flags == BufferPersistence::PersistentBoth )
            buffer_->devicePtr();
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

    // The device ADDRESS as a void*, for kernel bindings. On CUDA this is the
    // device pointer; on Vulkan the buffer device address (devicePtr() is null
    // there). Same reasoning as DeviceMatrix::rebuildSubgridPointers.
    void* devicePtr() {
        return buffer_ ? reinterpret_cast<void*>( buffer_->deviceAddress() ) : nullptr;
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
        buffer_->copyOut( 0, byte_count, dst );
    }

    // Zero the whole device allocation. Used to clear the RNG noise buffer when
    // the stochastic amplitude is turned off, so a stale noise field can never
    // linger in the buffer that a later re-enable would read.
    void zeroDevice() {
        if ( buffer_ ) buffer_->zeroDevice();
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
        buffer_->copyIn( 0, byte_count, src );
    }

    // Upload `n` host complex<double> values converted to the buffer's DEVICE
    // element type (complex64 -> direct copy, complex32 -> demote). The host is
    // always the fp64 source of truth; the temporal-envelope amplitude vectors
    // ride this path.
    void fromHostComplex( const std::complex<double>* src, size_t n ) {
        if ( !buffer_ ) return;
        if ( elem_ == DSL::VectorType::Complex64 ) {
            buffer_->copyIn( 0, n * sizeof( std::complex<double> ), src );
        } else { // Complex32
            std::vector<std::complex<float>> staging( n );
            for ( size_t i = 0; i < n; i++ )
                staging[i] = std::complex<float>( float( src[i].real() ), float( src[i].imag() ) );
            buffer_->copyIn( 0, n * sizeof( std::complex<float> ), staging.data() );
        }
    }

   private:
    std::unique_ptr<Buffer> buffer_;
    DSL::VectorType elem_ = DSL::VectorType::Float64;
    size_t count_ = 0;
};

} // namespace PHOENIX
