#pragma once

/**
 * @file tagged_device_buffer.hpp
 * @brief A move-only, backend-neutral device buffer carrying an element-type tag.
 *
 * Used for the MatrixContainer FFT/RNG staging buffers and for the DeviceMatrix
 * full-grid staging: the byte size is derived from the tag, so a single storage
 * layout serves every device precision. All transfers go through
 * Buffer::copyIn / copyOut and allocation through the Dispatcher's getBuffer()
 * verb; the persistence flags follow the usual Buffer protocol.
 */

#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "dsl/kernel_format.hpp"
#include "core/half.hpp"
#include "core/types.hpp"

#include <complex>
#include <cstddef>
#include <memory>
#include <vector>
#include <string>

namespace PHOENIX {

/**
 * @brief A device buffer whose byte size is derived from a runtime DSL element
 *        type.
 */
class TaggedDeviceBuffer {
   public:
    /** @brief Construct an empty buffer (no allocation). */
    TaggedDeviceBuffer() = default;

    /** @brief Destroy the buffer and release its allocation. */
    ~TaggedDeviceBuffer() = default;

    /** @brief Non-copyable: owns a device allocation. */
    TaggedDeviceBuffer( const TaggedDeviceBuffer& ) = delete;
    TaggedDeviceBuffer& operator=( const TaggedDeviceBuffer& ) = delete;

    /** @brief Move-only: transfers ownership of the device allocation. */
    TaggedDeviceBuffer( TaggedDeviceBuffer&& ) noexcept = default;
    TaggedDeviceBuffer& operator=( TaggedDeviceBuffer&& ) noexcept = default;

    /**
     * @brief Allocate one Buffer of `count * vectorTypeSize(elem)` bytes.
     *
     * Must be called once before use.
     *
     * @param dispatcher  the active backend's buffer factory.
     * @param elem        the device element type the byte size is derived from.
     * @param count       the number of elements.
     * @param name        the buffer's debug name.
     * @param flags       the persistence protocol for the allocation.
     */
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

    /** @return the device element type. */
    DSL::VectorType elem() const {
        return elem_;
    }

    /**
     * @brief Tag the device element type WITHOUT allocating.
     *
     * For a declared temporal-envelope slot that is empty at initialization: the
     * emitted kernel still declares its `<slot>_amp` / `<slot>_amp_next`
     * bindings, so their element size must match the run's complex ceiling even
     * before the first upload. Without this the buffer keeps its default fp64
     * tag (8 bytes) and the KernelArgList cross-check rejects a complex64
     * binding (16 bytes) — an fp64 run with any unconfigured temporal slot.
     * A later `ensure()` re-allocates with the real element type and count.
     */
    void setElementType( DSL::VectorType elem ) {
        elem_ = elem;
    }
    /** @return the number of elements. */
    size_t count() const {
        return count_;
    }
    /** @return the device element size in bytes. */
    size_t elemSize() const {
        return DSL::vectorTypeSize( elem_ );
    }

    /**
     * @brief The device ADDRESS as a void*, for kernel bindings.
     *
     * On CUDA this is the device pointer; on Vulkan the buffer device address
     * (Buffer::devicePtr() is null there). Same reasoning as
     * DeviceMatrix::rebuildSubgridPointers.
     *
     * @return the device address, or nullptr when unallocated.
     */
    void* devicePtr() {
        return buffer_ ? reinterpret_cast<void*>( buffer_->deviceAddress() ) : nullptr;
    }
    /**
     * @brief The device address of element @p element_offset within the buffer.
     *
     * Temporal-amplitude buffers are batch-sliced: the kernel block for batched
     * step `b` binds `devicePtr(b * group_count)`.
     */
    void* devicePtr( size_t element_offset ) {
        if ( !buffer_ ) return nullptr;
        return reinterpret_cast<void*>( buffer_->deviceAddress() + element_offset * elemSize() );
    }
    /** @return the host pointer of the backing buffer, or nullptr when unallocated. */
    void* hostPtr() {
        return buffer_ ? buffer_->hostPtr() : nullptr;
    }
    /** @return the allocation size in bytes. */
    size_t sizeBytes() const {
        return count_ * elemSize();
    }

    /**
     * @brief device -> host copy of @p byte_count bytes from the buffer start.
     * @param dst         destination host pointer.
     * @param byte_count  bytes to copy; 0 copies the whole buffer.
     */
    void toHost( void* dst, size_t byte_count = 0 ) const {
        if ( !buffer_ ) return;
        if ( byte_count == 0 ) byte_count = sizeBytes();
        buffer_->copyOut( 0, byte_count, dst );
    }

    /**
     * @brief Zero the whole device allocation.
     *
     * Used to clear the RNG noise buffer when the stochastic amplitude is turned
     * off, so a stale noise field can never linger in the buffer that a later
     * re-enable would read.
     */
    void zeroDevice() {
        if ( buffer_ ) buffer_->zeroDevice();
    }

    /**
     * @brief Ensure the buffer matches (@p elem, @p count), re-allocating if not.
     *
     * The per-step oscillation uploads call this every step; the type/count
     * rarely change, so it is normally a no-op.
     *
     * @param dispatcher  the active backend's buffer factory.
     * @param elem        the desired device element type.
     * @param count       the desired number of elements.
     * @param name        the buffer's debug name.
     */
    void ensure( Dispatcher& dispatcher, DSL::VectorType elem, size_t count, const std::string& name ) {
        if ( buffer_ && elem_ == elem && count_ == count ) return;
        construct( dispatcher, elem, count, name, BufferPersistence::PersistentDevice );
    }

    /**
     * @brief Download @p n complex device elements, widening to host
     *        `std::complex<double>`.
     *
     * `toHost()` copies raw bytes; that is only correct when the device element
     * already IS `std::complex<double>` (fp64). A tagged FFT spectrum/mask
     * buffer under fp32/fp16 holds `std::complex<float>`/half-width elements, so
     * a raw copy would reinterpret pairs of elements as one complex<double>.
     * This converts per element instead.
     *
     * @param dst  host destination for @p n complex values.
     * @param n    number of elements (device elements == host values).
     */
    void toHostComplex( std::complex<double>* dst, size_t n ) const {
        if ( !buffer_ || n == 0 ) return;
        if ( elem_ == DSL::VectorType::Complex64 ) {
            buffer_->copyOut( 0, n * sizeof( std::complex<double> ), dst );
        } else if ( elem_ == DSL::VectorType::Complex32 ) {
            std::vector<std::complex<float>> staging( n );
            buffer_->copyOut( 0, n * sizeof( std::complex<float> ), staging.data() );
            for ( size_t i = 0; i < n; i++ )
                dst[i] = std::complex<double>( double( staging[i].real() ), double( staging[i].imag() ) );
        }
    }

    /**
     * @brief Download @p n real device elements, widening to host `double`.
     *
     * Counterpart of toHostComplex for the real FFT-mask buffers (fp16/fp32/
     * fp64 device element -> fp64 host).
     *
     * @param dst  host destination for @p n real values.
     * @param n    number of elements (device elements == host values).
     */
    void toHostReal( double* dst, size_t n ) const {
        if ( !buffer_ || n == 0 ) return;
        switch ( elem_ ) {
            case DSL::VectorType::Float64:
                buffer_->copyOut( 0, n * sizeof( double ), dst );
                break;
            case DSL::VectorType::Float32: {
                std::vector<float> staging( n );
                buffer_->copyOut( 0, n * sizeof( float ), staging.data() );
                for ( size_t i = 0; i < n; i++ ) dst[i] = double( staging[i] );
                break;
            }
            case DSL::VectorType::Float16: {
                std::vector<half_t> staging( n );
                buffer_->copyOut( 0, n * sizeof( half_t ), staging.data() );
                for ( size_t i = 0; i < n; i++ ) dst[i] = double( halfToFloat( staging[i] ) );
                break;
            }
            default:
                break;
        }
    }

    /**
     * @brief host -> device copy of @p byte_count bytes to the buffer start.
     * @param src         source host pointer.
     * @param byte_count  bytes to copy; 0 copies the whole buffer.
     */
    void fromHost( const void* src, size_t byte_count = 0 ) {
        if ( !buffer_ ) return;
        if ( byte_count == 0 ) byte_count = sizeBytes();
        buffer_->copyIn( 0, byte_count, src );
    }

    /**
     * @brief Upload @p n host complex<double> values converted to the buffer's
     *        device element type (complex64 -> direct copy, complex32 -> demote).
     *
     * The host is always the fp64 source of truth; the temporal-envelope
     * amplitude vectors ride this path.
     *
     * @param src             host source values.
     * @param n               number of values.
     * @param element_offset  element index to write at (batch slice offset).
     */
    void fromHostComplex( const std::complex<double>* src, size_t n, size_t element_offset = 0 ) {
        if ( !buffer_ ) return;
        const size_t byte_offset = element_offset * elemSize();
        if ( elem_ == DSL::VectorType::Complex64 ) {
            buffer_->copyIn( byte_offset, n * sizeof( std::complex<double> ), src );
        } else { // Complex32
            std::vector<std::complex<float>> staging( n );
            for ( size_t i = 0; i < n; i++ )
                staging[i] = std::complex<float>( float( src[i].real() ), float( src[i].imag() ) );
            buffer_->copyIn( byte_offset, n * sizeof( std::complex<float> ), staging.data() );
        }
    }

   private:
    std::unique_ptr<Buffer> buffer_;                 ///< the backend allocation
    DSL::VectorType elem_ = DSL::VectorType::Float64; ///< device element type
    size_t count_ = 0;                                ///< number of elements
};

} // namespace PHOENIX
