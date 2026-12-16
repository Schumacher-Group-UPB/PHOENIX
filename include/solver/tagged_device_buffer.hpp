#pragma once

/**
 * @file tagged_device_buffer.hpp
 * @brief A move-only, backend-neutral device buffer carrying an element-type tag.
 *
 * The byte size is derived from the tag, so one storage layout serves every
 * device precision.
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
 * @brief A device buffer whose byte size is derived from a runtime DSL element type.
 */
class TaggedDeviceBuffer {
   public:
    /**
     * @brief Construct an empty buffer (no allocation).
     */
    TaggedDeviceBuffer() = default;

    /**
     * @brief Destroy the buffer and release its allocation.
     */
    ~TaggedDeviceBuffer() = default;

    /**
     * @brief Non-copyable: owns a device allocation.
     */
    TaggedDeviceBuffer( const TaggedDeviceBuffer& ) = delete;
    /**
     * @brief Non-copyable: owns a device allocation.
     * @return [TaggedDeviceBuffer&] `*this`; deleted.
     */
    TaggedDeviceBuffer& operator=( const TaggedDeviceBuffer& ) = delete;

    /**
     * @brief Move-only: transfers ownership of the device allocation.
     */
    TaggedDeviceBuffer( TaggedDeviceBuffer&& ) noexcept = default;
    /**
     * @brief Move-only: transfers ownership of the device allocation.
     * @return [TaggedDeviceBuffer&] `*this`.
     */
    TaggedDeviceBuffer& operator=( TaggedDeviceBuffer&& ) noexcept = default;

    /**
     * @brief Allocate one Buffer of `count * vectorTypeSize(elem)` bytes; call once before use.
     * A persistent-device buffer is forced to allocate here rather than on the first devicePtr():
     * the solver's first touch lands inside plan recording, where a cudaMalloc during stream
     * capture crashes the process.
     * @param[in,out] dispatcher [Dispatcher&] The active backend's buffer factory.
     * @param[in] elem [DSL::VectorType] The device element type the byte size is derived from.
     * @param[in] count [size_t] The number of elements.
     * @param[in] name [const std::string&] The buffer's debug name.
     * @param[in] flags [BufferPersistence] The persistence protocol for the allocation.
     */
    void construct( Dispatcher& dispatcher, DSL::VectorType elem, size_t count, const std::string& name, BufferPersistence flags ) {
        elem_ = elem;
        count_ = count;
        buffer_ = dispatcher.getBuffer( count * DSL::vectorTypeSize( elem ), flags, name );
        if ( flags == BufferPersistence::PersistentDevice || flags == BufferPersistence::PersistentBoth )
            buffer_->devicePtr();
    }

    /**
     * @brief Device element type of the buffer.
     * @return [DSL::VectorType] the device element type.
     */
    DSL::VectorType elem() const {
        return elem_;
    }

    /**
     * @brief Tag the device element type without allocating.
     * @param[in] elem [DSL::VectorType] Device element type to record.
     * @note Needed for a declared temporal-envelope slot that is still empty: its `<slot>_amp`
     * bindings are emitted anyway, so the element size must match the run's complex ceiling or the
     * KernelArgList cross-check rejects the binding. A later ensure() allocates for real.
     */
    void setElementType( DSL::VectorType elem ) {
        elem_ = elem;
    }
    /**
     * @brief Number of elements the buffer holds.
     * @return [size_t] the number of elements.
     */
    size_t count() const {
        return count_;
    }
    /**
     * @brief Size of one element in bytes.
     * @return [size_t] the device element size in bytes.
     */
    size_t elemSize() const {
        return DSL::vectorTypeSize( elem_ );
    }

    /**
     * @brief The device address as a void*, for kernel bindings.
     * @return [void*] The device address, or nullptr when unallocated.
     * @note On Vulkan this is the buffer device address, because Buffer::devicePtr() is null there.
     */
    void* devicePtr() {
        return buffer_ ? reinterpret_cast<void*>( buffer_->deviceAddress() ) : nullptr;
    }
    /**
     * @brief The device address of element @p element_offset within the buffer.
     *
     * Temporal-amplitude buffers are batch-sliced: the kernel block for batched
     * step `b` binds `devicePtr(b * group_count)`.
     * @param[in] element_offset [size_t] Offset in elements from the start of the buffer.
     * @return [void*] Device address of that element, or nullptr when unallocated.
     */
    void* devicePtr( size_t element_offset ) {
        if ( !buffer_ ) return nullptr;
        return reinterpret_cast<void*>( buffer_->deviceAddress() + element_offset * elemSize() );
    }
    /**
     * @brief Host pointer of the backing buffer.
     * @return [void*] the host pointer of the backing buffer, or nullptr when unallocated.
     */
    void* hostPtr() {
        return buffer_ ? buffer_->hostPtr() : nullptr;
    }
    /**
     * @brief Allocation size in bytes.
     * @return [size_t] the allocation size in bytes.
     */
    size_t sizeBytes() const {
        return count_ * elemSize();
    }

    /**
     * @brief device -> host copy of @p byte_count bytes from the buffer start.
     * @param[in,out] dst [void*] Destination host pointer.
     * @param[in] byte_count [size_t] Bytes to copy; 0 copies the whole buffer.
     */
    void toHost( void* dst, size_t byte_count = 0 ) const {
        if ( !buffer_ ) return;
        if ( byte_count == 0 ) byte_count = sizeBytes();
        buffer_->copyOut( 0, byte_count, dst );
    }

    /**
     * @brief Zero the whole device allocation.
     * @note Used to clear the RNG noise buffer when the stochastic amplitude is turned off, so a
     * stale noise field cannot linger into a later re-enable.
     */
    void zeroDevice() {
        if ( buffer_ ) buffer_->zeroDevice();
    }

    /**
     * @brief Ensure the buffer matches (@p elem, @p count), re-allocating if not.
     * @param[in,out] dispatcher [Dispatcher&] The active backend's buffer factory.
     * @param[in] elem [DSL::VectorType] The desired device element type.
     * @param[in] count [size_t] The desired number of elements.
     * @param[in] name [const std::string&] The buffer's debug name.
     * @note Called every step by the oscillation uploads, where it is normally a no-op.
     */
    void ensure( Dispatcher& dispatcher, DSL::VectorType elem, size_t count, const std::string& name ) {
        if ( buffer_ && elem_ == elem && count_ == count ) return;
        construct( dispatcher, elem, count, name, BufferPersistence::PersistentDevice );
    }

    /**
     * @brief Download @p n complex device elements, widening to host `std::complex<double>`.
     * toHost() copies raw bytes, which is correct only when the device element is already
     * complex<double>; a tagged FFT buffer under fp32/fp16 holds narrower elements, so this
     * converts per element instead.
     * @param[in,out] dst [std::complex<double>*] Host destination for @p n complex values.
     * @param[in] n [size_t] Number of elements (device elements == host values).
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
     * @param[in,out] dst [double*] Host destination for @p n real values.
     * @param[in] n [size_t] Number of elements (device elements == host values).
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
     * @param[in] src [const void*] Source host pointer.
     * @param[in] byte_count [size_t] Bytes to copy; 0 copies the whole buffer.
     */
    void fromHost( const void* src, size_t byte_count = 0 ) {
        if ( !buffer_ ) return;
        if ( byte_count == 0 ) byte_count = sizeBytes();
        buffer_->copyIn( 0, byte_count, src );
    }

    /**
     * @brief Upload @p n host complex<double> values converted to the buffer's device element type.
     * @param[in] src [const std::complex<double>*] Host source values.
     * @param[in] n [size_t] Number of values.
     * @param[in] element_offset [size_t] Element index to write at (batch slice offset).
     * @note The host is always the fp64 source of truth; complex64 copies directly, complex32
     * demotes.
     */
    void fromHostComplex( const std::complex<double>* src, size_t n, size_t element_offset = 0 ) {
        if ( !buffer_ ) return;
        const size_t byte_offset = element_offset * elemSize();
        if ( elem_ == DSL::VectorType::Complex64 ) {
            buffer_->copyIn( byte_offset, n * sizeof( std::complex<double> ), src );
        } else {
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

}
