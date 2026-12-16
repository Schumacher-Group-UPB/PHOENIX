/**
 * @file buffer_cuda.cu
 * @brief CUDA implementation of the backend-neutral Buffer.
 */

#include "backend/cuda/buffer_cuda.hpp"

#include <cstring>
#include <string>

#include "backend/cuda/cuda_error.hpp"

namespace PHOENIX {

BufferCUDA::BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream )
    : BufferBase( bytes, flags, name ), stream_( stream ) {
}

BufferCUDA::~BufferCUDA() {
    releaseStaging();
    try {
        freeDevice();
    } catch ( const std::exception& ) {
    }
    freeHost();
}

void* BufferCUDA::devicePtr() {
    if ( not device_ ) {
        if ( bytes_ == 0 ) return nullptr;
        const cudaError_t err = cudaMalloc( &device_, bytes_ );
        if ( err != cudaSuccess ) {
            device_ = nullptr;
            fatal( "BufferCUDA '" + name_ + "': cudaMalloc failed (" + std::to_string( bytes_ ) + " bytes): " + cudaGetErrorString( err ) );
        }
    }
    return device_;
}

void BufferCUDA::copyIn( size_t offset, size_t bytes, const void* src ) {
    if ( bytes == 0 ) return;
    void* d = devicePtr();
    unsigned char* dst = static_cast<unsigned char*>( d ) + offset;
    if ( bytes_ <= kStagingMaxBytes && copy_in_count_++ > 0 ) {
        copyInStaged( dst, bytes, src );
        return;
    }
    checkCudaError( cudaMemcpy( dst, src, bytes, cudaMemcpyHostToDevice ), "BufferCUDA '" + name_ + "': cudaMemcpy (copyIn, host->device)" );
}

void BufferCUDA::copyInStaged( void* dst, size_t bytes, const void* src ) {
    if ( !staging_[0].host ) {
        for ( StagingSlot& slot : staging_ ) {
            checkCudaError( cudaMallocHost( &slot.host, bytes_ ), "BufferCUDA '" + name_ + "': cudaMallocHost (staging)" );
            checkCudaError( cudaEventCreateWithFlags( &slot.done, cudaEventDisableTiming ), "BufferCUDA '" + name_ + "': cudaEventCreate (staging)" );
        }
    }
    StagingSlot& slot = staging_[staging_next_];
    staging_next_ = ( staging_next_ + 1 ) % kStagingSlots;
    if ( slot.busy )
        checkCudaError( cudaEventSynchronize( slot.done ), "BufferCUDA '" + name_ + "': cudaEventSynchronize (staging)" );
    std::memcpy( slot.host, src, bytes );
    checkCudaError( cudaMemcpyAsync( dst, slot.host, bytes, cudaMemcpyHostToDevice, nullptr ), "BufferCUDA '" + name_ + "': cudaMemcpyAsync (copyIn, host->device)" );
    checkCudaError( cudaEventRecord( slot.done, nullptr ), "BufferCUDA '" + name_ + "': cudaEventRecord (staging)" );
    slot.busy = true;
}

void BufferCUDA::releaseStaging() noexcept {
    for ( StagingSlot& slot : staging_ ) {
        if ( slot.busy ) cudaEventSynchronize( slot.done );
        if ( slot.done ) cudaEventDestroy( slot.done );
        if ( slot.host ) cudaFreeHost( slot.host );
        slot = StagingSlot{};
    }
}

void BufferCUDA::copyOut( size_t offset, size_t bytes, void* dst ) {
    if ( bytes == 0 ) return;
    if ( not device_ ) return;
    checkCudaError( cudaMemcpy( dst, static_cast<const unsigned char*>( device_ ) + offset, bytes, cudaMemcpyDeviceToHost ), "BufferCUDA '" + name_ + "': cudaMemcpy (copyOut, device->host)" );
}

void BufferCUDA::zeroDevice() {
    if ( bytes_ == 0 or not device_ ) return;
    checkCudaError( cudaMemset( device_, 0, bytes_ ), "BufferCUDA '" + name_ + "': cudaMemset" );
}

void BufferCUDA::freeDevice() {
    if ( device_ ) {
        checkCudaError( cudaFree( device_ ), "BufferCUDA '" + name_ + "': cudaFree" );
        device_ = nullptr;
    }
}

}
