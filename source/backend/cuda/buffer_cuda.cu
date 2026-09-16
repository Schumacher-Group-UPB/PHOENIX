#include "backend/cuda/buffer_cuda.hpp"

#include <string>

#include "backend/cuda/cuda_error.hpp" // PHOENIX::checkCudaError

namespace PHOENIX {

BufferCUDA::BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream )
    : BufferBase( bytes, flags, name ), stream_( stream ) {
}

BufferCUDA::~BufferCUDA() {
    // Teardown must not throw: a destructor unwinding into an active exception
    // terminates the process. freeDevice() still reports through fatal() when a
    // caller invokes it explicitly; here the report is printed and swallowed.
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
    // devicePtr() throws on allocation failure, so `d` is valid here.
    void* d = devicePtr();
    checkCudaError( cudaMemcpy( static_cast<unsigned char*>( d ) + offset, src, bytes, cudaMemcpyHostToDevice ), "BufferCUDA '" + name_ + "': cudaMemcpy (copyIn, host->device)" );
}

void BufferCUDA::copyOut( size_t offset, size_t bytes, void* dst ) {
    if ( bytes == 0 ) return;
    if ( not device_ ) return; // nothing on the device yet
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

} // namespace PHOENIX
