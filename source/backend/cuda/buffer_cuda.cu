#include "backend/cuda/buffer_cuda.hpp"

#include <cstdlib>
#include <iostream>

#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "backend/cuda/cuda_macro.cuh" // PHOENIX::checkCudaError

namespace PHOENIX {

BufferCUDA::BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream )
    : BufferBase( bytes, flags, name ), stream_( stream ) {
}

BufferCUDA::~BufferCUDA() {
    freeDevice();
    freeHost();
}

void* BufferCUDA::devicePtr() {
    if ( not device_ ) {
        if ( bytes_ == 0 ) return nullptr;
        const cudaError_t err = cudaMalloc( &device_, bytes_ );
        if ( err != cudaSuccess ) {
            device_ = nullptr;
            std::cout << PHOENIX::CLIO::prettyPrint( "BufferCUDA '" + name_ + "': cudaMalloc failed (" + std::to_string( bytes_ ) + " bytes): " + cudaGetErrorString( err ), PHOENIX::CLIO::Control::Error ) << std::endl;
        }
    }
    return device_;
}

void BufferCUDA::copyIn( size_t offset, size_t bytes, const void* src ) {
    if ( bytes == 0 ) return;
    void* d = devicePtr();
    if ( not d ) return;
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
