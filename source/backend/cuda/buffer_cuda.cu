#include "backend/cuda/buffer_cuda.hpp"

#include <cstdlib>
#include <iostream>

#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"

namespace PHOENIX {

BufferCUDA::BufferCUDA( size_t bytes, BufferPersistence flags, const std::string& name, Type::stream_t stream )
    : bytes_( bytes ), persistence_( flags ), name_( name ), stream_( stream ) {
    // At least one persistence flag must be set.
    if ( not persistentHost() and not persistentDevice() ) {
        std::cout << PHOENIX::CLIO::prettyPrint( "Buffer '" + name_ + "': at least one of persistent_host / persistent_device must be set.", PHOENIX::CLIO::Control::Error ) << std::endl;
    }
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

void* BufferCUDA::hostPtr() {
    if ( not host_ ) {
        if ( bytes_ == 0 ) return nullptr;
        host_ = std::malloc( bytes_ );
    }
    return host_;
}

void BufferCUDA::get() {
    if ( bytes_ == 0 ) return;
    if ( not device_ ) return; // nothing on the device yet
    void* h = hostPtr();
    // Blocking copy: the host side may be freed right after, so it must not be
    // read/written asynchronously after this call returns.
    cudaMemcpy( h, device_, bytes_, cudaMemcpyDeviceToHost );
    if ( not persistentHost() ) freeHost();
}

void BufferCUDA::set() {
    if ( bytes_ == 0 ) return;
    if ( not host_ ) return; // nothing on the host yet
    void* d = devicePtr();
    cudaMemcpy( d, host_, bytes_, cudaMemcpyHostToDevice );
    if ( not persistentDevice() ) freeDevice();
}

void BufferCUDA::copyIn( size_t offset, size_t bytes, const void* src ) {
    if ( bytes == 0 ) return;
    void* d = devicePtr();
    if ( not d ) return;
    cudaMemcpy( static_cast<unsigned char*>( d ) + offset, src, bytes, cudaMemcpyHostToDevice );
}

void BufferCUDA::copyOut( size_t offset, size_t bytes, void* dst ) {
    if ( bytes == 0 ) return;
    if ( not device_ ) return; // nothing on the device yet
    cudaMemcpy( dst, static_cast<const unsigned char*>( device_ ) + offset, bytes, cudaMemcpyDeviceToHost );
}

void BufferCUDA::zeroDevice() {
    if ( bytes_ == 0 or not device_ ) return;
    cudaMemset( device_, 0, bytes_ );
}

void BufferCUDA::freeDevice() {
    if ( device_ ) {
        cudaFree( device_ );
        device_ = nullptr;
    }
}

void BufferCUDA::freeHost() {
    if ( host_ ) {
        std::free( host_ );
        host_ = nullptr;
    }
}

} // namespace PHOENIX
