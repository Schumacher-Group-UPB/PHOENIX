/**
 * @file buffer.cpp
 * @brief The backend-neutral half of a Buffer: host mirror, persistence flags and whole-buffer syncs.
 */

#include "backend/buffer.hpp"

#include <cstdlib>
#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

BufferBase::BufferBase( size_t bytes, BufferPersistence flags, const std::string& name ) : bytes_( bytes ), persistence_( flags ), name_( name ) {
    if ( not persistentHost() and not persistentDevice() )
        fatal( "Buffer '" + name_ + "': at least one of persistent_host / persistent_device must be set." );
}

void* BufferBase::hostPtr() {
    if ( not host_ ) {
        if ( bytes_ == 0 ) return nullptr;
        host_ = std::malloc( bytes_ );
        if ( not host_ )
            fatal( "Buffer '" + name_ + "': host allocation failed (" + std::to_string( bytes_ ) + " bytes)." );
    }
    return host_;
}

void BufferBase::freeHost() {
    if ( host_ ) {
        std::free( host_ );
        host_ = nullptr;
    }
}

void BufferBase::get() {
    if ( bytes_ == 0 ) return;
    if ( not deviceAllocated() ) return;
    void* h = hostPtr();
    copyOut( 0, bytes_, h );
    if ( not persistentHost() ) freeHost();
}

void BufferBase::set() {
    if ( bytes_ == 0 ) return;
    if ( not host_ ) return;
    copyIn( 0, bytes_, host_ );
    if ( not persistentDevice() ) freeDevice();
}

}
