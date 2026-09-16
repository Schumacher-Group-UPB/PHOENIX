#include "backend/buffer.hpp"

#include <cstdlib>
#include <string>

#include "misc/commandline_io.hpp"

namespace PHOENIX {

BufferBase::BufferBase( size_t bytes, BufferPersistence flags, const std::string& name ) : bytes_( bytes ), persistence_( flags ), name_( name ) {
    // At least one persistence flag must be set. Checked here, once, for every
    // backend: a buffer that is transient on both sides has no home for its
    // contents. A programming error, and aborting is consistent with every other
    // unrecoverable failure in the backend.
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
    if ( not deviceAllocated() ) return; // nothing on the device yet
    void* h = hostPtr();
    // Blocking copy: the host side may be freed right after, so it must not be
    // read/written asynchronously after this call returns.
    copyOut( 0, bytes_, h );
    if ( not persistentHost() ) freeHost();
}

void BufferBase::set() {
    if ( bytes_ == 0 ) return;
    if ( not host_ ) return; // nothing on the host yet
    // copyIn allocates the device side on demand, which is exactly the
    // "device side is (re)allocated on demand" half of set()'s contract.
    copyIn( 0, bytes_, host_ );
    if ( not persistentDevice() ) freeDevice();
}

} // namespace PHOENIX
