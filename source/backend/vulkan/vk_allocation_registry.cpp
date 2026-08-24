#include "backend/vulkan/vk_allocation_registry.hpp"

#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace PHOENIX::VK {

namespace {

struct Entry {
    vk::DeviceSize bytes = 0;
    vk::Buffer buffer = nullptr;
};

// std::map, not unordered_map: the lookup is a RANGE query (which allocation
// contains this address), which needs the ordering. upper_bound gives the first
// allocation starting AFTER the address, so its predecessor is the only
// candidate — allocations never overlap.
struct Table {
    mutable std::mutex mutex;
    std::map<vk::DeviceAddress, Entry> by_base;
};

Table& table() {
    static Table t;
    return t;
}

} // namespace

AllocationRegistry& AllocationRegistry::instance() {
    static AllocationRegistry registry;
    return registry;
}

void AllocationRegistry::add( vk::DeviceAddress base, vk::DeviceSize bytes, vk::Buffer buffer ) {
    if ( base == 0 or bytes == 0 or not buffer )
        return;
    Table& t = table();
    const std::lock_guard lock( t.mutex );
    t.by_base[base] = Entry{ bytes, buffer };
}

void AllocationRegistry::remove( vk::DeviceAddress base ) {
    if ( base == 0 )
        return;
    Table& t = table();
    const std::lock_guard lock( t.mutex );
    t.by_base.erase( base );
}

bool AllocationRegistry::tryResolve( vk::DeviceAddress address, BufferSlice& out ) const {
    if ( address == 0 )
        return false;
    Table& t = table();
    const std::lock_guard lock( t.mutex );

    // First allocation strictly above `address`; the one before it is the only
    // one that can contain it.
    auto it = t.by_base.upper_bound( address );
    if ( it == t.by_base.begin() )
        return false;
    --it;

    const vk::DeviceAddress base = it->first;
    const Entry& entry = it->second;
    if ( address >= base + entry.bytes )
        return false;

    out.buffer = entry.buffer;
    out.offset = address - base;
    out.remaining = entry.bytes - out.offset;
    return true;
}

BufferSlice AllocationRegistry::resolve( vk::DeviceAddress address, const char* what ) const {
    BufferSlice slice;
    if ( tryResolve( address, slice ) )
        return slice;

    std::ostringstream message;
    message << ( what ? what : "AllocationRegistry" ) << ": device address 0x" << std::hex << (std::uint64_t)address << std::dec
            << " belongs to no registered Vulkan allocation. Device memory handed to a Vulkan consumer must come from "
               "BufferVulkan, which registers it here; an unregistered address means the buffer was freed, was never "
               "allocated, or came from a different backend.";
    throw std::runtime_error( message.str() );
}

std::size_t AllocationRegistry::size() const {
    Table& t = table();
    const std::lock_guard lock( t.mutex );
    return t.by_base.size();
}

} // namespace PHOENIX::VK
