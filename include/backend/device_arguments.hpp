#pragma once

// B234 subplan 14 (H3 / D-10 / D-13 / D-28 / D-35): the named-parameter model.
// A struct of per-type device vectors (int32/64, float32/64, complex32/64 — the
// DSL VectorType catalog) plus a host-side name -> (type, index) map. Kernel
// code reads parameters as vector loads (`arguments.<type>[index]`); a
// host-side service syncs values (updateKernelTime for t/dt/t_max, D-35).
//
// Semantics:
//  - The host value mirror (`values`) is authoritative; `getParameter` reads it
//    directly and `syncToDevice()` pushes a copy device-side. Complex params
//    store (re, im) pairs (2 doubles per element).
//  - The per-type device Buffers are PersistentDevice: the device side must
//    survive every kernel launch that reads the vector (vector-loads, D-28).
//    They come from an injected factory so host tests can substitute an
//    in-memory buffer; production uses Dispatcher::getBuffer.
//  - Float16 is part of the DSL catalog but not of the runtime param store (the
//    plan's six types); a kernel declaring an unbaked float16 scalar is refused
//    by the caller's resolver until subplan 18 extends the runtime datatypes.
//  - Buffer growth only happens in createParameter; creating params must occur
//    before the execution plan is recorded (a reallocation changes the device
//    addresses a captured graph would read stale).
//
// Header-only and host/nvcc-safe (no CUDA API calls): the always-built main
// binary (Dispatcher verbs, updateKernelTime) uses it even with PHOENIX_DSL=OFF.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>

#include "backend/buffer.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

class DeviceArguments {
   public:
    using Index        = std::size_t;
    using BufferFactory = std::function<std::unique_ptr<Buffer>( size_t bytes, BufferPersistence flags, const std::string& name )>;

    explicit DeviceArguments( BufferFactory factory )
        : factory_( std::move( factory ) ) {}

    // Append a slot named `name` of `type` (duplicate names throw) and return
    // its index in that type's vector. The host value starts at `value`
    // (complex: real part, imaginary 0).
    Index createParameter( const std::string& name, DSL::VectorType type, double value = 0.0 ) {
        if ( slots_.count( name ) )
            throw std::logic_error( "DeviceArguments::createParameter: duplicate parameter '" + name + "'" );
        Store& store = storeFor( type );
        const Index index = elementCount( store.values.size(), type );
        store.values.push_back( value );
        if ( isComplex( type ) ) store.values.push_back( 0.0 );
        ensureBuffer( store, type );
        slots_[name] = { type, index };
        store.dirty = true;
        return index;
    }

    // Real-typed setter; for complex types sets the real part (imaginary 0).
    void setParameter( const std::string& name, double value ) {
        Slot slot = slotOf( name );
        Store& store = storeFor( slot.type );
        store.values[elementBase( slot.index, slot.type )] = value;
        if ( isComplex( slot.type ) ) store.values[elementBase( slot.index, slot.type ) + 1] = 0.0;
        store.dirty = true;
    }

    // Complex-typed setter (both components; throws for non-complex params).
    void setParameter( const std::string& name, double re, double im ) {
        Slot slot = slotOf( name );
        if ( !isComplex( slot.type ) )
            throw std::logic_error( "DeviceArguments::setParameter(re, im): parameter '" + name + "' is not complex" );
        Store& store = storeFor( slot.type );
        store.values[elementBase( slot.index, slot.type )]     = re;
        store.values[elementBase( slot.index, slot.type ) + 1] = im;
        store.dirty = true;
    }

    // Host mirror value (complex: real part).
    double getParameter( const std::string& name ) const {
        const Slot slot = slotOf( name );
        return storeFor( slot.type ).values[elementBase( slot.index, slot.type )];
    }

    bool has( const std::string& name ) const {
        return slots_.count( name ) != 0;
    }

    bool lookup( const std::string& name, DSL::VectorType& type, Index& index ) const {
        auto it = slots_.find( name );
        if ( it == slots_.end() ) return false;
        type  = it->second.type;
        index = it->second.index;
        return true;
    }

    // Push every dirty type vector host -> device.
    void syncToDevice() {
        for ( DSL::VectorType t : DSL::kCanonicalVectorOrder ) {
            Store& store = stores_[typeIndex( t )];
            if ( !store.dirty || !store.buffer || store.values.empty() ) continue;
            pack( t, store );
            store.buffer->set();
            store.dirty = false;
        }
    }

    // Raw device pointer of a type's vector (nullptr when the type has no
    // slots / the device side has not been allocated yet; call syncToDevice
    // before launching).
    const void* devicePtr( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return store.buffer ? store.buffer->devicePtr() : nullptr;
    }

    // Number of slots of a type.
    std::size_t count( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return elementCount( store.values.size(), type );
    }

   private:
    struct Store {
        std::vector<double> values;        // host mirror (complex: re/im pairs)
        std::unique_ptr<Buffer> buffer;    // device side (PersistentDevice)
        bool dirty = false;
    };
    struct Slot {
        DSL::VectorType type;
        Index index;
    };

    BufferFactory factory_;
    std::map<std::string, Slot> slots_;
    std::array<Store, DSL::kVectorTypeCount> stores_;

    static std::size_t typeIndex( DSL::VectorType t ) {
        // Matches DSL::kCanonicalVectorOrder (kernel_format.hpp).
        switch ( t ) {
            case DSL::VectorType::Int32: return 0;
            case DSL::VectorType::Int64: return 1;
            case DSL::VectorType::Float16: return 2;
            case DSL::VectorType::Float32: return 3;
            case DSL::VectorType::Float64: return 4;
            case DSL::VectorType::Complex32: return 5;
            case DSL::VectorType::Complex64: return 6;
        }
        return 0;
    }

    static bool isComplex( DSL::VectorType t ) {
        return t == DSL::VectorType::Complex32 || t == DSL::VectorType::Complex64;
    }

    // Doubles per slot: 2 for complex, 1 otherwise.
    static std::size_t slotWidth( DSL::VectorType t ) {
        return isComplex( t ) ? 2 : 1;
    }

    static std::size_t elementCount( std::size_t double_count, DSL::VectorType t ) {
        return double_count / slotWidth( t );
    }

    static std::size_t elementBase( Index index, DSL::VectorType t ) {
        return index * slotWidth( t );
    }

    Store& storeFor( DSL::VectorType t ) {
        return stores_[typeIndex( t )];
    }
    const Store& storeFor( DSL::VectorType t ) const {
        return stores_[typeIndex( t )];
    }

    Slot slotOf( const std::string& name ) const {
        auto it = slots_.find( name );
        if ( it == slots_.end() )
            throw std::out_of_range( "DeviceArguments: unknown parameter '" + name + "'" );
        return it->second;
    }

    void ensureBuffer( Store& store, DSL::VectorType t ) {
        const std::size_t bytes = store.values.size() * DSL::vectorTypeSize( t );
        if ( store.buffer && store.buffer->sizeBytes() == bytes ) return;
        store.buffer = factory_( bytes, BufferPersistence::PersistentDevice,
                                 std::string( "arguments." ) + DSL::vectorMemberName( t ) );
        store.dirty = true; // (re)created: the full contents must be pushed
    }

    // Pack the double host mirror into the buffer's host side as typed bytes.
    void pack( DSL::VectorType t, Store& store ) {
        std::uint8_t* out = static_cast<std::uint8_t*>( store.buffer->hostPtr() );
        const std::size_t elems = elementCount( store.values.size(), t );
        const double* in = store.values.data();
        switch ( t ) {
            case DSL::VectorType::Int32:
                for ( std::size_t k = 0; k < elems; ++k ) { const std::int32_t v = static_cast<std::int32_t>( in[k] ); std::memcpy( out, &v, 4 ); out += 4; }
                break;
            case DSL::VectorType::Int64:
                for ( std::size_t k = 0; k < elems; ++k ) { const std::int64_t v = static_cast<std::int64_t>( in[k] ); std::memcpy( out, &v, 8 ); out += 8; }
                break;
            case DSL::VectorType::Float32:
                for ( std::size_t k = 0; k < elems; ++k ) { const float v = static_cast<float>( in[k] ); std::memcpy( out, &v, 4 ); out += 4; }
                break;
            case DSL::VectorType::Float64:
                std::memcpy( out, in, elems * sizeof( double ) );
                break;
            case DSL::VectorType::Complex32:
                for ( std::size_t k = 0; k < elems; ++k ) {
                    const float re = static_cast<float>( in[2 * k] ), im = static_cast<float>( in[2 * k + 1] );
                    std::memcpy( out, &re, 4 ); out += 4;
                    std::memcpy( out, &im, 4 ); out += 4;
                }
                break;
            case DSL::VectorType::Complex64:
                std::memcpy( out, in, elems * 2 * sizeof( double ) );
                break;
            case DSL::VectorType::Float16:
                // Not part of the runtime param store (the plan's six types).
                break;
        }
    }
};

} // namespace PHOENIX
