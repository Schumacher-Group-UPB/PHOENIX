#pragma once

/**
 * @file device_arguments.hpp
 * @brief The named-parameter model: a struct of per-type device vectors
 *        (int32/64, float32/64, complex32/64 — the DSL VectorType catalog) plus
 *        a host-side name -> (type, index) map.
 *
 * Kernel code reads parameters as vector loads (`arguments.<type>[index]`); a
 * host-side service syncs values (updateKernelTime for t/dt/t_max).
 *
 * Semantics:
 *  - The host value mirror (`values`) is authoritative; `getParameter` reads it
 *    directly and `syncToDevice()` pushes a copy device-side. Complex params
 *    store (re, im) pairs (2 doubles per element).
 *  - The per-type device Buffers are PersistentDevice: the device side must
 *    survive every kernel launch that reads the vector. They come from an
 *    injected factory so host tests can substitute an in-memory buffer;
 *    production uses Dispatcher::getBuffer.
 *  - Float16 is part of the DSL catalog but not of the runtime param store; a
 *    kernel declaring an unbaked float16 scalar is refused by the caller's
 *    resolver until the runtime datatypes extend to it.
 *  - Buffer growth only happens in createParameter; creating params must occur
 *    before the execution plan is recorded (a reallocation changes the device
 *    addresses a captured graph would read stale).
 *
 * Header-only and host/nvcc-safe (no CUDA API calls).
 */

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

/**
 * @brief Named-parameter store: per-type device vectors plus a name map.
 *
 * Backend-neutral and header-only. Values live host-side until syncToDevice();
 * the device Buffers come from an injected factory so host tests can substitute
 * an in-memory buffer.
 */
class DeviceArguments {
   public:
    using Index        = std::size_t; ///< a parameter's index within its type's vector
    using BufferFactory = std::function<std::unique_ptr<Buffer>( size_t bytes, BufferPersistence flags, const std::string& name )>; ///< injected device-buffer factory

    /**
     * @brief Construct the store around a buffer factory.
     * @param factory  creates the per-type device Buffers (production:
     *                 Dispatcher::getBuffer; tests: an in-memory substitute).
     */
    explicit DeviceArguments( BufferFactory factory )
        : factory_( std::move( factory ) ) {}

    /**
     * @brief Append a slot named `name` of `type` (duplicate names throw) and return
     * its index in that type's vector. The host value starts at `value`
     * (complex: real part, imaginary 0).
     */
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

    /**
     * @brief Real-typed setter; for complex types sets the real part (imaginary 0).
     */
    void setParameter( const std::string& name, double value ) {
        Slot slot = slotOf( name );
        Store& store = storeFor( slot.type );
        store.values[elementBase( slot.index, slot.type )] = value;
        if ( isComplex( slot.type ) ) store.values[elementBase( slot.index, slot.type ) + 1] = 0.0;
        store.dirty = true;
    }

    /**
     * @brief Complex-typed setter (both components; throws for non-complex params).
     */
    void setParameter( const std::string& name, double re, double im ) {
        Slot slot = slotOf( name );
        if ( !isComplex( slot.type ) )
            throw std::logic_error( "DeviceArguments::setParameter(re, im): parameter '" + name + "' is not complex" );
        Store& store = storeFor( slot.type );
        store.values[elementBase( slot.index, slot.type )]     = re;
        store.values[elementBase( slot.index, slot.type ) + 1] = im;
        store.dirty = true;
    }

    /**
     * @brief Host mirror value (complex: real part).
     */
    double getParameter( const std::string& name ) const {
        const Slot slot = slotOf( name );
        return storeFor( slot.type ).values[elementBase( slot.index, slot.type )];
    }

    /**
     * @brief Whether a slot with this name exists.
     */
    bool has( const std::string& name ) const {
        return slots_.count( name ) != 0;
    }

    /**
     * @brief Resolve a slot's type and index; false when the name is unknown.
     */
    bool lookup( const std::string& name, DSL::VectorType& type, Index& index ) const {
        auto it = slots_.find( name );
        if ( it == slots_.end() ) return false;
        type  = it->second.type;
        index = it->second.index;
        return true;
    }

    /**
     * @brief Push every dirty type vector host -> device.
     */
    void syncToDevice() {
        for ( DSL::VectorType t : DSL::kCanonicalVectorOrder ) {
            Store& store = stores_[typeIndex( t )];
            if ( !store.dirty || !store.buffer || store.values.empty() ) continue;
            pack( t, store );
            store.buffer->set();
            store.dirty = false;
        }
    }

    /**
     * @brief Raw device pointer of a type's vector (nullptr when the type has no
     * slots / the device side has not been allocated yet; call syncToDevice
     * before launching).
     */
    const void* devicePtr( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return store.buffer ? store.buffer->devicePtr() : nullptr;
    }

    /**
     * @brief Number of slots of a type.
     */
    std::size_t count( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return elementCount( store.values.size(), type );
    }

   private:
    struct Store {
        std::vector<double> values;        ///< host mirror (complex: re/im pairs)
        std::unique_ptr<Buffer> buffer;    ///< device side (PersistentDevice)
        bool dirty = false;                ///< true when the device copy is stale
    };
    struct Slot {
        DSL::VectorType type; ///< the vector this slot lives in
        Index index;          ///< its index within that vector
    };

    BufferFactory factory_; ///< creates the per-type device buffers
    std::map<std::string, Slot> slots_; ///< name -> (type, index)
    std::array<Store, DSL::kVectorTypeCount> stores_; ///< one Store per DSL VectorType

    /**
     * @brief Index of a VectorType in stores_/kCanonicalVectorOrder.
     */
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

    /**
     * @brief Whether a VectorType stores complex (re, im) pairs.
     */
    static bool isComplex( DSL::VectorType t ) {
        return t == DSL::VectorType::Complex32 || t == DSL::VectorType::Complex64;
    }

    /**
     * @brief Doubles per slot: 2 for complex, 1 otherwise.
     */
    static std::size_t slotWidth( DSL::VectorType t ) {
        return isComplex( t ) ? 2 : 1;
    }

    /**
     * @brief Number of slots represented by `double_count` host doubles.
     */
    static std::size_t elementCount( std::size_t double_count, DSL::VectorType t ) {
        return double_count / slotWidth( t );
    }

    /**
     * @brief Offset in doubles of slot `index` within the host mirror.
     */
    static std::size_t elementBase( Index index, DSL::VectorType t ) {
        return index * slotWidth( t );
    }

    /**
     * @brief The Store for a type (mutable).
     */
    Store& storeFor( DSL::VectorType t ) {
        return stores_[typeIndex( t )];
    }
    /**
     * @brief The Store for a type (const).
     */
    const Store& storeFor( DSL::VectorType t ) const {
        return stores_[typeIndex( t )];
    }

    /**
     * @brief Resolve a name to its slot, throwing when it is unknown.
     */
    Slot slotOf( const std::string& name ) const {
        auto it = slots_.find( name );
        if ( it == slots_.end() )
            throw std::out_of_range( "DeviceArguments: unknown parameter '" + name + "'" );
        return it->second;
    }

    /**
     * @brief (Re)allocate a type's device buffer when its size changed.
     */
    void ensureBuffer( Store& store, DSL::VectorType t ) {
        const std::size_t bytes = store.values.size() * DSL::vectorTypeSize( t );
        if ( store.buffer && store.buffer->sizeBytes() == bytes ) return;
        store.buffer = factory_( bytes, BufferPersistence::PersistentDevice,
                                 std::string( "arguments." ) + DSL::vectorMemberName( t ) );
        store.dirty = true; // (re)created: the full contents must be pushed
    }

    /**
     * @brief Pack the double host mirror into the buffer's host side as typed bytes.
     */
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
