#pragma once

/**
 * @file device_arguments.hpp
 * @brief Named-parameter store: per-type device vectors plus a host name -> (type, index) map.
 *
 * Kernel code reads parameters as vector loads, `arguments.<type>[index]`. Header-only and
 * host/nvcc-safe.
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
 * @note Values live host-side until syncToDevice(). The device Buffers are PersistentDevice
 * and come from an injected factory, so host tests can substitute an in-memory buffer.
 */
class DeviceArguments {
   public:
    /**
     * @brief Index of a parameter within its type's vector.
     */
    using Index        = std::size_t; ///< a parameter's index within its type's vector
    /**
     * @brief Creates a device Buffer of the given size, persistence and name.
     */
    using BufferFactory = std::function<std::unique_ptr<Buffer>( size_t bytes, BufferPersistence flags, const std::string& name )>; ///< injected device-buffer factory

    /**
     * @brief Constructs the store around @p factory, which creates the per-type device Buffers.
     * @param[in] factory [BufferFactory] Creates the per-type device buffers.
     */
    explicit DeviceArguments( BufferFactory factory )
        : factory_( std::move( factory ) ) {}

    /**
     * @brief Appends a slot named @p name of @p type and returns its index in that vector.
     * @param[in] name [const std::string&] Unique parameter name.
     * @param[in] type [DSL::VectorType] DSL vector type the parameter lives in.
     * @param[in] value [double] Initial real value; defaults to 0.
     * @throws std::logic_error when @p name already exists.
     * @return [Index] Position of the new slot within its type's vector.
     * @note The host value starts at @p value, with a zero imaginary part for complex types.
     * Buffer growth happens here only, so create parameters before the execution plan is
     * recorded: a reallocation would leave a captured graph reading stale addresses.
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
     * @brief Real-typed setter; for complex types it sets the real part and zeroes the imaginary.
     * @param[in] name [const std::string&] Existing parameter name.
     * @param[in] value [double] New value.
     */
    void setParameter( const std::string& name, double value ) {
        Slot slot = slotOf( name );
        Store& store = storeFor( slot.type );
        store.values[elementBase( slot.index, slot.type )] = value;
        if ( isComplex( slot.type ) ) store.values[elementBase( slot.index, slot.type ) + 1] = 0.0;
        store.dirty = true;
    }

    /**
     * @brief Complex setter for both components; throws for a non-complex parameter.
     * @param[in] name [const std::string&] Existing complex parameter name.
     * @param[in] re [double] New real part.
     * @param[in] im [double] New imaginary part.
     * @throws std::logic_error when the parameter is not a complex type.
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
     * @brief Host mirror value; for a complex parameter, its real part.
     * @param[in] name [const std::string&] Existing parameter name.
     * @return [double] Current host value.
     */
    double getParameter( const std::string& name ) const {
        const Slot slot = slotOf( name );
        return storeFor( slot.type ).values[elementBase( slot.index, slot.type )];
    }

    /**
     * @brief Whether a slot with this name exists.
     * @param[in] name [const std::string&] Parameter name.
     * @return [bool] true when the slot exists.
     */
    bool has( const std::string& name ) const {
        return slots_.count( name ) != 0;
    }

    /**
     * @brief Resolves a slot's type and index; false when the name is unknown.
     * @param[in] name [const std::string&] Parameter name.
     * @param[in,out] type [DSL::VectorType&] Receives the slot's vector type; untouched when unknown.
     * @param[in,out] index [Index&] Receives the slot's index within that vector; untouched when unknown.
     * @return [bool] true when the name is known.
     */
    bool lookup( const std::string& name, DSL::VectorType& type, Index& index ) const {
        auto it = slots_.find( name );
        if ( it == slots_.end() ) return false;
        type  = it->second.type;
        index = it->second.index;
        return true;
    }

    /**
     * @brief Pushes every dirty type vector host -> device.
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
     * @brief Raw device pointer of a type's vector, or nullptr when it is not allocated.
     * @param[in] type [DSL::VectorType] Vector type to query.
     * @return [const void*] Device pointer, or nullptr.
     * @note Call syncToDevice() before launching.
     */
    const void* devicePtr( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return store.buffer ? store.buffer->devicePtr() : nullptr;
    }

    /**
     * @brief Device address of a type's vector, or 0 when it is not allocated.
     * @param[in] type [DSL::VectorType] Vector type to query.
     * @return [DeviceAddress] Device address a kernel argument list carries; valid on every backend, unlike devicePtr().
     * @note Call syncToDevice() before launching.
     */
    DeviceAddress deviceAddress( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return store.buffer ? store.buffer->deviceAddress() : 0;
    }

    /**
     * @brief Number of slots of a type.
     * @param[in] type [DSL::VectorType] Vector type to query.
     * @return [std::size_t] Slot count.
     */
    std::size_t count( DSL::VectorType type ) const {
        const Store& store = storeFor( type );
        return elementCount( store.values.size(), type );
    }

   private:
    /**
     * @brief Per-type storage: host mirror, device buffer and staleness flag.
     */
    struct Store {
        std::vector<double> values;        ///< host mirror (complex: re/im pairs)
        std::unique_ptr<Buffer> buffer;    ///< device side (PersistentDevice)
        bool dirty = false;                ///< true when the device copy is stale
    };
    /**
     * @brief Location of a named parameter: its vector type and index within it.
     */
    struct Slot {
        DSL::VectorType type; ///< the vector this slot lives in
        Index index;          ///< its index within that vector
    };

    BufferFactory factory_; ///< creates the per-type device buffers
    std::map<std::string, Slot> slots_; ///< name -> (type, index)
    std::array<Store, DSL::kVectorTypeCount> stores_; ///< one Store per DSL VectorType

    /**
     * @brief Index of a VectorType in stores_/kCanonicalVectorOrder.
     * The switch order must match DSL::kCanonicalVectorOrder in kernel_format.hpp.
     * @param[in] t [DSL::VectorType] Vector type to map.
     * @return [std::size_t] Position in the canonical vector order.
     */
    static std::size_t typeIndex( DSL::VectorType t ) {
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
     * @param[in] t [DSL::VectorType] Vector type to test.
     * @return [bool] true for complex types.
     */
    static bool isComplex( DSL::VectorType t ) {
        return t == DSL::VectorType::Complex32 || t == DSL::VectorType::Complex64;
    }

    /**
     * @brief Doubles per slot: 2 for complex, 1 otherwise.
     * @param[in] t [DSL::VectorType] Vector type to query.
     * @return [std::size_t] Slot width in doubles.
     */
    static std::size_t slotWidth( DSL::VectorType t ) {
        return isComplex( t ) ? 2 : 1;
    }

    /**
     * @brief Number of slots represented by @p double_count host doubles.
     * @param[in] double_count [std::size_t] Length of the host mirror in doubles.
     * @param[in] t [DSL::VectorType] Vector type of the mirror.
     * @return [std::size_t] Slot count.
     */
    static std::size_t elementCount( std::size_t double_count, DSL::VectorType t ) {
        return double_count / slotWidth( t );
    }

    /**
     * @brief Offset in doubles of slot @p index within the host mirror.
     * @param[in] index [Index] Slot index within its type.
     * @param[in] t [DSL::VectorType] Vector type of the slot.
     * @return [std::size_t] Offset in doubles.
     */
    static std::size_t elementBase( Index index, DSL::VectorType t ) {
        return index * slotWidth( t );
    }

    /**
     * @brief The Store for a type (mutable).
     * @param[in] t [DSL::VectorType] Vector type to look up.
     * @return [Store&] Mutable store.
     */
    Store& storeFor( DSL::VectorType t ) {
        return stores_[typeIndex( t )];
    }
    /**
     * @brief The Store for a type (const).
     * @param[in] t [DSL::VectorType] Vector type to look up.
     * @return [const Store&] Read-only store.
     */
    const Store& storeFor( DSL::VectorType t ) const {
        return stores_[typeIndex( t )];
    }

    /**
     * @brief Resolves a name to its slot.
     * @param[in] name [const std::string&] Parameter name.
     * @throws std::out_of_range when @p name is not a known parameter.
     * @return [Slot] Vector type and index of the parameter.
     */
    Slot slotOf( const std::string& name ) const {
        auto it = slots_.find( name );
        if ( it == slots_.end() )
            throw std::out_of_range( "DeviceArguments: unknown parameter '" + name + "'" );
        return it->second;
    }

    /**
     * @brief (Re)allocates a type's device buffer when its size changed.
     * @param[in,out] store [Store&] Store whose buffer is reallocated; marked dirty on reallocation.
     * @param[in] t [DSL::VectorType] Vector type that determines the element size.
     */
    void ensureBuffer( Store& store, DSL::VectorType t ) {
        const std::size_t bytes = store.values.size() * DSL::vectorTypeSize( t );
        if ( store.buffer && store.buffer->sizeBytes() == bytes ) return;
        store.buffer = factory_( bytes, BufferPersistence::PersistentDevice,
                                 std::string( "arguments." ) + DSL::vectorMemberName( t ) );
        store.dirty = true;
    }

    /**
     * @brief Packs the double host mirror into the buffer's host side as typed bytes.
     * @param[in] t [DSL::VectorType] Vector type that selects the byte layout.
     * @param[in,out] store [Store&] Store whose host mirror is packed; marked dirty.
     * @note Float16 is in the DSL catalog but not in the runtime parameter store, so it
     * packs nothing.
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
                break;
        }
    }
};

}
