#pragma once

/**
 * @file kernel_args.hpp
 * @brief Reusable kernel-argument array builder for JIT kernels.
 *
 * One matrix ParamSpec becomes a by-value SlangBuffer, the ABI slangc emits for
 * `StructuredBuffer<T>` on CUDA; a pointer-array ParamSpec becomes one raw 8-byte
 * device address; and the Arguments ParamSpec becomes one SlangBuffer per used
 * vector, in `used_vectors` order.
 *
 * Resolvers supply the runtime pointers, keeping this header free of backend
 * dependencies. pointers() aims into this object's storage, so the KernelArgList
 * must outlive the launch. Move-only; owns no device memory.
 */

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Slang-emitted StructuredBuffer<T> ABI mirror.
 *
 * 16 bytes: data pointer plus element count, passed by value as the kernel
 * parameter.
 */
struct SlangBuffer {
    const void* data = nullptr; ///< device data pointer.
    size_t count = 0;           ///< element count.
    size_t actual_elem_bytes = 0; ///< Actual element size in bytes of the device data; 0 means unknown and skips the cross-check. When nonzero, KernelArgList::make verifies it against the kernel binding's resolved DSL type, which catches a precision mismatch such as a complex32 binding handed a complex64 buffer.
};

/**
 * @brief Ordered `void**` argument block for one kernel launch.
 *
 * Built by make(); owns the resolved buffers and exposes both the positional
 * pointer array the CUDA path uses and the name-keyed bindings a descriptor-based
 * backend needs.
 */
class KernelArgList {
   public:
    /**
     * @brief Resolves a matrix / pointer-array name to its runtime buffer.
     */
    using MatrixResolver = std::function<bool( const std::string& name, SlangBuffer& out )>;
    /**
     * @brief Resolves an Arguments vector type to its runtime buffer.
     */
    using VectorResolver = std::function<bool( VectorType t, SlangBuffer& out )>;

    /**
     * @brief One resolved binding, keyed by the name the kernel knows it by.
     *
     * The CUDA path never needs it — it hands the kernel a positional block — but a
     * descriptor-based backend must write each buffer into the slot slangc's
     * reflection assigned to that name. Arguments members appear as
     * "arguments.<member>", matching the reflection and the emitted struct.
     */
    struct NamedBuffer {
        std::string name;    ///< kernel-visible binding name.
        SlangBuffer buffer;  ///< the resolved buffer / address.
        bool is_pointer = false; ///< a raw device address (Ptr<Ptr<T>>), not a buffer
    };

    /**
     * @brief Construct an empty argument list.
     */
    KernelArgList() = default;
    /**
     * @brief Deleted copy constructor.
     */
    KernelArgList( const KernelArgList& ) = delete;
    /**
     * @brief Deleted copy assignment.
     * @return [KernelArgList&] Reference to this object; not available.
     */
    KernelArgList& operator=( const KernelArgList& ) = delete;
    /**
     * @brief Move-construct, taking ownership of @p other's storage.
     */
    KernelArgList( KernelArgList&& ) noexcept = default;
    /**
     * @brief Move-assign, replacing this list's storage.
     * @return [KernelArgList&] Reference to this object.
     */
    KernelArgList& operator=( KernelArgList&& ) noexcept = default;

    /**
     * @brief Builds the argument list for @p kernel.
     * Every slot vector is reserved up front because ptrs_ points into them.
     * @param[in] kernel [const DslKernel&] Kernel whose params, bindings and used vectors define the argument order.
     * @param[in] matrices [const MatrixResolver&] Resolves matrix and pointer-array names to buffers.
     * @param[in] vectors [const VectorResolver&] Resolves Arguments vector types to buffers.
     * @throws std::runtime_error When a resolver returns false for a required name or type, or a matrix buffer's element size differs from the binding's resolved type.
     * @return [KernelArgList] The resolved argument list.
     */
    static KernelArgList make( const DslKernel& kernel, const MatrixResolver& matrices,
                               const VectorResolver& vectors ) {
        KernelArgList list;
        const size_t n_matrices = static_cast<size_t>(
            std::count_if( kernel.params.begin(), kernel.params.end(),
                           []( const ParamSpec& p ) { return !p.is_arguments && !p.is_pointer; } ) );
        const size_t n_pointers = static_cast<size_t>(
            std::count_if( kernel.params.begin(), kernel.params.end(),
                           []( const ParamSpec& p ) { return p.is_pointer; } ) );

        list.matrix_slots_.reserve( n_matrices );
        list.pointer_slots_.reserve( n_pointers );
        list.args_members_.reserve( kernel.used_vectors.size() );

        std::map<std::string, VectorType> binding_type;
        for ( const Binding& b : kernel.bindings )
            if ( b.is_matrix ) binding_type[b.name] = b.selected;

        for ( const ParamSpec& p : kernel.params ) {
            if ( p.is_arguments || p.is_pointer ) continue;
            SlangBuffer b;
            if ( !matrices( p.name, b ) )
                throw std::runtime_error( "KernelArgList: no buffer supplied for matrix '" + p.name + "'" );
            if ( b.actual_elem_bytes != 0 ) {
                const auto bt = binding_type.find( p.name );
                if ( bt != binding_type.end() && b.actual_elem_bytes != vectorTypeSize( bt->second ) )
                    throw std::runtime_error( "KernelArgList: binding '" + p.name + "' element size "
                                              + std::to_string( b.actual_elem_bytes ) + " != kernel-expected "
                                              + std::to_string( vectorTypeSize( bt->second ) ) );
            }
            list.matrix_slots_.push_back( b );
            list.named_.push_back( NamedBuffer{ p.name, b, false } );
        }

        for ( const ParamSpec& p : kernel.params ) {
            if ( !p.is_pointer ) continue;
            SlangBuffer b;
            if ( !matrices( p.name, b ) )
                throw std::runtime_error( "KernelArgList: no pointer supplied for '" + p.name + "'" );
            list.pointer_slots_.push_back( const_cast<void*>( b.data ) );
            list.named_.push_back( NamedBuffer{ p.name, b, true } );
        }

        list.args_members_.reserve( kernel.used_vectors.size() );
        for ( VectorType t : kernel.used_vectors ) {
            SlangBuffer b;
            if ( !vectors( t, b ) )
                throw std::runtime_error( std::string( "KernelArgList: no buffer supplied for arguments vector '" )
                                          + vectorTypeName( t ) + "'" );
            list.args_members_.push_back( AbiBuffer{ b.data, b.count } );
            list.named_.push_back(
                NamedBuffer{ std::string( "arguments." ) + vectorMemberName( t ), b, false } );
        }

        list.ptrs_.reserve( kernel.params.size() );
        size_t mi = 0, pi = 0;
        for ( const ParamSpec& p : kernel.params ) {
            if ( p.is_arguments )
                list.ptrs_.push_back( list.args_members_.data() );
            else if ( p.is_pointer )
                list.ptrs_.push_back( &list.pointer_slots_[pi++] );
            else {
                list.ptrs_.push_back( &list.matrix_slots_[mi] );
                ++mi;
            }
        }
        return list;
    }

    /**
     * @brief The positional argument block for the launch (nullptr when empty).
     * @return [void**] Pointer to the arguments in kernel parameter order, or nullptr when the list is empty; valid while this object lives.
     */
    void** pointers() {
        return ptrs_.empty() ? nullptr : ptrs_.data();
    }
    /**
     * @brief Resolved bindings by kernel-visible name (see NamedBuffer).
     * @return [const std::vector<NamedBuffer>&] One entry per matrix, pointer array and Arguments member.
     */
    const std::vector<NamedBuffer>& named() const {
        return named_;
    }
    /**
     * @brief Number of positional arguments.
     * @return [size_t] Count of positional arguments, one per kernel parameter.
     */
    size_t size() const {
        return ptrs_.size();
    }

   private:
    /**
     * @brief The 16-byte ABI mirror of slangc's StructuredBuffer param.
     *
     * Used for the Arguments vector block, which must keep a 16-byte stride; the
     * 24-byte SlangBuffer would misalign every pair after the first.
     */
    struct AbiBuffer {
        const void* data; ///< device data pointer.
        size_t count;     ///< element count.
    };
    std::vector<NamedBuffer> named_;        ///< resolved bindings by kernel-visible name.
    std::vector<SlangBuffer> matrix_slots_; ///< stable matrix-slot storage the ptrs point into.
    std::vector<void*> pointer_slots_;      ///< stable pointer-array slot storage.
    std::vector<AbiBuffer> args_members_;   ///< the Arguments struct's contiguous ABI pairs.
    std::vector<void*> ptrs_;               ///< positional argument block.
};

}
