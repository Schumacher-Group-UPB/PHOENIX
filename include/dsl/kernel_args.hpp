#pragma once

/**
 * @file kernel_args.hpp
 * @brief Reusable kernel-argument array builder for JIT kernels.
 *
 * Turns an emitted DslKernel's param/metadata lists into the ordered `void**`
 * array that feeds the launcher:
 *   - each matrix ParamSpec -> one SlangBuffer ({data ptr, count} by value —
 *     the ABI slangc emits for StructuredBuffer<T> on the CUDA target)
 *   - a pointer-array ParamSpec (halo kernels) -> one raw 8-byte pointer
 *     argument (the device base of the per-subgrid pointer array, T**)
 *   - the Arguments ParamSpec -> one SlangBuffer per used vector, stored in
 *     `used_vectors` (canonical) order — the emitted `struct Arguments` is a
 *     contiguous block of these {ptr,count} pairs.
 *
 * Resolvers supply the runtime pointers (matrices from DeviceMatrix / raw
 * allocations, vectors from DeviceArguments), keeping this header free of any
 * backend dependency. `pointers()` points into this object's stable storage, so
 * the KernelArgList must outlive the launch. Move-only; owns no device memory.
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
 * 16 bytes (data ptr + count) passed by value as the kernel parameter.
 */
struct SlangBuffer {
    const void* data = nullptr; ///< device data pointer.
    size_t count = 0;           ///< element count.
    /**
     * @brief Optional actual element size in bytes of the buffer's device data. 0 =
     * "unknown, skip the cross-check". When nonzero, KernelArgList::make
     * verifies it matches the kernel binding's resolved DSL type — a runtime
     * guard against precision mismatches (e.g. a complex32 kernel binding
     * handed a complex64 buffer). Populated by the DeviceMatrix /
     * TaggedDeviceBuffer binding sites.
     */
    size_t actual_elem_bytes = 0;
};

/**
 * @brief Ordered `void**` argument block for one kernel launch.
 *
 * Built by make(); owns the resolved buffers and exposes both the positional
 * pointer array (`pointers()`) the CUDA path uses and the name-keyed bindings
 * (`named()`) a descriptor-based backend needs.
 */
class KernelArgList {
   public:
    /** @brief Resolves a matrix / pointer-array name to its runtime buffer. */
    using MatrixResolver = std::function<bool( const std::string& name, SlangBuffer& out )>;
    /** @brief Resolves an Arguments vector type to its runtime buffer. */
    using VectorResolver = std::function<bool( VectorType t, SlangBuffer& out )>;

    /**
     * @brief One resolved binding, keyed by the name the KERNEL knows it by.
     *
     * The CUDA path never needs this — it hands the kernel a positional void**
     * block — but a descriptor-based backend cannot use positions: it must write
     * each buffer into the descriptor slot slangc's reflection assigned to that
     * NAME. Arguments members appear as "arguments.<member>", matching how the
     * reflection (and the emitted struct) names them.
     */
    struct NamedBuffer {
        std::string name;    ///< kernel-visible binding name.
        SlangBuffer buffer;  ///< the resolved buffer / address.
        bool is_pointer = false; ///< a raw device address (Ptr<Ptr<T>>), not a buffer
    };

    /** @brief Construct an empty argument list. */
    KernelArgList() = default;
    /** @brief Deleted copy constructor. */
    KernelArgList( const KernelArgList& ) = delete;
    /** @brief Deleted copy assignment. */
    KernelArgList& operator=( const KernelArgList& ) = delete;
    /** @brief Move-construct, taking ownership of @p other's storage. */
    KernelArgList( KernelArgList&& ) noexcept = default;
    /** @brief Move-assign, replacing this list's storage. */
    KernelArgList& operator=( KernelArgList&& ) noexcept = default;

    /**
     * @brief Build the argument list for @p kernel.
     * @param kernel   the emitted kernel whose params are resolved.
     * @param matrices resolves matrix / pointer-array names to buffers.
     * @param vectors  resolves Arguments vector types to buffers.
     * @return the resolved argument list.
     * @throws std::runtime_error when a required binding cannot be resolved or a
     *         buffer's element size disagrees with the kernel's binding type.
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

        // Reserve so the slot addresses stay stable while ptrs_ is built.
        list.matrix_slots_.reserve( n_matrices );
        list.pointer_slots_.reserve( n_pointers );
        list.args_members_.reserve( kernel.used_vectors.size() );

        // Matrix slots first (in params order) so their addresses stay stable;
        // the ptrs array points into matrix_slots_ / pointer_slots_ /
        // args_members_.
        std::map<std::string, VectorType> binding_type; // name -> resolved DSL element type
        for ( const Binding& b : kernel.bindings )
            if ( b.is_matrix ) binding_type[b.name] = b.selected;

        for ( const ParamSpec& p : kernel.params ) {
            if ( p.is_arguments || p.is_pointer ) continue;
            SlangBuffer b;
            if ( !matrices( p.name, b ) )
                throw std::runtime_error( "KernelArgList: no buffer supplied for matrix '" + p.name + "'" );
            // Cross-check the buffer's actual element size against the kernel's
            // resolved binding type when the caller knew it (actual_elem_bytes
            // != 0). A mismatch means the buffer's device precision does not
            // match the kernel's resolution — e.g. an "always fp64" kernel
            // binding handed a demoted fp32 matrix, or a fp64 staging buffer
            // bound to a fp32 kernel.
            if ( b.actual_elem_bytes != 0 ) {
                const auto bt = binding_type.find( p.name );
                if ( bt != binding_type.end() && b.actual_elem_bytes != vectorTypeSize( bt->second ) )
                    throw std::runtime_error( "KernelArgList: binding '" + p.name + "' element size "
                                              + std::to_string( b.actual_elem_bytes ) + " != kernel-expected "
                                              + std::to_string( vectorTypeSize( bt->second ) ) );
            }
            list.matrix_slots_.push_back( b );
            list.named_.push_back( NamedBuffer{ p.name, b, /*is_pointer*/ false } );
        }

        // Raw pointer params (T** pointer arrays): the argument is the pointer
        // value itself, so the resolver's SlangBuffer supplies only the base.
        for ( const ParamSpec& p : kernel.params ) {
            if ( !p.is_pointer ) continue;
            SlangBuffer b;
            if ( !matrices( p.name, b ) )
                throw std::runtime_error( "KernelArgList: no pointer supplied for '" + p.name + "'" );
            list.pointer_slots_.push_back( const_cast<void*>( b.data ) );
            list.named_.push_back( NamedBuffer{ p.name, b, /*is_pointer*/ true } );
        }

        list.args_members_.reserve( kernel.used_vectors.size() );
        for ( VectorType t : kernel.used_vectors ) {
            SlangBuffer b;
            if ( !vectors( t, b ) )
                throw std::runtime_error( std::string( "KernelArgList: no buffer supplied for arguments vector '" )
                                          + vectorTypeName( t ) + "'" );
            // The Arguments vector block is a contiguous run of 16-byte
            // {data, count} ABI pairs (the emitted `struct Arguments`); the
            // caller-supplied SlangBuffer's `actual_elem_bytes` tag is metadata
            // for the matrix cross-check and must NOT be copied into the block
            // (it would misalign every pair after the first).
            list.args_members_.push_back( AbiBuffer{ b.data, b.count } );
            list.named_.push_back(
                NamedBuffer{ std::string( "arguments." ) + vectorMemberName( t ), b, /*is_pointer*/ false } );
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

    /** @brief The positional argument block for the launch (nullptr when empty). */
    void** pointers() {
        return ptrs_.empty() ? nullptr : ptrs_.data();
    }
    /** @brief Resolved bindings by kernel-visible name (see NamedBuffer). */
    const std::vector<NamedBuffer>& named() const {
        return named_;
    }
    /** @brief Number of positional arguments. */
    size_t size() const {
        return ptrs_.size();
    }

   private:
    /**
     * @brief The 16-byte ABI mirror of slangc's StructuredBuffer param.
     *
     * Used for the matrix slots AND the Arguments vector block. SlangBuffer
     * carries extra cross-check metadata (actual_elem_bytes) and is therefore 24
     * bytes — only the leading ABI pair is ever handed to the kernel, so the
     * vector block must be stored as AbiBuffer to keep its 16-byte stride.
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

} // namespace PHOENIX::DSL
