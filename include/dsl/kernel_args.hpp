#pragma once

// B234 subplan 14 (step 4): reusable kernel-argument array builder — the
// "generateKernelArguments" contract for JIT kernels. Turns an emitted
// DslKernel's param/metadata lists into the ordered void** array that feeds
// cuLaunchKernel:
//   - each matrix ParamSpec -> one SlangBuffer ({data ptr, count} by value —
//     the ABI slangc emits for StructuredBuffer<T> on the CUDA target)
//   - a pointer-array ParamSpec (subplan 16 halo kernels) -> one raw 8-byte
//     pointer argument (the device base of the per-subgrid pointer array, T**)
//   - the Arguments ParamSpec -> one SlangBuffer per used vector, stored in
//     `used_vectors` (canonical) order — the emitted `struct Arguments` is a
//     contiguous block of these {ptr,count} pairs.
// Resolvers supply the runtime pointers (matrices from CUDAMatrix /
// raw allocations, vectors from DeviceArguments), keeping this header free of
// any backend dependency. ptrs_ points into this object's stable storage, so
// the KernelArgList must outlive the launch. Move-only; owns no device memory.

#include <algorithm>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

// Slang-emitted StructuredBuffer<T> ABI mirror (16 bytes: data ptr + count,
// passed by value as the kernel parameter).
struct SlangBuffer {
    const void* data = nullptr;
    size_t count = 0;
};

class KernelArgList {
   public:
    using MatrixResolver = std::function<bool( const std::string& name, SlangBuffer& out )>;
    using VectorResolver = std::function<bool( VectorType t, SlangBuffer& out )>;

    KernelArgList() = default;
    KernelArgList( const KernelArgList& ) = delete;
    KernelArgList& operator=( const KernelArgList& ) = delete;
    KernelArgList( KernelArgList&& ) noexcept = default;
    KernelArgList& operator=( KernelArgList&& ) noexcept = default;

    // Throws std::runtime_error when a required binding cannot be resolved.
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
        for ( const ParamSpec& p : kernel.params ) {
            if ( p.is_arguments || p.is_pointer ) continue;
            SlangBuffer b;
            if ( !matrices( p.name, b ) )
                throw std::runtime_error( "KernelArgList: no buffer supplied for matrix '" + p.name + "'" );
            list.matrix_slots_.push_back( b );
        }

        // Raw pointer params (T** pointer arrays): the argument is the pointer
        // value itself, so the resolver's SlangBuffer supplies only the base.
        for ( const ParamSpec& p : kernel.params ) {
            if ( !p.is_pointer ) continue;
            SlangBuffer b;
            if ( !matrices( p.name, b ) )
                throw std::runtime_error( "KernelArgList: no pointer supplied for '" + p.name + "'" );
            list.pointer_slots_.push_back( const_cast<void*>( b.data ) );
        }

        list.args_members_.reserve( kernel.used_vectors.size() );
        for ( VectorType t : kernel.used_vectors ) {
            SlangBuffer b;
            if ( !vectors( t, b ) )
                throw std::runtime_error( std::string( "KernelArgList: no buffer supplied for arguments vector '" )
                                          + vectorTypeName( t ) + "'" );
            list.args_members_.push_back( b );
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

    void** pointers() {
        return ptrs_.empty() ? nullptr : ptrs_.data();
    }
    size_t size() const {
        return ptrs_.size();
    }

   private:
    std::vector<SlangBuffer> matrix_slots_;
    std::vector<void*> pointer_slots_;
    std::vector<SlangBuffer> args_members_;
    std::vector<void*> ptrs_;
};

} // namespace PHOENIX::DSL
