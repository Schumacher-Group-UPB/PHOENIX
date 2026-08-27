#pragma once

#include <cuda_runtime.h> // this header IS CUDA; make that dependency explicit
#include <thrust/device_ptr.h> // thrust::raw_pointer_cast (GET_RAW_PTR)

#include "core/types.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include "misc/timeit.hpp"
#include "misc/bench_sink.hpp"
#include "misc/commandline_io.hpp"

namespace PHOENIX {

// Non-fatal check for the return value of a CUDA runtime call. Matches the
// reporting style already used for cudaMalloc in BufferCUDA::devicePtr():
// prints one prettyPrint'ed error line and carries on, so a failed copy or
// free is visible instead of silently corrupting the run. `what` should name
// the call and, where available, the buffer/context it belongs to.
// Returns true on success so callers can branch if they want to.
inline bool checkCudaError( cudaError_t err, const std::string& what ) {
    if ( err == cudaSuccess )
        return true;
    std::cout << PHOENIX::CLIO::prettyPrint( what + " failed: " + cudaGetErrorString( err ), PHOENIX::CLIO::Control::Error ) << std::endl;
    return false;
}

} // namespace PHOENIX

// Macro to copy to contents of the buffers into shared memory. The threads can then use threadIdx.x to access the shared memory.
#define BUFFER_TO_SHARED()                                                                              \
    extern __shared__ Type::complex input_wf[];                                                         \
    /* Only thead 0 of the block copies the data to shared memory */                                    \
    Type::uint32 bd = blockDim.x;                                                                       \
    Type::uint32 number_of_elements = 3 * bd + 6;                                                       \
    /* Copy the elements from current index of threadIdx.x = 0 (which is i) - subgrid_row_offset */     \
    /* Each Thread loads three elements*/                                                               \
    Type::uint32 tid = threadIdx.x;                                                                     \
    input_wf[tid] = io.in_wf_plus[i - args.p.subgrid_row_offset];                                       \
    input_wf[tid + bd] = io.in_wf_plus[i];                                                              \
    input_wf[tid + 2 * bd] = io.in_wf_plus[i + args.p.subgrid_row_offset];                              \
    /* Threads zero also loads the left border */                                                       \
    if ( threadIdx.x == 0 ) {                                                                           \
        /* Left Border */                                                                               \
        input_wf[0] = io.in_wf_plus[i - args.p.subgrid_row_offset - 1];                                 \
        input_wf[1] = io.in_wf_plus[i - 1];                                                             \
        input_wf[2] = io.in_wf_plus[i + args.p.subgrid_row_offset - 1];                                 \
    }                                                                                                   \
    /* Threads zero also loads the right border */                                                      \
    if ( threadIdx.x == bd - 1 ) { /* Right Border */                                                   \
        input_wf[number_of_elements - 3] = io.in_wf_plus[i - args.p.subgrid_row_offset + 1];            \
        input_wf[number_of_elements - 2] = io.in_wf_plus[i + 1];                                        \
        input_wf[number_of_elements - 1] = io.in_wf_plus[i + args.p.subgrid_row_offset + 1];            \
    } /* Shared index equivalent to "i" */                                                              \
    Type::uint32 si = threadIdx.x + bd;                                                                 \
    __syncthreads();

    // If the GPU is used, overwrite the current index with the gpu thread index.
    #define GENERATE_SUBGRID_INDEX( i, ch )                                           \
        i = blockIdx.x * blockDim.x + threadIdx.x;                                    \
        if ( i >= ( args.p.subgrid_N_c + 2 * ch ) * ( args.p.subgrid_N_r + 2 * ch ) ) \
            return;                                                                   \
        Type::uint32 r = i / ( args.p.subgrid_N_c + 2 * ch );                         \
        Type::uint32 c = i % ( args.p.subgrid_N_c + 2 * ch );                         \
        i = ( args.p.subgrid_row_offset ) * ( r + args.p.halo_size - ch ) + args.p.halo_size - ch + c;
    #define GENERATE_THREAD_INDEX( N )                 \
        int i = blockIdx.x * blockDim.x + threadIdx.x; \
        if ( i >= N )                                  \
            return;
    #define GET_THREAD_INDEX( i, N )               \
        i = blockIdx.x * blockDim.x + threadIdx.x; \
        if ( i >= N )                              \
            return;

    #define LOCAL_SHARE_STRUCT( T, in, out ) \
        __shared__ T out;                    \
        if ( threadIdx.x == 0 ) {            \
            out = in;                        \
        }                                    \
        __syncthreads();

// Helper to retrieve the raw device pointer.
#define GET_RAW_PTR( vec ) thrust::raw_pointer_cast( vec.data() )

    // Execudes a CUDA Command, checks for the latest error and prints it
    // This is technically not a requirement, but usually good practice
    #define CHECK_CUDA_ERROR( func, msg )                             \
        {                                                             \
            func;                                                     \
            cudaError_t err = cudaGetLastError();                     \
            if ( err != cudaSuccess ) {                               \
                printf( "%s: %s\n", msg, cudaGetErrorString( err ) ); \
            }                                                         \
        }

    // Calls a Kernel and also checks for errors.
    // The Kernel call requires a name and a grid and block size that
    // are not further passed to the actual compute Kernel. Instead, they
    // are used as launch parameters and for debugging.
    // Don't use shared_mem_size for now, as it is not used and will result in large grids crashing the kernel launch.
    //size_t shared_mem_size = sizeof( Type::complex ) * ( 2 * system.p.subgrid_row_offset + system.block_size + 1 );

    // Benchmarking-aware kernel launches. When a benchmark sink is installed on
    // this thread (Solver::iterate with benchmarking active) the kernel is
    // wrapped in sink begin/end (CUDA events on the launch stream); otherwise it
    // launches directly. Works for both subgrid kernels and full kernels, inside
    // and outside a recorded plan, and in any class (Solver or DeviceMatrix).
    // One cudaDeviceSynchronize + drain happens per step via Solver::benchFlush.
    #define CALL_SUBGRID_KERNEL( func, name, grid, block, stream, ... )                  \
        {                                                                                 \
            if ( PHOENIX::Bench::active() ) {                                             \
                PHOENIX::Bench::current()->begin( name );                                 \
                func<<<grid, block, 0, stream>>>( 0, __VA_ARGS__ );                       \
                PHOENIX::Bench::current()->end();                                         \
            } else {                                                                      \
                func<<<grid, block, 0, stream>>>( 0, __VA_ARGS__ );                       \
            }                                                                             \
        }
    #define CALL_FULL_KERNEL( func, name, grid, block, stream, ... )                      \
        {                                                                                 \
            if ( PHOENIX::Bench::active() ) {                                             \
                PHOENIX::Bench::current()->begin( name );                                 \
                func<<<grid, block, 0, stream>>>( 0, __VA_ARGS__ );                       \
                PHOENIX::Bench::current()->end();                                         \
            } else {                                                                      \
                func<<<grid, block, 0, stream>>>( 0, __VA_ARGS__ );                       \
            }                                                                             \
        }

// Swaps symbols a and b
#define swap_symbol( a, b ) \
    {                       \
        auto tmp = a;       \
        a = b;              \
        b = tmp;            \
    }

// CUDA Specific Alloc and Free
    #define DEVICE_ALLOC( ptr, size, name ) \
        { CHECK_CUDA_ERROR( cudaMalloc( (void **)&ptr, size ), name ); }
    #define MEMCOPY_TO_DEVICE( dst, src, size, name ) \
        { CHECK_CUDA_ERROR( cudaMemcpy( dst, src, size, cudaMemcpyHostToDevice ), name ); }
    #define MEMCOPY_FROM_DEVICE( dst, src, size, name ) \
        { CHECK_CUDA_ERROR( cudaMemcpy( dst, src, size, cudaMemcpyDeviceToHost ), name ); }
    #define SYMBOL_TO_DEVICE( dest, source, size, name ) \
        { CHECK_CUDA_ERROR( cudaMemcpyToSymbol( dest, source, size ), name ); }
    #define SYMBOL_TO_HOST( dest, source, size, name ) \
        { CHECK_CUDA_ERROR( cudaMemcpyFromSymbol( dest, source, size ), name ); }
    #define DEVICE_FREE( ptr, name ) \
        { CHECK_CUDA_ERROR( cudaFree( ptr ), name ); }
