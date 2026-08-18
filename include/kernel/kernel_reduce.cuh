#pragma once
#include "cuda/typedef.cuh"
#include "cuda/cuda_macro.cuh"

#include <limits>

namespace PHOENIX::Kernel::Reduce {

// Reduction kernels (subplan 07). Plain CUDA now, but shaped for DSL
// re-expression (subplan 16, D-33): block reduction via shared memory, two
// passes per reduction (one partial per block, then a single-block finish).
// Both passes use a fixed block size and a fixed binary-tree order, so a given
// input always yields the same result (deterministic single-backend reduction).

constexpr Type::uint32 kReduceBlockSize = 256;

// Element-wise maps applied before the sum reduction. The accumulator type is
// the map's result type: norm maps T -> abs2 (real), plain sum maps T -> T.
struct MapAbs2 {
    template <typename T>
    PHOENIX_HOST_DEVICE Type::real operator()( const T& x ) const {
        return CUDA::abs2( x );
    }
};

struct MapIdentity {
    template <typename T>
    PHOENIX_HOST_DEVICE T operator()( const T& x ) const {
        return x;
    }
};

// Block-combine functors (used by blockReduce below; kept as plain functors so
// the DSL phase can re-express them verbatim).
template <typename Acc>
struct AddOp {
    PHOENIX_HOST_DEVICE Acc operator()( Acc a, Acc b ) const {
        return a + b;
    }
};

struct MinMax {
    Type::real lo;
    Type::real hi;
};

struct MinMaxOp {
    PHOENIX_HOST_DEVICE MinMax operator()( MinMax a, MinMax b ) const {
        return MinMax{ CUDA::min( a.lo, b.lo ), CUDA::max( a.hi, b.hi ) };
    }
};

// Deterministic in-block tree reduction over shared memory. Fixed order
// (binary halving) and fixed block size (kReduceBlockSize) -> reproducible
// single-backend results regardless of launch configuration.
template <typename Acc, typename Combine>
PHOENIX_DEVICE PHOENIX_INLINE Acc blockReduce( Acc local, Combine combine ) {
    __shared__ Acc sdata[kReduceBlockSize];
    sdata[threadIdx.x] = local;
    __syncthreads();
    for ( Type::uint32 s = kReduceBlockSize / 2; s > 0; s >>= 1 ) {
        if ( threadIdx.x < s )
            sdata[threadIdx.x] = combine( sdata[threadIdx.x], sdata[threadIdx.x + s] );
        __syncthreads();
    }
    return sdata[0];
}

// ---- Sum family (norm + plain sum; Map selects the pre-reduction transform) ----

// Pass 1: one thread per element; each block reduces its slice to one partial.
template <typename T, typename Acc, typename Map>
PHOENIX_GLOBAL void reduce_sum_blocks( int i, const T* data, Acc* partials, Type::uint32 count ) {
    GET_THREAD_INDEX( i, count );

    const Acc local = static_cast<Acc>( Map{}( data[i] ) );
    const Acc block = blockReduce( local, AddOp<Acc>{} );
    if ( threadIdx.x == 0 ) partials[blockIdx.x] = block;
}

// Pass 2: a single block reduces the per-block partials.
template <typename Acc>
PHOENIX_GLOBAL void reduce_sum_finish( int i, const Acc* partials, Acc* out, Type::uint32 num_partials ) {
    Acc local = Acc( 0 );
    for ( int j = threadIdx.x; j < (int)num_partials; j += (int)blockDim.x )
        local += partials[j];
    const Acc result = blockReduce( local, AddOp<Acc>{} );
    if ( threadIdx.x == 0 ) out[0] = result;
}

// ---- Extrema family (min/max of abs2) ----

// Pass 1: one thread per element; each block reduces its slice to one MinMax.
template <typename T>
PHOENIX_GLOBAL void reduce_extrema_blocks( int i, const T* data, MinMax* partials, Type::uint32 count ) {
    GET_THREAD_INDEX( i, count );

    const Type::real v   = CUDA::abs2( data[i] );
    const MinMax    local{ v, v };
    const MinMax    block = blockReduce( local, MinMaxOp{} );
    if ( threadIdx.x == 0 ) partials[blockIdx.x] = block;
}

// Pass 2: a single block reduces the per-block partials.
PHOENIX_GLOBAL PHOENIX_COMPILER_SPECIFIC void reduce_extrema_finish( int i, const MinMax* partials, MinMax* out, Type::uint32 num_partials ) {
    MinMax local{ std::numeric_limits<Type::real>::max(), std::numeric_limits<Type::real>::lowest() };
    for ( int j = threadIdx.x; j < (int)num_partials; j += (int)blockDim.x ) {
        local.lo = CUDA::min( local.lo, partials[j].lo );
        local.hi = CUDA::max( local.hi, partials[j].hi );
    }
    const MinMax result = blockReduce( local, MinMaxOp{} );
    if ( threadIdx.x == 0 ) out[0] = result;
}

} // namespace PHOENIX::Kernel::Reduce
