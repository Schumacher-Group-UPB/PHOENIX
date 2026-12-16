#pragma once

/**
 * @file reduce_plan.hpp
 * @brief Backend-neutral half of the deterministic two-pass block reduction.
 *
 * Derives the block count, launch shapes, scratch size and kernel keys; only the typed
 * readback is backend-specific.
 */

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backend/buffer.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/launch_types.hpp"
#include "backend/reduce_types.hpp"
#include "core/half.hpp"
#include "core/types.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::Reduce {

/**
 * @brief What the reduction computes.
 * @note Norm sums |x|^2, Abs sums |x|, Sum is a plain element sum, Extrema is the
 * {min, max} of the selected map (default |x|^2), Stats is the fused stats set.
 */
enum class Kind { Norm, Abs, Sum, Extrema, Stats };

/**
 * @brief Number of pass-1 blocks for @p count elements at the fixed reduce block size.
 * @param[in] count [Type::uint32] Number of elements to reduce.
 * @return [Type::uint32] Block count, at least 1.
 */
inline Type::uint32 blockCount( Type::uint32 count ) {
    return ( count + kBlockSize - 1 ) / kBlockSize;
}

/**
 * @brief Element family (Complex or Real) of a device element type.
 * @param[in] t [DSL::VectorType] Device element type.
 * @return [KernelRuntime::Elem] Complex or Real family.
 * @note Type-based, not size-based: 8 bytes is both Complex32 and Float64, which would
 * silently select the wrong reduce or halo kernel.
 */
inline KernelRuntime::Elem elemFamily( DSL::VectorType t ) {
    return ( t == DSL::VectorType::Complex64 || t == DSL::VectorType::Complex32 )
               ? KernelRuntime::Elem::Complex
               : KernelRuntime::Elem::Real;
}

/**
 * @brief The real type a reduction of @p elem accumulates in.
 * @param[in] elem [DSL::VectorType] Device element type of the reduced data.
 * @return [DSL::VectorType] Real accumulation type.
 * @note Complex types collapse to their real counterpart, reals are themselves; the plan
 * and the readback decode share this one mapping.
 */
inline DSL::VectorType realOf( DSL::VectorType elem ) {
    switch ( elem ) {
        case DSL::VectorType::Complex64: return DSL::VectorType::Float64;
        case DSL::VectorType::Complex32: return DSL::VectorType::Float32;
        default: return elem;
    }
}

/**
 * @brief Decodes one device real, already copied into host bytes, as a double.
 * @param[in] bytes [const void*] Host bytes holding one device real.
 * @param[in] elem [DSL::VectorType] Real type (Float16, Float32 or Float64) describing the layout of @p bytes.
 * @throws std::runtime_error when @p elem is not a real device type.
 * @return [double] The decoded value.
 * @note The single place that knows the device real layout. fp16 goes through
 * PHOENIX::halfToFloat, so subnormals match the matrix precision path.
 */
inline double decodeReal( const void* bytes, DSL::VectorType elem ) {
    switch ( elem ) {
        case DSL::VectorType::Float64: {
            double v;
            std::memcpy( &v, bytes, sizeof( v ) );
            return v;
        }
        case DSL::VectorType::Float32: {
            float v;
            std::memcpy( &v, bytes, sizeof( v ) );
            return double( v );
        }
        case DSL::VectorType::Float16: {
            std::uint16_t h;
            std::memcpy( &h, bytes, sizeof( h ) );
            return double( PHOENIX::halfToFloat( half_t{ h } ) );
        }
        default:
            throw std::runtime_error( std::string( "Reduce::decodeReal: element type " ) +
                                      DSL::vectorTypeName( elem ) + " is not a real type" );
    }
}

/**
 * @brief Everything the two launches need, derived from (element type, count, kind).
 */
struct Plan {
    Type::uint32 num_blocks = 0; ///< pass-1 block count
    Type::uint32 partial_count = 0; ///< Elements in the partials scratch buffer (2 reals per block for extrema).
    LaunchShape pass1; ///< pass-1 launch geometry (one block per partial)
    LaunchShape pass2; ///< pass-2 launch geometry (single finishing block)
    KernelRuntime::Key blocks; ///< pass 1: per-block partials
    KernelRuntime::Key finish; ///< pass 2: single-block fold, out aliases partials
};

/**
 * @brief Derives the pass-1/pass-2 launches, the partial count and the kernel keys.
 * Pass 1 remaps its linear index to skip the row padding only when the domain is wider than
 * its interior row and spans more than one row. The stats finish key keeps the field family
 * so its `$P` partial type matches pass 1's; the extrema finish is element-type agnostic;
 * `|x|^2` partials are always real while a plain sum keeps the element's own family.
 * @param[in] elem [DSL::VectorType] Device element type of the reduced data.
 * @param[in] count [Type::uint32] Number of elements to reduce.
 * @param[in] kind [Kind] Reduction kind.
 * @param[in] cols [Type::uint32] A 2-D interior packed inside a wider padded row
 * (`row_stride > cols`); 0/0 keeps the contiguous path.
 * @param[in] row_stride [Type::uint32] A 2-D interior packed inside a wider padded row
 * (`row_stride > cols`); 0/0 keeps the contiguous path.
 * @param[in] map [KernelRuntime::ReduceMap] Element mapping applied before reducing.
 * @return [Plan] The launch plan.
 */
inline Plan makePlan( DSL::VectorType elem, Type::uint32 count, Kind kind,
                      Type::uint32 cols = 0, Type::uint32 row_stride = 0,
                      KernelRuntime::ReduceMap map = KernelRuntime::ReduceMap::Abs2 ) {
    Plan plan;
    plan.num_blocks = blockCount( count );
    plan.partial_count = kind == Kind::Extrema ? plan.num_blocks * 2
                       : kind == Kind::Stats   ? plan.num_blocks * kStatsChannelCount
                                               : plan.num_blocks;

    plan.pass1 = LaunchShape{ plan.num_blocks, 1, 1, kBlockSize, 1, 1 };
    plan.pass2 = LaunchShape{ 1, 1, 1, kBlockSize, 1, 1 };

    const bool strided = cols > 0 && row_stride > 0 && row_stride != cols && count != cols;

    if ( kind == Kind::Stats ) {
        plan.blocks.family = KernelRuntime::Family::ReduceStatsBlocks;
        plan.blocks.elem = elemFamily( elem );
        plan.blocks.n = int( count );
        if ( strided ) {
            plan.blocks.reduce_cols = int( cols );
            plan.blocks.reduce_stride = int( row_stride );
        }
        plan.finish.family = KernelRuntime::Family::ReduceStatsFinish;
        plan.finish.elem = elemFamily( elem );
        plan.finish.n = int( plan.num_blocks );
        return plan;
    }

    if ( kind == Kind::Extrema ) {
        plan.blocks.family = KernelRuntime::Family::ReduceExtremaBlocks;
        plan.blocks.elem = elemFamily( elem );
        plan.blocks.map = map;
        plan.blocks.n = int( count );
        if ( strided ) {
            plan.blocks.reduce_cols = int( cols );
            plan.blocks.reduce_stride = int( row_stride );
        }
        plan.finish.family = KernelRuntime::Family::ReduceExtremaFinish;
        plan.finish.n = int( plan.num_blocks );
        return plan;
    }

    plan.blocks.family = KernelRuntime::Family::ReduceBlocks;
    plan.blocks.elem = elemFamily( elem );
    plan.blocks.map = kind == Kind::Norm ? KernelRuntime::ReduceMap::Abs2
                    : kind == Kind::Abs  ? KernelRuntime::ReduceMap::Abs
                                         : KernelRuntime::ReduceMap::Sum;
    plan.blocks.n = int( count );
    if ( strided ) {
        plan.blocks.reduce_cols = int( cols );
        plan.blocks.reduce_stride = int( row_stride );
    }

    plan.finish.family = KernelRuntime::Family::ReduceFinish;
    plan.finish.elem = ( kind == Kind::Norm || kind == Kind::Abs )
                           ? KernelRuntime::Elem::Real
                           : elemFamily( elem );
    plan.finish.n = int( plan.num_blocks );
    return plan;
}

/**
 * @brief One reduction of a strided range, as the arguments of reduceNorm() name it.
 * @note Describes the work without running it, so several reductions can be recorded into one
 * plan and read back together.
 */
struct Job {
    Kind kind = Kind::Norm;               ///< what is reduced
    Buffer* buffer = nullptr;             ///< device buffer holding the data
    Type::uint32 count = 0;               ///< elements reduced per region
    DSL::VectorType elem = DSL::VectorType::Complex32; ///< element type stored in the buffer
    Type::uint32 offset = 0;              ///< element offset of the first region
    Type::uint32 cols = 0;                ///< interior width of a strided domain; 0 for contiguous
    Type::uint32 row_stride = 0;          ///< padded row length of a strided domain; 0 for contiguous
    Type::uint32 regions = 1;             ///< number of equally sized regions, each folded into its own scratch slice
    Type::uint32 region_stride = 0;       ///< element distance between the starts of consecutive regions
};

/**
 * @brief Scratch bytes the partials need, sized for the widest kind so one buffer serves
 * every kind.
 * @param[in] count [Type::uint32] Number of elements to reduce.
 * @return [size_t] Scratch size in bytes.
 */
inline size_t scratchBytes( Type::uint32 count ) {
    return size_t( blockCount( count ) ) * kStatsChannelCount * sizeof( double );
}

}
