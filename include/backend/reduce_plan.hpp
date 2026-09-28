#pragma once

/**
 * @file reduce_plan.hpp
 * @brief Backend-neutral half of the deterministic two-pass block reduction.
 *
 * The reduction verbs are structurally identical across backends: pick the
 * pass-1/pass-2 kernel families from the device element type, derive the block
 * count and the two launch shapes, size the partials buffer. Only the readback
 * (a typed device -> host copy) is backend-specific. This header owns the
 * neutral half so a second backend's dispatcher reuses it verbatim.
 *
 * HOST-COMPILER SAFE (KernelRuntime::Key + LaunchShape only).
 */

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "backend/kernel_runtime.hpp"
#include "backend/launch_types.hpp"
#include "backend/reduce_types.hpp"
#include "core/half.hpp"
#include "core/types.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::Reduce {

/**
 * @brief What the reduction computes.
 *
 *   Norm    sum of |x|^2
 *   Abs     sum of |x| (mean magnitude)
 *   Sum     plain element sum
 *   Extrema {min, max} of the selected map (default |x|^2)
 *   Stats   the fused {abs2 min/max, Re min/max, Im min/max, sum|z|} set
 */
enum class Kind { Norm, Abs, Sum, Extrema, Stats };

/**
 * @brief Number of pass-1 blocks for `count` elements at the fixed reduce block size.
 */
inline Type::uint32 blockCount( Type::uint32 count ) {
    return ( count + kBlockSize - 1 ) / kBlockSize;
}

/**
 * @brief Element family (Complex vs Real) of a device element type. Type-based, not
 * size-based: a bare byte size would be ambiguous (8 bytes is both Complex32
 * and Float64), which silently selects the wrong reduce/halo kernel.
 */
inline KernelRuntime::Elem elemFamily( DSL::VectorType t ) {
    return ( t == DSL::VectorType::Complex64 || t == DSL::VectorType::Complex32 )
               ? KernelRuntime::Elem::Complex
               : KernelRuntime::Elem::Real;
}

/**
 * @brief The real component type a reduction of `elem` accumulates in: complex types
 * collapse to their real counterpart (Complex64 -> Float64, Complex32 ->
 * Float32), reals are themselves. One mapping, used by the plan and the
 * readback decode alike, so a backend cannot disagree about the partial type.
 */
inline DSL::VectorType realOf( DSL::VectorType elem ) {
    switch ( elem ) {
        case DSL::VectorType::Complex64: return DSL::VectorType::Float64;
        case DSL::VectorType::Complex32: return DSL::VectorType::Float32;
        default: return elem;
    }
}

/**
 * @brief Decode one device real (already copied into host bytes) as a double. The
 * partials buffer is read back as raw bytes on every backend, so this is the
 * single place that knows how the device real types are laid out. fp16 goes
 * through the shared PHOENIX::halfToFloat (core/half.hpp) — the same conversion
 * the matrix precision path uses, which also handles the subnormal case.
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
    /**
     * @brief Elements in the partials scratch buffer (2 reals per block for extrema).
     */
    Type::uint32 partial_count = 0;
    LaunchShape pass1; ///< pass-1 launch geometry (one block per partial)
    LaunchShape pass2; ///< pass-2 launch geometry (single finishing block)
    KernelRuntime::Key blocks; ///< pass 1: per-block partials
    KernelRuntime::Key finish; ///< pass 2: single-block fold, out aliases partials
};

/**
 * @brief `cols`/`row_stride` describe a 2-D interior domain packed inside a wider
 * padded row (`row_stride > cols`): pass 1 remaps its linear index so the halo
 * padding between rows is skipped. 0/0 (or a degenerate single-row domain) keeps
 * the contiguous behavior.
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

    // Strided only when the domain is genuinely wider than its interior row and
    // has more than one row (a single row is already contiguous from the origin).
    const bool strided = cols > 0 && row_stride > 0 && row_stride != cols && count != cols;

    if ( kind == Kind::Stats ) {
        plan.blocks.family = KernelRuntime::Family::ReduceStatsBlocks;
        plan.blocks.elem = elemFamily( elem );
        plan.blocks.n = int( count );
        if ( strided ) {
            plan.blocks.reduce_cols = int( cols );
            plan.blocks.reduce_stride = int( row_stride );
        }
        // The finish fold is element-type agnostic (it folds the real partials);
        // its key carries the FIELD family so the `$P` partial type it emits
        // matches pass 1's (a complex field's partials never include float16).
        plan.finish.family = KernelRuntime::Family::ReduceStatsFinish;
        plan.finish.elem = elemFamily( elem );
        plan.finish.n = int( plan.num_blocks );
        return plan;
    }

    if ( kind == Kind::Extrema ) {
        plan.blocks.family = KernelRuntime::Family::ReduceExtremaBlocks;
        plan.blocks.elem = elemFamily( elem );
        plan.blocks.map = map; // baked into the emitted pass-1 body
        plan.blocks.n = int( count );
        if ( strided ) {
            plan.blocks.reduce_cols = int( cols );
            plan.blocks.reduce_stride = int( row_stride );
        }
        // The extrema finish kernel is element-type agnostic (it folds reals),
        // so its key keeps the default elem.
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
    // The accumulator family: |x|^2 partials are always real, a plain sum keeps
    // the element's own family.
    plan.finish.elem = ( kind == Kind::Norm || kind == Kind::Abs )
                           ? KernelRuntime::Elem::Real
                           : elemFamily( elem );
    plan.finish.n = int( plan.num_blocks );
    return plan;
}

/**
 * @brief Scratch bytes the partials need. Sized for the widest kind (stats: 7
 * reals per block, each up to fp64) so one buffer serves every kind.
 */
inline size_t scratchBytes( Type::uint32 count ) {
    return size_t( blockCount( count ) ) * kStatsChannelCount * sizeof( double );
}

} // namespace PHOENIX::Reduce
