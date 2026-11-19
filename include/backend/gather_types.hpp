#pragma once

/**
 * @file gather_types.hpp
 * @brief Backend-neutral request vocabulary for the batched sample gather.
 *
 * Host-only and device-free, so the packing logic is testable without a GPU.
 */

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX {

/**
 * @brief One compact region to gather out of a full-grid source buffer.
 *
 * A point is w=h=1, a row/column cut is a 1-wide region, and a window may
 * decimate with sx/sy. Coordinates are global source indices.
 */
struct BatchRegion {
    std::uint32_t x0 = 0, y0 = 0; ///< global origin of the region
    std::uint32_t w = 0, h = 0;   ///< output extent (in sampled points)
    std::uint32_t sx = 1, sy = 1; ///< global sample strides (1 = every element)
};

/**
 * @brief One gather job: a region of one full-grid source, written at a byte offset
 * inside the shared staging buffer.
 * @note `dst_offset` is assigned by packGatherRequests(); callers leave it at 0.
 */
struct GatherRequest {
    void*        src_full = nullptr; ///< device address of the full-grid source
    std::uint32_t full_w = 0;        ///< source full-grid dimensions (row stride = full_w)
    std::uint32_t full_h = 0; ///< source full-grid height in elements
    BatchRegion   region;            ///< the region to gather
    std::size_t   dst_offset = 0;    ///< byte offset into the staging buffer (planner output)
    DSL::VectorType elem = DSL::VectorType::Complex32; ///< device element type
};

/**
 * @brief Assigns byte offsets to @p requests in order and returns the staging size.
 * @param[in,out] requests [std::vector<GatherRequest>&] Requests to lay out; dst_offset is written for each when all are valid.
 * @return [std::size_t] 0 when any request is invalid (null source, empty extent or a region past the
 * source bounds); the caller must then drop the whole batch, and no offset is changed.
 * @note Pure host logic: the bounds check is what keeps a bad GUI coordinate from reading
 * outside the buffer.
 */
inline std::size_t packGatherRequests( std::vector<GatherRequest>& requests ) {
    for ( const GatherRequest& r : requests ) {
        if ( !r.src_full || r.region.w == 0 || r.region.h == 0 ) return 0;
        if ( std::size_t( r.region.x0 ) + std::size_t( r.region.w - 1 ) * r.region.sx >= r.full_w ) return 0;
        if ( std::size_t( r.region.y0 ) + std::size_t( r.region.h - 1 ) * r.region.sy >= r.full_h ) return 0;
    }

    std::size_t offset = 0;
    for ( GatherRequest& r : requests ) {
        const std::size_t bytes =
            std::size_t( r.region.w ) * r.region.h * DSL::vectorTypeSize( r.elem );
        if ( offset > (std::numeric_limits<std::size_t>::max)() - bytes ) return 0;
        r.dst_offset = offset;
        offset += bytes;
    }
    return offset;
}

}
