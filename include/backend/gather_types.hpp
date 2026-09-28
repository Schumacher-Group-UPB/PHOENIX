#pragma once

/**
 * @file gather_types.hpp
 * @brief Backend-neutral request vocabulary for the batched sample gather.
 *
 * A tick's point/cut/window reads are expressed as a flat list of GatherRequest
 * values; packGatherRequests() validates them and lays them out inside ONE
 * staging buffer, so Dispatcher::gatherSamples() can issue the gather kernels
 * and a SINGLE device->host readback for the whole list.
 *
 * Host-compiler safe and device-free: nothing here reaches a backend header, so
 * the packing logic is unit-testable without a GPU (the point of keeping it out
 * of dispatcher.hpp).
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
 * @brief One gather job: a region of one full-grid source, written at a byte
 *        offset inside the shared staging buffer.
 *
 * `dst_offset` is assigned by packGatherRequests(); callers leave it at 0.
 */
struct GatherRequest {
    void*        src_full = nullptr; ///< device address of the full-grid source
    std::uint32_t full_w = 0;        ///< source full-grid dimensions (row stride = full_w)
    std::uint32_t full_h = 0;
    BatchRegion   region;            ///< the region to gather
    std::size_t   dst_offset = 0;    ///< byte offset into the staging buffer (planner output)
    DSL::VectorType elem = DSL::VectorType::Complex32; ///< device element type
};

/**
 * @brief Assign byte offsets to @p requests in order and return the total
 *        staging-buffer size, or 0 when any request is invalid.
 *
 * A request is invalid when its source is null, its extent is empty, or its
 * region runs past the source bounds. The bounds check is what keeps a bad GUI
 * coordinate from reading out of the staging buffer; on 0 the caller must drop
 * the whole batch (the offsets are left untouched, so its state stays consistent).
 *
 * Pure host logic — no device access — which is why the request-combining rules
 * live here rather than in the Dispatcher.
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

} // namespace PHOENIX
