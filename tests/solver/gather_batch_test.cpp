// gather_batch_test.cpp — host-only unit tests for the batched sample-gather
// request planner (include/backend/gather_types.hpp).
//
// Pins the request-combining rules: valid regions are laid out back-to-back in
// one staging buffer with byte offsets that respect each element's size, and an
// invalid request (null source, empty extent, out-of-bounds region) drops the
// WHOLE batch instead of yielding a half-planned one.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "backend/gather_types.hpp"

using namespace PHOENIX;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                              \
    do {                                                                \
        ++g_checks;                                                     \
        if ( !( cond ) ) {                                              \
            ++g_failures;                                               \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                               \
    } while ( 0 )

static GatherRequest makeRequest( BatchRegion region, DSL::VectorType elem = DSL::VectorType::Complex64 ) {
    GatherRequest r;
    r.src_full = reinterpret_cast<void*>( static_cast<std::uintptr_t>( 0x1000 ) );
    r.full_w   = 64;
    r.full_h   = 64;
    r.region   = region;
    r.elem     = elem;
    return r;
}

static void testPacking() {
    std::printf( "-- regions pack back-to-back --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 0, 0, 1, 1, 1, 1 } ) );    // 1 elem * 16 B
    reqs.push_back( makeRequest( { 10, 20, 4, 1, 1, 1 } ) );  // 4 elems * 16 B
    reqs.push_back( makeRequest( { 3, 3, 2, 2, 1, 1 } ) );    // 4 elems * 16 B

    const std::size_t total = packGatherRequests( reqs );
    CHECK( total == 16 + 64 + 64, "total staging bytes is the sum of region bytes" );
    CHECK( reqs[0].dst_offset == 0, "first offset is 0" );
    CHECK( reqs[1].dst_offset == 16, "second offset follows the first region" );
    CHECK( reqs[2].dst_offset == 16 + 64, "third offset follows the second region" );
}

static void testMixedElementSizes() {
    std::printf( "-- offsets honour the per-request element size --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 0, 0, 2, 2, 1, 1 }, DSL::VectorType::Float32 ) );   // 4 * 4 B
    reqs.push_back( makeRequest( { 0, 0, 1, 1, 1, 1 }, DSL::VectorType::Complex64 ) ); // 16 B

    CHECK( packGatherRequests( reqs ) == 32, "mixed element sizes sum" );
    CHECK( reqs[1].dst_offset == 16, "offset after a 4x float32 region is 16 B" );
}

static void testBounds() {
    std::printf( "-- out-of-bounds regions are rejected --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 60, 0, 4, 1, 2, 1 } ) ); // 60 + 3*2 = 66 >= 64
    CHECK( packGatherRequests( reqs ) == 0, "decimated region past the edge is rejected" );

    reqs[0] = makeRequest( { 58, 0, 4, 1, 2, 1 } ); // 58 + 6 = 64 >= 64
    CHECK( packGatherRequests( reqs ) == 0, "a region including the one-past edge is rejected" );

    reqs[0] = makeRequest( { 57, 0, 4, 1, 2, 1 } ); // 57 + 6 = 63 < 64; 4 elems * 16 B
    CHECK( packGatherRequests( reqs ) == 64, "an in-bounds decimated region is accepted" );

    reqs[0] = makeRequest( { 0, 63, 1, 2, 1, 1 } ); // y0 + (h-1)*sy = 64
    CHECK( packGatherRequests( reqs ) == 0, "vertical overflow is checked too" );
}

static void testInvalidDropsWholeBatch() {
    std::printf( "-- any invalid request drops the whole batch --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 0, 0, 1, 1, 1, 1 } ) );
    reqs.push_back( makeRequest( { 0, 0, 0, 1, 1, 1 } ) ); // empty extent
    CHECK( packGatherRequests( reqs ) == 0, "an empty extent drops the batch" );

    reqs[1] = makeRequest( { 0, 0, 1, 1, 1, 1 } );
    reqs[1].src_full = nullptr;
    CHECK( packGatherRequests( reqs ) == 0, "a null source drops the batch" );
}

int main() {
    testPacking();
    testMixedElementSizes();
    testBounds();
    testInvalidDropsWholeBatch();

    std::printf( "\n%d/%d checks passed\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
