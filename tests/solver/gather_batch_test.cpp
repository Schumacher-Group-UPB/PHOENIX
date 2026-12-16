/**
 * @file gather_batch_test.cpp
 * @brief Pins the batched sample-gather planner's staging layout and its all-or-nothing rejection.
 */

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

/**
 * @brief Builds a gather request into a fixed 64x64 source with the default element type.
 * @param[in] region [BatchRegion] Batch region to gather.
 * @param[in] elem [DSL::VectorType] Device element type of the source.
  * @return [GatherRequest] The gather request for @p region.
 */
static GatherRequest makeRequest( BatchRegion region, DSL::VectorType elem = DSL::VectorType::Complex64 ) {
    GatherRequest r;
    r.src_full = reinterpret_cast<void*>( static_cast<std::uintptr_t>( 0x1000 ) );
    r.full_w   = 64;
    r.full_h   = 64;
    r.region   = region;
    r.elem     = elem;
    return r;
}

/**
 * @brief Pins that valid regions share one staging buffer with back-to-back offsets.
 */
static void testPacking() {
    std::printf( "-- regions pack back-to-back --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 0, 0, 1, 1, 1, 1 } ) );
    reqs.push_back( makeRequest( { 10, 20, 4, 1, 1, 1 } ) );
    reqs.push_back( makeRequest( { 3, 3, 2, 2, 1, 1 } ) );

    const std::size_t total = packGatherRequests( reqs );
    CHECK( total == 16 + 64 + 64, "total staging bytes is the sum of region bytes" );
    CHECK( reqs[0].dst_offset == 0, "first offset is 0" );
    CHECK( reqs[1].dst_offset == 16, "second offset follows the first region" );
    CHECK( reqs[2].dst_offset == 16 + 64, "third offset follows the second region" );
}

/**
 * @brief Pins that offsets advance by each request's own element size.
 */
static void testMixedElementSizes() {
    std::printf( "-- offsets honour the per-request element size --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 0, 0, 2, 2, 1, 1 }, DSL::VectorType::Float32 ) );
    reqs.push_back( makeRequest( { 0, 0, 1, 1, 1, 1 }, DSL::VectorType::Complex64 ) );

    CHECK( packGatherRequests( reqs ) == 32, "mixed element sizes sum" );
    CHECK( reqs[1].dst_offset == 16, "offset after a 4x float32 region is 16 B" );
}

/**
 * @brief Pins that a region touching the one-past edge is rejected on either axis.
 */
static void testBounds() {
    std::printf( "-- out-of-bounds regions are rejected --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 60, 0, 4, 1, 2, 1 } ) );
    CHECK( packGatherRequests( reqs ) == 0, "decimated region past the edge is rejected" );

    reqs[0] = makeRequest( { 58, 0, 4, 1, 2, 1 } );
    CHECK( packGatherRequests( reqs ) == 0, "a region including the one-past edge is rejected" );

    reqs[0] = makeRequest( { 57, 0, 4, 1, 2, 1 } );
    CHECK( packGatherRequests( reqs ) == 64, "an in-bounds decimated region is accepted" );

    reqs[0] = makeRequest( { 0, 63, 1, 2, 1, 1 } );
    CHECK( packGatherRequests( reqs ) == 0, "vertical overflow is checked too" );
}

/**
 * @brief Pins that one invalid request discards the whole batch.
 */
static void testInvalidDropsWholeBatch() {
    std::printf( "-- any invalid request drops the whole batch --\n" );
    std::vector<GatherRequest> reqs;
    reqs.push_back( makeRequest( { 0, 0, 1, 1, 1, 1 } ) );
    reqs.push_back( makeRequest( { 0, 0, 0, 1, 1, 1 } ) );
    CHECK( packGatherRequests( reqs ) == 0, "an empty extent drops the batch" );

    reqs[1] = makeRequest( { 0, 0, 1, 1, 1, 1 } );
    reqs[1].src_full = nullptr;
    CHECK( packGatherRequests( reqs ) == 0, "a null source drops the batch" );
}

/**
 * @brief Runs every gather-planning case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testPacking();
    testMixedElementSizes();
    testBounds();
    testInvalidDropsWholeBatch();

    std::printf( "\n%d/%d checks passed\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
