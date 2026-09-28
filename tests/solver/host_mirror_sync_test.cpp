// host_mirror_sync_test.cpp — host-only unit tests for the generation-based
// host-mirror cache (include/solver/host_mirror_sync.hpp).
//
// The hard property this pins: once a mirror is synced at generation G, any
// number of requests at G are cache hits and perform exactly ONE device->host
// copy, and a device read does not re-upload a mirror that a previous
// device->host transfer already made current.

#include <cstdint>
#include <cstdio>
#include <vector>

#include "solver/host_mirror_sync.hpp"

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

// A stub matrix with a one-element device + host side, mirroring what
// DeviceMatrix does per chained matrix: a copyOut on a stale mirror, a copyIn
// only when a host edit is pending. The generation is passed in so the test is
// independent of the global clock.
struct StubMatrix {
    std::uint8_t  device = 0;
    std::uint8_t  host = 0;
    bool          host_is_ahead = false;
    HostMirrorSync sync;
    int           copy_out = 0;
    int           copy_in = 0;

    void construct() {
        sync.reset( 1 );
        host_is_ahead = false;
    }
    void setTo( std::uint8_t v ) {
        host = v;
        host_is_ahead = true;
        sync.reset( 1 );
    }
    void getDevicePtr( std::uint64_t gen ) {
        if ( host_is_ahead ) {
            device = host;
            ++copy_in;
            host_is_ahead = false;
            sync.markUploaded( 0, gen );
        }
    }
    void ensureHostCurrent( std::uint64_t gen ) {
        if ( host_is_ahead ) return;
        if ( sync.isCurrent( 0, gen ) ) return;
        host = device;
        ++copy_out;
        sync.markDownloaded( 0, gen );
    }
};

static void testOneDownloadPerGeneration() {
    std::printf( "-- one download per generation --\n" );
    StubMatrix m;
    m.construct();
    m.setTo( 42 );
    std::uint64_t gen = 1;
    m.getDevicePtr( gen );
    CHECK( m.copy_in == 1, "host edit uploaded once" );
    CHECK( m.device == 42 && m.host == 42, "upload carried the value" );

    // A new generation: five requests must produce exactly one copyOut.
    gen = 2;
    for ( int i = 0; i < 5; ++i ) m.ensureHostCurrent( gen );
    CHECK( m.copy_out == 1, "five ensureHostCurrent() calls -> one copyOut" );

    // The device is authoritative after the download: a device read must not
    // re-upload the mirror.
    const int copy_in_before = m.copy_in;
    m.getDevicePtr( gen );
    CHECK( m.copy_in == copy_in_before, "no redundant H2D after a keep-host D2H" );

    // Next generation downloads again.
    gen = 3;
    m.ensureHostCurrent( gen );
    CHECK( m.copy_out == 2, "a new generation triggers one more download" );
}

static void testPendingHostEditWins() {
    std::printf( "-- pending host edit supersedes the device --\n" );
    StubMatrix m;
    m.construct();
    std::uint64_t gen = 7;
    m.getDevicePtr( gen ); // device authoritative, no pending host edit
    m.setTo( 9 );          // host edit pending on the next generation
    ++gen;
    m.ensureHostCurrent( gen );
    CHECK( m.copy_out == 0, "no download while a host edit is pending" );
    CHECK( m.host == 9, "the edited host value is returned" );
}

static void testAggregateInvalidation() {
    std::printf( "-- display aggregate invalidation --\n" );
    HostMirrorSync s;
    s.reset( 2 );
    const std::uint64_t gen = 5;
    CHECK( !s.isCurrent( 0, gen ), "fresh state is never current" );
    s.markDownloaded( 0, gen );
    s.markDownloaded( 1, gen );
    CHECK( s.isCurrent( 0, gen ) && s.isCurrent( 1, gen ), "downloads recorded per matrix" );
    s.markAggregate( gen );
    CHECK( s.aggregateCurrent( gen ), "aggregate marked current" );
    s.markUploaded( 0, gen );
    CHECK( !s.aggregateCurrent( gen ), "an upload invalidates the aggregate" );
}

static void testIndependentMatrices() {
    std::printf( "-- matrices track generations independently --\n" );
    HostMirrorSync s;
    s.reset( 3 );
    const std::uint64_t gen = 11;
    s.markDownloaded( 1, gen );
    CHECK( !s.isCurrent( 0, gen ), "matrix 0 still stale" );
    CHECK( s.isCurrent( 1, gen ), "matrix 1 current" );
    CHECK( !s.isCurrent( 2, gen ), "matrix 2 still stale" );
}

int main() {
    testOneDownloadPerGeneration();
    testPendingHostEditWins();
    testAggregateInvalidation();
    testIndependentMatrices();
    std::printf( "\n%d/%d checks passed\n", g_checks - g_failures, g_checks );
    return g_failures == 0 ? 0 : 1;
}
