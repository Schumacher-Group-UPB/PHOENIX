// envelope_move_test.cpp — host-only unit tests for the new envelope
// `move` (spatial movement) and `compute` (cached vs device-inline) grammar,
// the Auto resolution rule and the host-side movement math.
//
// No CUDA, no Vulkan, no device.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "system/envelope.hpp"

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

static void CHECK_NEAR( Type::real a, Type::real b, Type::real tol, const char* msg ) {
    ++g_checks;
    if ( std::fabs( a - b ) > tol ) {
        ++g_failures;
        std::printf( "FAIL [%s:%d] %s (%.9g vs %.9g)\n", __FILE__, __LINE__, msg, (double)a, (double)b );
    }
}

// Parse `--<slot> <tokens...>` through the same grammar the CLI uses.
static Envelope reparse( const std::string& slot, const std::vector<std::string>& tokens ) {
    std::vector<std::string> storage;
    storage.push_back( "phoenix" );
    storage.push_back( "--" + slot );
    for ( const std::string& t : tokens ) storage.push_back( t );
    std::vector<char*> ptrs;
    for ( auto& s : storage ) ptrs.push_back( s.data() );
    return Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, /*time=*/true );
}

static void testParseMoveAndCompute() {
    std::printf( "-- unit: parse move + compute --\n" );
    Envelope e = reparse( "pump", { "100", "add", "width", "4", "4", "type", "gauss+noDivide",
                                    "move", "linear", "1.5", "-0.5", "compute", "device" } );
    CHECK( e.size() == 1, "one spatial term parsed" );
    CHECK( e.move_kind.size() == 1, "move vector aligned with the terms" );
    CHECK( e.move_kind[0] == Envelope::Move::Linear, "linear move parsed" );
    CHECK_NEAR( e.move_p1[0], 1.5, 1e-12, "move vx" );
    CHECK_NEAR( e.move_p2[0], -0.5, 1e-12, "move vy" );
    CHECK( e.compute_mode == Envelope::ComputeMode::Device, "compute device parsed" );
    CHECK( e.resolvedComputeMode() == Envelope::ComputeMode::Device, "device mode resolves" );

    Envelope o = reparse( "pump", { "1", "add", "width", "2", "2", "move", "orbit", "3", "0.25" } );
    CHECK( o.move_kind[0] == Envelope::Move::Orbit, "orbit parsed" );
    CHECK_NEAR( o.move_p1[0], 3.0, 1e-12, "orbit radius" );
    CHECK_NEAR( o.move_p2[0], 0.25, 1e-12, "orbit omega" );

    Envelope s = reparse( "pump", { "1", "add", "width", "2", "2", "move", "oscillate", "1", "2", "0.5" } );
    CHECK( s.move_kind[0] == Envelope::Move::Oscillate, "oscillate parsed" );
    CHECK_NEAR( s.move_p3[0], 0.5, 1e-12, "oscillate omega" );

    Envelope r = reparse( "pump", { "1", "add", "width", "2", "2", "move", "rotate", "0.75" } );
    CHECK( r.move_kind[0] == Envelope::Move::Rotate, "rotate parsed" );
    CHECK_NEAR( r.move_p1[0], 0.75, 1e-12, "rotate omega" );
}

static void testAutoResolution() {
    std::printf( "-- unit: auto compute resolution --\n" );
    Envelope stat = reparse( "pump", { "1", "add", "width", "2", "2" } );
    CHECK( stat.compute_mode == Envelope::ComputeMode::Auto, "default is auto" );
    CHECK( stat.resolvedComputeMode() == Envelope::ComputeMode::Cached, "auto + no move -> cached" );

    Envelope mov = reparse( "pump", { "1", "add", "width", "2", "2", "move", "linear", "1", "0" } );
    CHECK( mov.resolvedComputeMode() == Envelope::ComputeMode::Device, "auto + move -> device" );

    Envelope forced = reparse( "pump", { "1", "add", "width", "2", "2", "move", "linear", "1", "0",
                                         "compute", "cached" } );
    CHECK( forced.resolvedComputeMode() == Envelope::ComputeMode::Cached, "explicit cached overrides a move" );
}

static void testRunstringRoundtrip() {
    std::printf( "-- unit: move/compute runstring round-trip --\n" );
    Envelope a = reparse( "pump", { "100", "add", "width", "4", "4", "type", "gauss+noDivide",
                                    "move", "orbit", "2.5", "0.125", "compute", "device" } );
    const std::string r1 = a.toRunstring( "pump", /*envelope_grammar=*/true );
    // Rebuild a token list from the runstring and reparse it.
    std::vector<std::string> toks;
    {
        std::string cur;
        for ( char c : r1 ) {
            if ( c == ' ' || c == '\n' ) {
                if ( !cur.empty() ) toks.push_back( cur );
                cur.clear();
            } else {
                cur.push_back( c );
            }
        }
        if ( !cur.empty() ) toks.push_back( cur );
    }
    // Drop the leading "--envelope pump".
    std::vector<std::string> body( toks.begin() + 2, toks.end() );
    Envelope b = reparse( "pump", body );
    const std::string r2 = b.toRunstring( "pump", /*envelope_grammar=*/true );
    CHECK( r1 == r2, "toRunstring -> parse -> toRunstring is a fixed point" );
    CHECK( b.move_kind.size() == 1 && b.move_kind[0] == Envelope::Move::Orbit, "orbit survives the round-trip" );
    CHECK( b.compute_mode == Envelope::ComputeMode::Device, "compute mode survives the round-trip" );
}

// A static Gaussian and a linearly-moved one: at t the moved field must equal
// the static field shifted by vx*t (in cells).
static void testLinearMoveShift() {
    std::printf( "-- unit: linear move shifts the field --\n" );
    const int N = 9;
    const Type::real L = 8.0, d = 1.0;
    const Envelope::Dimensions dim( N, N, L, L, d, d );

    Envelope stat;
    stat.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss+noDivide", "both", "add", "none" );
    stat.addTemporal( 0.0, 0.0, 0.0, "constant" );
    stat.finalizeLayers();
    stat.cache.resize( stat.size() );

    Envelope mov;
    mov.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss+noDivide", "both", "add", "none" );
    mov.addMove( Envelope::Move::Linear, 2.0, 0.0 );
    mov.addTemporal( 0.0, 0.0, 0.0, "constant" );
    mov.finalizeLayers();
    mov.cache.resize( mov.size() );

    std::vector<Type::complex> a( N * N ), b( N * N );
    stat.calculate( a.data(), 0, Envelope::Polarization::Both, dim, 0.0, true, 0.0 );
    mov.calculate( b.data(), 0, Envelope::Polarization::Both, dim, 0.0, true, 1.0 );

    // vx = 2, t = 1 -> +2 cells. b[row][col] == a[row][col-2].
    int compared = 0;
    for ( int row = 0; row < N; ++row ) {
        for ( int col = 2; col < N; ++col ) {
            CHECK_NEAR( std::abs( b[row * N + col] ), std::abs( a[row * N + col - 2] ), 1e-12,
                        "moved value equals the shifted static value" );
            ++compared;
        }
    }
    CHECK( compared > 0, "shift comparison ran" );

    // At t = 0 every movement reduces to the static field.
    std::vector<Type::complex> c( N * N );
    mov.calculate( c.data(), 0, Envelope::Polarization::Both, dim, 0.0, true, 0.0 );
    for ( int i = 0; i < N * N; ++i )
        CHECK_NEAR( std::abs( c[i] ), std::abs( a[i] ), 1e-12, "movement at t=0 is the identity" );
}

int main() {
    testParseMoveAndCompute();
    testAutoResolution();
    testRunstringRoundtrip();
    testLinearMoveShift();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ENVELOPE MOVE CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
