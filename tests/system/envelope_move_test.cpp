// envelope_move_test.cpp — host-only unit tests for the new envelope
// `move` (spatial movement) and `compute` (cached vs device-inline) grammar,
// the Auto resolution rule and the host-side movement math.
//
// No CUDA, no Vulkan, no device.

#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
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
    // Explicit `cached` + motion is an incompatible combination: move wins, so
    // the slot resolves to device (it cannot be cached) and the raw field is
    // normalised at parse time (finalizeLayers -> normalizeComputeMode).
    CHECK( forced.resolvedComputeMode() == Envelope::ComputeMode::Device, "move wins over an explicit cached" );
    CHECK( forced.compute_mode == Envelope::ComputeMode::Device, "cached + move is normalised to device at parse" );
    // Idempotent: a second call is a no-op (and never re-warns).
    forced.normalizeComputeMode( "pump", /*warn=*/false );
    CHECK( forced.compute_mode == Envelope::ComputeMode::Device, "normalisation is idempotent" );

    // A static explicit cached is still cached and is not rewritten.
    Envelope still = reparse( "pump", { "1", "add", "width", "2", "2", "compute", "cached" } );
    CHECK( still.resolvedComputeMode() == Envelope::ComputeMode::Cached, "static cached stays cached" );
    still.normalizeComputeMode( "pump", /*warn=*/false );
    CHECK( still.compute_mode == Envelope::ComputeMode::Cached, "static cached is not rewritten" );

    // Explicit device on a static envelope stays device.
    Envelope dev = reparse( "pump", { "1", "add", "width", "2", "2", "compute", "device" } );
    CHECK( dev.resolvedComputeMode() == Envelope::ComputeMode::Device, "explicit device on a static slot stays device" );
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
    stat.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    stat.addTemporal( 0.0, 0.0, 0.0, "constant" );
    stat.finalizeLayers();
    stat.cache.resize( stat.size() );

    Envelope mov;
    mov.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    mov.addMove( Envelope::Move::Linear, 2.0, 0.0 );
    mov.addTemporal( 0.0, 0.0, 0.0, "constant" );
    mov.finalizeLayers();
    mov.cache.resize( mov.size() );

    std::vector<Type::complex> a( N * N ), b( N * N );
    stat.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    mov.calculate( b.data(), 0, dim, 0.0, true, 1.0 );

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
    mov.calculate( c.data(), 0, dim, 0.0, true, 0.0 );
    for ( int i = 0; i < N * N; ++i )
        CHECK_NEAR( std::abs( c[i] ), std::abs( a[i] ), 1e-12, "movement at t=0 is the identity" );
}

static void testCustomMove() {
    std::printf( "-- unit: custom move --\n" );
    Envelope e = reparse( "pump", { "1", "add", "width", "2", "2", "move", "custom", "0,0,0,1,2,1" } );
    CHECK( e.move_kind.size() == 1 && e.move_kind[0] == Envelope::Move::Custom, "custom move parsed" );
    CHECK( e.move_points.size() == 1 && e.move_points[0].size() == 6, "six values = two t,x,y triples" );
    CHECK_NEAR( e.move_points[0][3], 1.0, 1e-12, "second point time" );
    CHECK_NEAR( e.move_points[0][4], 2.0, 1e-12, "second point x" );

    // Piecewise-linear interpolation + clamping.
    const auto& pts = e.move_points[0];
    Type::real ox = 0, oy = 0;
    evaluateCustomMove( pts, 0.0, ox, oy );
    CHECK_NEAR( ox, 0.0, 1e-12, "custom t=0 -> first point" );
    CHECK_NEAR( oy, 0.0, 1e-12, "custom t=0 -> first point y" );
    evaluateCustomMove( pts, 0.5, ox, oy );
    CHECK_NEAR( ox, 1.0, 1e-12, "custom midpoint x (linear)" );
    CHECK_NEAR( oy, 0.5, 1e-12, "custom midpoint y (linear)" );
    evaluateCustomMove( pts, 1.0, ox, oy );
    CHECK_NEAR( ox, 2.0, 1e-12, "custom t=1 -> last point" );
    evaluateCustomMove( pts, 9.0, ox, oy );
    CHECK_NEAR( ox, 2.0, 1e-12, "custom clamps after the last point" );
    evaluateCustomMove( pts, -3.0, ox, oy );
    CHECK_NEAR( ox, 0.0, 1e-12, "custom clamps before the first point" );
    CHECK( e.resolvedComputeMode() == Envelope::ComputeMode::Device, "custom move -> device" );

    // File form stores the path (points load later).
    Envelope f = reparse( "pump", { "1", "add", "width", "2", "2", "move", "custom", "load", "traj.txt" } );
    CHECK( f.move_kind[0] == Envelope::Move::Custom, "custom-load parsed" );
    CHECK( f.move_custom_path.size() == 1 && f.move_custom_path[0] == "traj.txt", "custom file path stored" );

    // Runstring round-trip.
    const std::string r1 = e.toRunstring( "pump", /*envelope_grammar=*/true );
    std::vector<std::string> toks;
    {
        std::string cur;
        for ( char c : r1 ) {
            if ( c == ' ' || c == '\n' ) { if ( !cur.empty() ) toks.push_back( cur ); cur.clear(); }
            else cur.push_back( c );
        }
        if ( !cur.empty() ) toks.push_back( cur );
    }
    Envelope b = reparse( "pump", std::vector<std::string>( toks.begin() + 2, toks.end() ) );
    CHECK( b.move_kind.size() == 1 && b.move_kind[0] == Envelope::Move::Custom, "custom survives round-trip" );
    CHECK( b.move_points.size() == 1 && b.move_points[0].size() == 6, "custom points survive round-trip" );
}

// A custom move must shift the field like a hand-computed translation.
static void testCustomMoveShift() {
    std::printf( "-- unit: custom move shifts the field --\n" );
    const int N = 9;
    const Envelope::Dimensions dim( N, N, 8.0, 8.0, 1.0, 1.0 );

    Envelope stat;
    stat.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    stat.addTemporal( 0.0, 0.0, 0.0, "constant" );
    stat.finalizeLayers();
    stat.cache.resize( stat.size() );

    Envelope mov;
    mov.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    // points: t=0 -> (0,0); t=1 -> (2,0). At t=0.5 -> offset (1,0) = +1 cell.
    mov.addMove( Envelope::Move::Custom, 0, 0, 0, 0, { 0.0, 0.0, 0.0, 1.0, 2.0, 0.0 } );
    mov.addTemporal( 0.0, 0.0, 0.0, "constant" );
    mov.finalizeLayers();
    mov.cache.resize( mov.size() );

    std::vector<Type::complex> a( N * N ), b( N * N );
    stat.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    mov.calculate( b.data(), 0, dim, 0.0, true, 0.5 );
    for ( int row = 0; row < N; ++row )
        for ( int col = 1; col < N; ++col )
            CHECK_NEAR( std::abs( b[row * N + col] ), std::abs( a[row * N + col - 1] ), 1e-12,
                        "custom-moved value equals the shifted static value" );
}

// A static and a moving term sharing a temporal profile must stay in SEPARATE
// buffers (they cannot share one move), so the static one can be cached and the
// moving one computed inline (the per-layer hybrid).
static void testStaticMovingSplit() {
    std::printf( "-- unit: static/moving layers do not merge --\n" );
    Envelope e;
    e.addSpacial( 1.0, 2.0, 2.0, 0.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    e.addTemporal( 0.0, 0.0, 0.0, "constant" );
    e.addSpacial( 0.5, 3.0, 3.0, 5.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    e.addMove( Envelope::Move::Linear, 0.5, 0.0 );
    e.addTemporal( 0.0, 0.0, 0.0, "constant" );
    e.finalizeLayers( std::string(), /*log=*/false );
    CHECK( e.groupSize() == 2, "a static and a moving term do not collapse into one buffer" );

    // Two static terms with the same temporal DO merge (unchanged behaviour).
    Envelope s2;
    s2.addSpacial( 1.0, 2.0, 2.0, 0.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    s2.addTemporal( 0.0, 0.0, 0.0, "constant" );
    s2.addSpacial( 0.5, 3.0, 3.0, 5.0, 0.0, 1.0, "gauss+noDivide", "add", "none" );
    s2.addTemporal( 0.0, 0.0, 0.0, "constant" );
    s2.finalizeLayers( std::string(), /*log=*/false );
    CHECK( s2.groupSize() == 1, "two static terms still merge" );
}

// ---------------------------------------------------------------------------
// Behaviour chain: the first term of a layer SEEDS the accumulator with a copy
// of its own contribution (never a combination with the zero buffer), later
// terms combine against it (adaptive -> complex -> combine). A `replace` term
// resets the accumulated value. Flags are tested, not equality, so combined
// masks cannot fall through silently.
// ---------------------------------------------------------------------------
static Envelope makeBehaviourSlot( const std::vector<std::pair<Type::real, std::string>>& terms ) {
    Envelope e;
    for ( const auto& t : terms )
        e.addSpacial( t.first, 1.0, 1.0, 0.0, 0.0, 1.0, "local+noDivide", t.second, "none" );
    e.finalizeLayers( std::string(), /*log=*/false );
    return e;
}

// The centre pixel of the 5x5 local grid. `local` maps the centre to (0,0), so
// a width-1 gaussian with noDivide is exactly its amplitude there.
static Type::complex centreValue( Envelope& e, int group = Envelope::AllGroups ) {
    const int N = 5;
    const Envelope::Dimensions dim( N, N, 4.0, 4.0, 1.0, 1.0 );
    std::vector<Type::complex> buf( (std::size_t)N * N, Type::complex( 0.0, 0.0 ) );
    e.cache.resize( e.size() ); // calculate() clears the cache at the end of a call
    e.calculate( buf.data(), group, dim, 0.0, true, 0.0 );
    return buf[(std::size_t)2 * N + 2];
}

static void testBehaviourChain() {
    std::printf( "-- unit: behaviour chain --\n" );

    // First terms: each behaviour seeds the layer with its own contribution.
    Envelope mul = makeBehaviourSlot( { { 2.0, "multiply" } } );
    CHECK( std::abs( centreValue( mul ) - Type::complex( 2.0, 0.0 ) ) < 1e-12,
           "a first-term multiply seeds the layer (was multiplied by zero)" );

    Envelope ads = makeBehaviourSlot( { { 2.0, "adaptive" } } );
    CHECK( std::abs( centreValue( ads ) - Type::complex( 2.0, 0.0 ) ) < 1e-12,
           "a first-term adaptive seeds the layer (was scaled by zero)" );

    Envelope cplx = makeBehaviourSlot( { { 2.0, "complex" } } );
    CHECK( std::abs( centreValue( cplx ) - Type::complex( 0.0, 2.0 ) ) < 1e-12,
           "a first-term complex writes i*A (was never written)" );

    // Later terms combine against the seeded value.
    Envelope addc = makeBehaviourSlot( { { 3.0, "add" }, { 2.0, "add+complex" } } );
    CHECK( std::abs( centreValue( addc ) - Type::complex( 3.0, 2.0 ) ) < 1e-12,
           "add+complex adds i*Re(contribution)" );

    Envelope rep = makeBehaviourSlot( { { 3.0, "add" }, { 5.0, "replace" } } );
    CHECK( std::abs( centreValue( rep ) - Type::complex( 5.0, 0.0 ) ) < 1e-12,
           "replace resets the accumulated value instead of adding" );

    Envelope mulc = makeBehaviourSlot( { { 3.0, "add" }, { 2.0, "multiply+complex" } } );
    CHECK( std::abs( centreValue( mulc ) - Type::complex( 0.0, 6.0 ) ) < 1e-12,
           "multiply+complex multiplies by i*A instead of falling through" );

    Envelope adc = makeBehaviourSlot( { { 3.0, "add" }, { 2.0, "adaptive+complex" } } );
    CHECK( std::abs( centreValue( adc ) - Type::complex( 3.0, 6.0 ) ) < 1e-12,
           "adaptive+complex scales by the accumulated value, then adds it as i*Re" );

    // A per-layer (group) evaluation seeds the layer too: a lone multiply term
    // on its own buffer equals its own contribution.
    Envelope lone = makeBehaviourSlot( { { 4.0, "multiply" } } );
    CHECK( std::abs( centreValue( lone, 0 ) - Type::complex( 4.0, 0.0 ) ) < 1e-12,
           "a lone layer is seeded on the per-group path" );

    // A non-add term is NOT downgraded in a moving envelope: the whole slot is
    // one ordered chain, so A * B is really A*B even when a term moves.
    Envelope dm;
    dm.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local+noDivide", "add", "none" );
    dm.addMove( Envelope::Move::Linear, 1.0, 0.0 ); // the slot moves
    dm.addSpacial( 2.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local+noDivide", "multiply", "none" );
    dm.finalizeLayers( std::string(), /*log=*/false );
    CHECK( dm.behavior.size() == 2 && dm.behavior[1] == Envelope::Behavior::Multiply,
           "a moving non-add term keeps its operator" );
    CHECK( dm.groupSize() == 1 && dm.isChain(), "a non-add term collapses the slot into one chain buffer" );
    CHECK( std::abs( centreValue( dm ) - Type::complex( 2.0, 0.0 ) ) < 1e-12,
           "the moving chain still evaluates A*B" );

    // The additive fast path is untouched: pure-add terms still get their own
    // layers and are summed by the kernel.
    Envelope st;
    st.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local+noDivide", "add", "none" );
    st.addSpacial( 2.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local+noDivide", "add", "none" );
    st.finalizeLayers( std::string(), /*log=*/false );
    CHECK( st.groupSize() == 1 && !st.isChain(), "pure add terms still merge into one additive layer" );

    // New combine operators.
    Envelope sub = makeBehaviourSlot( { { 3.0, "add" }, { 2.0, "subtract" } } );
    CHECK( std::abs( centreValue( sub ) - Type::complex( 1.0, 0.0 ) ) < 1e-12, "subtract" );
    Envelope div = makeBehaviourSlot( { { 6.0, "add" }, { 2.0, "divide" } } );
    CHECK( std::abs( centreValue( div ) - Type::complex( 3.0, 0.0 ) ) < 1e-12, "divide" );
    Envelope mx = makeBehaviourSlot( { { 3.0, "add" }, { 5.0, "max" } } );
    CHECK( std::abs( centreValue( mx ) - Type::complex( 5.0, 0.0 ) ) < 1e-12, "max keeps the larger magnitude" );
    Envelope mn = makeBehaviourSlot( { { 3.0, "add" }, { 5.0, "min" } } );
    CHECK( std::abs( centreValue( mn ) - Type::complex( 3.0, 0.0 ) ) < 1e-12, "min keeps the smaller magnitude" );
    Envelope av = makeBehaviourSlot( { { 2.0, "add" }, { 4.0, "average" } } );
    CHECK( std::abs( centreValue( av ) - Type::complex( 3.0, 0.0 ) ) < 1e-12, "average blends 50/50" );
    Envelope cj = makeBehaviourSlot( { { 2.0, "add" }, { 3.0, "add+complex+conjugate" } } );
    CHECK( std::abs( centreValue( cj ) - Type::complex( 2.0, -3.0 ) ) < 1e-12, "conjugate flips the imaginary part" );
    Envelope re = makeBehaviourSlot( { { 2.0, "replace" }, { 3.0, "add+complex+real" } } );
    CHECK( std::abs( centreValue( re ) - Type::complex( 2.0, 0.0 ) ) < 1e-12, "real keeps only the real part" );
    Envelope im = makeBehaviourSlot( { { 2.0, "replace" }, { 3.0, "add+complex+imag" } } );
    CHECK( std::abs( centreValue( im ) - Type::complex( 2.0, 3.0 ) ) < 1e-12, "imag keeps only the imaginary part" );

    // `pol` is gone: the parser rejects it with a migration message.
    bool threw = false;
    try {
        reparse( "pump", { "1", "add", "width", "2", "2", "pol", "plus" } );
    } catch ( const std::exception& ) {
        threw = true;
    }
    CHECK( threw, "the removed 'pol' keyword is rejected" );
}

static void testCacheAfterKeyword() {
    std::printf( "-- unit: cache_after keyword --\n" );
    Envelope e = reparse( "pump", { "1", "add", "width", "2", "2", "move", "linear", "1", "0", "cache_after", "5" } );
    CHECK( e.cache_after_steps == 5, "cache_after parsed" );
    const std::string r = e.toRunstring( "pump", /*envelope_grammar=*/true );
    CHECK( r.find( "cache_after 5" ) != std::string::npos, "cache_after serialized" );
    Envelope d = reparse( "pump", { "1", "add", "width", "2", "2" } );
    CHECK( d.cache_after_steps == 10, "cache_after defaults to 10" );
    CHECK( d.toRunstring( "pump", true ).find( "cache_after" ) == std::string::npos, "default cache_after not serialized" );
}

int main() {
    testParseMoveAndCompute();
    testAutoResolution();
    testRunstringRoundtrip();
    testLinearMoveShift();
    testCustomMove();
    testCustomMoveShift();
    testStaticMovingSplit();
    testBehaviourChain();
    testCacheAfterKeyword();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ENVELOPE MOVE CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
