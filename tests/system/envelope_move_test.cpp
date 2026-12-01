/**
 * @file envelope_move_test.cpp
 * @brief Pins the envelope `move`/`compute` grammar, the Auto compute rule, the host movement math, and
 * the separable/temporal classification of operator chains.
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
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

/**
 * @brief Records a tolerance comparison without the varargs of the CHECK macro.
 */
static void CHECK_NEAR( Type::real a, Type::real b, Type::real tol, const char* msg ) {
    ++g_checks;
    if ( std::fabs( a - b ) > tol ) {
        ++g_failures;
        std::printf( "FAIL [%s:%d] %s (%.9g vs %.9g)\n", __FILE__, __LINE__, msg, (double)a, (double)b );
    }
}

/**
 * @brief Parses `--<slot> <tokens...>` through the grammar the CLI uses.
 */
static Envelope reparse( const std::string& slot, const std::vector<std::string>& tokens ) {
    std::vector<std::string> storage;
    storage.push_back( "phoenix" );
    storage.push_back( "--" + slot );
    for ( const std::string& t : tokens ) storage.push_back( t );
    std::vector<char*> ptrs;
    for ( auto& s : storage ) ptrs.push_back( s.data() );
    return Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, true );
}

/**
 * @brief Pins parsing of the move kinds and the explicit compute modes.
 */
static void testParseMoveAndCompute() {
    std::printf( "-- unit: parse move + compute --\n" );
    Envelope e = reparse( "pump", { "100", "add", "width", "4", "4", "type", "gauss",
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

/**
 * @brief Pins the Auto rule: a still slot caches, a moving one computes on device.
 * An explicit `cached` on a moving slot is incompatible: the motion wins, so the raw field is
 * normalised to device once at parse time and the normalisation is idempotent.
 */
static void testAutoResolution() {
    std::printf( "-- unit: auto compute resolution --\n" );
    Envelope stat = reparse( "pump", { "1", "add", "width", "2", "2" } );
    CHECK( stat.compute_mode == Envelope::ComputeMode::Auto, "default is auto" );
    CHECK( stat.resolvedComputeMode() == Envelope::ComputeMode::Cached, "auto + no move -> cached" );

    Envelope mov = reparse( "pump", { "1", "add", "width", "2", "2", "move", "linear", "1", "0" } );
    CHECK( mov.resolvedComputeMode() == Envelope::ComputeMode::Device, "auto + move -> device" );

    Envelope forced = reparse( "pump", { "1", "add", "width", "2", "2", "move", "linear", "1", "0",
                                         "compute", "cached" } );
    CHECK( forced.resolvedComputeMode() == Envelope::ComputeMode::Device, "move wins over an explicit cached" );
    CHECK( forced.compute_mode == Envelope::ComputeMode::Device, "cached + move is normalised to device at parse" );
    forced.normalizeComputeMode( "pump", false );
    CHECK( forced.compute_mode == Envelope::ComputeMode::Device, "normalisation is idempotent" );

    Envelope still = reparse( "pump", { "1", "add", "width", "2", "2", "compute", "cached" } );
    CHECK( still.resolvedComputeMode() == Envelope::ComputeMode::Cached, "static cached stays cached" );
    still.normalizeComputeMode( "pump", false );
    CHECK( still.compute_mode == Envelope::ComputeMode::Cached, "static cached is not rewritten" );

    Envelope dev = reparse( "pump", { "1", "add", "width", "2", "2", "compute", "device" } );
    CHECK( dev.resolvedComputeMode() == Envelope::ComputeMode::Device, "explicit device on a static slot stays device" );
}

/**
 * @brief Pins that move kind and compute mode survive a toRunstring/parse round-trip.
 */
static void testRunstringRoundtrip() {
    std::printf( "-- unit: move/compute runstring round-trip --\n" );
    Envelope a = reparse( "pump", { "100", "add", "width", "4", "4", "type", "gauss",
                                    "move", "orbit", "2.5", "0.125", "compute", "device" } );
    const std::string r1 = a.toRunstring( "pump", true );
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
    std::vector<std::string> body( toks.begin() + 2, toks.end() );
    Envelope b = reparse( "pump", body );
    const std::string r2 = b.toRunstring( "pump", true );
    CHECK( r1 == r2, "toRunstring -> parse -> toRunstring is a fixed point" );
    CHECK( b.move_kind.size() == 1 && b.move_kind[0] == Envelope::Move::Orbit, "orbit survives the round-trip" );
    CHECK( b.compute_mode == Envelope::ComputeMode::Device, "compute mode survives the round-trip" );
}

/**
 * @brief Pins that a linearly moved field equals the still field shifted by vx*t cells.
 */
static void testLinearMoveShift() {
    std::printf( "-- unit: linear move shifts the field --\n" );
    const int N = 9;
    const Type::real L = 8.0, d = 1.0;
    const Envelope::Dimensions dim( N, N, L, L, d, d );

    Envelope stat;
    stat.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    stat.addTemporal( 0.0, 0.0, 0.0, "constant" );
    stat.finalizeLayers();
    stat.cache.resize( stat.size() );

    Envelope mov;
    mov.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    mov.addMove( Envelope::Move::Linear, 2.0, 0.0 );
    mov.addTemporal( 0.0, 0.0, 0.0, "constant" );
    mov.finalizeLayers();
    mov.cache.resize( mov.size() );

    std::vector<Type::complex> a( N * N ), b( N * N );
    stat.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    mov.calculate( b.data(), 0, dim, 0.0, true, 1.0 );

    int compared = 0;
    for ( int row = 0; row < N; ++row ) {
        for ( int col = 2; col < N; ++col ) {
            CHECK_NEAR( std::abs( b[row * N + col] ), std::abs( a[row * N + col - 2] ), 1e-12,
                        "moved value equals the shifted static value" );
            ++compared;
        }
    }
    CHECK( compared > 0, "shift comparison ran" );

    std::vector<Type::complex> c( N * N );
    mov.calculate( c.data(), 0, dim, 0.0, true, 0.0 );
    for ( int i = 0; i < N * N; ++i )
        CHECK_NEAR( std::abs( c[i] ), std::abs( a[i] ), 1e-12, "movement at t=0 is the identity" );
}

/**
 * @brief Pins custom-move parsing, piecewise-linear interpolation, clamping, and the file form.
 */
static void testCustomMove() {
    std::printf( "-- unit: custom move --\n" );
    Envelope e = reparse( "pump", { "1", "add", "width", "2", "2", "move", "custom", "0,0,0,1,2,1" } );
    CHECK( e.move_kind.size() == 1 && e.move_kind[0] == Envelope::Move::Custom, "custom move parsed" );
    CHECK( e.move_points.size() == 1 && e.move_points[0].size() == 6, "six values = two t,x,y triples" );
    CHECK_NEAR( e.move_points[0][3], 1.0, 1e-12, "second point time" );
    CHECK_NEAR( e.move_points[0][4], 2.0, 1e-12, "second point x" );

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

    Envelope f = reparse( "pump", { "1", "add", "width", "2", "2", "move", "custom", "load", "traj.txt" } );
    CHECK( f.move_kind[0] == Envelope::Move::Custom, "custom-load parsed" );
    CHECK( f.move_custom_path.size() == 1 && f.move_custom_path[0] == "traj.txt", "custom file path stored" );

    const std::string r1 = e.toRunstring( "pump", true );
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

/**
 * @brief Pins that a custom move shifts the field like a hand-computed translation.
 */
static void testCustomMoveShift() {
    std::printf( "-- unit: custom move shifts the field --\n" );
    const int N = 9;
    const Envelope::Dimensions dim( N, N, 8.0, 8.0, 1.0, 1.0 );

    Envelope stat;
    stat.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    stat.addTemporal( 0.0, 0.0, 0.0, "constant" );
    stat.finalizeLayers();
    stat.cache.resize( stat.size() );

    Envelope mov;
    mov.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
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

/**
 * @brief Pins that a still and a moving term with the same temporal profile stay in separate buffers.
 * They cannot share one move, so splitting lets the still term cache while the moving one computes
 * inline; two still terms with the same temporal profile still merge.
 */
static void testStaticMovingSplit() {
    std::printf( "-- unit: static/moving layers do not merge --\n" );
    Envelope e;
    e.addSpacial( 1.0, 2.0, 2.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    e.addTemporal( 0.0, 0.0, 0.0, "constant" );
    e.addSpacial( 0.5, 3.0, 3.0, 5.0, 0.0, 1.0, "gauss", "add", "none" );
    e.addMove( Envelope::Move::Linear, 0.5, 0.0 );
    e.addTemporal( 0.0, 0.0, 0.0, "constant" );
    e.finalizeLayers( std::string(), false );
    CHECK( e.groupSize() == 2, "a static and a moving term do not collapse into one buffer" );

    Envelope s2;
    s2.addSpacial( 1.0, 2.0, 2.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    s2.addTemporal( 0.0, 0.0, 0.0, "constant" );
    s2.addSpacial( 0.5, 3.0, 3.0, 5.0, 0.0, 1.0, "gauss", "add", "none" );
    s2.addTemporal( 0.0, 0.0, 0.0, "constant" );
    s2.finalizeLayers( std::string(), false );
    CHECK( s2.groupSize() == 1, "two static terms still merge" );
}

/**
 * @brief Builds a slot from (amplitude, behaviour) terms on the local grid.
 */
static Envelope makeBehaviourSlot( const std::vector<std::pair<Type::real, std::string>>& terms ) {
    Envelope e;
    for ( const auto& t : terms )
        e.addSpacial( t.first, 1.0, 1.0, 0.0, 0.0, 1.0, "local", t.second, "none" );
    e.finalizeLayers( std::string(), false );
    return e;
}

/**
 * @brief Evaluates a slot and returns the centre pixel of the 5x5 local grid.
 * `local` maps the centre to (0,0), so a width-1 gaussian is exactly its amplitude there.
 */
static Type::complex centreValue( Envelope& e, int group = Envelope::AllGroups ) {
    const int N = 5;
    const Envelope::Dimensions dim( N, N, 4.0, 4.0, 1.0, 1.0 );
    std::vector<Type::complex> buf( (std::size_t)N * N, Type::complex( 0.0, 0.0 ) );
    e.cache.resize( e.size() );
    e.calculate( buf.data(), group, dim, 0.0, true, 0.0 );
    return buf[(std::size_t)2 * N + 2];
}

/**
 * @brief Pins the per-layer behaviour chain, the combine operators, and the moving-chain rule.
 * The first term of a layer seeds the accumulator with its own contribution rather than combining
 * with the zero buffer; later terms combine against it and `replace` resets it. A slot holding a
 * non-add term collapses into one ordered chain buffer instead of the additive fast path.
 */
static void testBehaviourChain() {
    std::printf( "-- unit: behaviour chain --\n" );

    Envelope mul = makeBehaviourSlot( { { 2.0, "multiply" } } );
    CHECK( std::abs( centreValue( mul ) - Type::complex( 2.0, 0.0 ) ) < 1e-12,
           "a first-term multiply seeds the layer (was multiplied by zero)" );

    Envelope ads = makeBehaviourSlot( { { 2.0, "adaptive" } } );
    CHECK( std::abs( centreValue( ads ) - Type::complex( 2.0, 0.0 ) ) < 1e-12,
           "a first-term adaptive seeds the layer (was scaled by zero)" );

    Envelope cplx = makeBehaviourSlot( { { 2.0, "complex" } } );
    CHECK( std::abs( centreValue( cplx ) - Type::complex( 0.0, 2.0 ) ) < 1e-12,
           "a first-term complex writes i*A (was never written)" );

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

    Envelope lone = makeBehaviourSlot( { { 4.0, "multiply" } } );
    CHECK( std::abs( centreValue( lone, 0 ) - Type::complex( 4.0, 0.0 ) ) < 1e-12,
           "a lone layer is seeded on the per-group path" );

    Envelope dm;
    dm.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    dm.addMove( Envelope::Move::Linear, 1.0, 0.0 );
    dm.addSpacial( 2.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "multiply", "none" );
    dm.finalizeLayers( std::string(), false );
    CHECK( dm.behavior.size() == 2 && dm.behavior[1] == Envelope::Behavior::Multiply,
           "a moving non-add term keeps its operator" );
    CHECK( dm.groupSize() == 1 && dm.isChain(), "a non-add term collapses the slot into one chain buffer" );
    CHECK( std::abs( centreValue( dm ) - Type::complex( 2.0, 0.0 ) ) < 1e-12,
           "the moving chain still evaluates A*B" );

    Envelope st;
    st.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    st.addSpacial( 2.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    st.finalizeLayers( std::string(), false );
    CHECK( st.groupSize() == 1 && !st.isChain(), "pure add terms still merge into one additive layer" );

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

    bool threw = false;
    try {
        reparse( "pump", { "1", "add", "10", "10", "0", "0" } );
    } catch ( const std::exception& ) {
        threw = true;
    }
    CHECK( threw, "a positional number where a keyword is expected is rejected" );
}

/**
 * @brief One temporal component of a chain-test term.
 */
struct ChainTemporal {
    std::string kind; ///< `gauss`, `cos`, `iexp` or `constant`.
    Type::real t0, sigma, freq; ///< Component parameters.
};

/**
 * @brief One spatial term of a chain test: a profile, a behaviour and its temporal components.
 */
struct ChainTerm {
    Type::real amp, width, x, exponent; ///< Amplitude, width (both axes), centre x and exponent.
    std::string type, behaviour;        ///< Shape flags and behaviour flags.
    std::vector<ChainTemporal> temporals; ///< Attached temporal components; empty attaches none.
};

/**
 * @brief Host value of one temporal component, from the shared helpers in envelope.hpp.
 */
static Type::complex chainTemporalValue( const ChainTemporal& c, Type::real t ) {
    if ( c.kind == "gauss" ) return Type::complex( gaussian_envelope( t, c.t0, c.sigma, c.freq ), 0.0 );
    if ( c.kind == "cos" ) return Type::complex( gaussian_oscillator( t, c.t0, c.sigma, c.freq ), 0.0 );
    if ( c.kind == "iexp" ) return gaussian_complex_oscillator( t, c.t0, c.sigma, c.freq );
    return Type::complex( 1.0, 0.0 );
}

/**
 * @brief Builds and finalizes a chain from @p terms; with @p at_t set, each term instead carries its
 * temporal factor at that time folded into its amplitude and no temporal component.
 * @note The folded form is the per-term evaluation the host used for every chain: each term's
 * contribution scaled by the product of its temporal components before combining.
 */
static Envelope buildChain( const std::vector<ChainTerm>& terms, const Type::real* at_t = nullptr ) {
    Envelope e;
    for ( const ChainTerm& c : terms ) {
        Type::real amp = c.amp;
        if ( at_t )
            for ( const ChainTemporal& ct : c.temporals ) amp *= Math::real( chainTemporalValue( ct, *at_t ) );
        e.addSpacial( amp, c.width, c.width, c.x, 0.0, c.exponent, c.type, c.behaviour, "none" );
        if ( !at_t )
            for ( const ChainTemporal& ct : c.temporals ) e.addTemporal( ct.t0, ct.sigma, ct.freq, ct.kind );
    }
    e.finalizeLayers( std::string(), false );
    return e;
}

/**
 * @brief Pins the separable / temporal classification of operator chains and the resulting compute modes.
 */
static void testChainSeparability() {
    std::printf( "-- unit: chain separability --\n" );
    const ChainTemporal f{ "gauss", 20.0, 10.0, 1.0 };
    const ChainTemporal g{ "cos", 5.0, 30.0, 0.3 };
    const ChainTemporal h{ "iexp", 10.0, 8.0, 0.0 };
    const ChainTemporal z{ "iexp", 10.0, 8.0, 0.3 };
    const ChainTemporal k{ "constant", 0.0, 1.0, 0.0 };
    struct Case {
        const char* name;
        std::vector<ChainTerm> terms;
        bool separable;
    };
    const auto term = []( const std::string& b, std::vector<ChainTemporal> ts ) {
        return ChainTerm{ 2.0, 10.0, 1.0, 1.0, "gauss", b, std::move( ts ) };
    };
    const std::vector<Case> cases = {
        { "constant multiply chain", { term( "add", { k } ), term( "multiply", { k } ) }, true },
        { "A add, B*f multiply", { term( "add", { k } ), term( "multiply", { f } ) }, true },
        { "A*f multiply B*g", { term( "add", { f } ), term( "multiply", { g } ) }, true },
        { "A*f add B*f", { term( "multiply", { f } ), term( "add", { f } ) }, true },
        { "A*f subtract B add C*f", { term( "add", { f } ), term( "subtract", {} ), term( "add", { f } ) }, false },
        { "A*f subtract B*f", { term( "add", { f } ), term( "subtract", { f } ) }, true },
        { "A*f add B*g", { term( "multiply", { f } ), term( "add", { g } ) }, false },
        { "A max B*f", { term( "add", { k } ), term( "max", { f } ) }, false },
        { "A*f max B*f", { term( "add", { f } ), term( "max", { f } ) }, true },
        { "A*f min B*g", { term( "add", { f } ), term( "min", { g } ) }, false },
        { "A*f average B*f*g", { term( "add", { f, g } ), term( "average", { g, f } ) }, true },
        { "A*f multiply B*iexp(freq 0.3)", { term( "add", { f } ), term( "multiply", { z } ) }, false },
        { "A*f multiply B*iexp(freq 0)", { term( "add", { f } ), term( "multiply", { h } ) }, true },
        { "A*f divide B*g", { term( "add", { f } ), term( "divide", { g } ) }, false },
        { "A*f divide B", { term( "add", { f } ), term( "divide", { k } ) }, true },
        { "A*f, adaptive+add B", { term( "add", { f } ), term( "adaptive+add", {} ) }, true },
        { "A*f, adaptive+divide B", { term( "add", { f } ), term( "adaptive+divide", {} ) }, false },
        { "A*f, replace B*g, add C*g", { term( "add", { f } ), term( "replace", { g } ), term( "add", { g } ) }, true },
        { "A*f, add+conjugate+real B*f", { term( "add", { f } ), term( "add+conjugate+real", { f } ) }, true },
        { "A*f, add+complex B*f", { term( "add", { f } ), term( "add+complex", { f } ) }, true },
    };
    for ( const Case& c : cases ) {
        Envelope e = buildChain( c.terms );
        CHECK( e.isChain(), ( std::string( "is a chain: " ) + c.name ).c_str() );
        CHECK( e.isSeparableChain() == c.separable && e.isTemporalChain() == !c.separable,
               ( std::string( "separability: " ) + c.name ).c_str() );
        CHECK( e.resolvedComputeMode() == ( c.separable ? Envelope::ComputeMode::Cached : Envelope::ComputeMode::Device ),
               ( std::string( "compute mode: " ) + c.name ).c_str() );
        CHECK( !e.chainNeedsHost(), ( std::string( "no host refresh: " ) + c.name ).c_str() );
        e.updateTemporal( 13.0 );
        CHECK( e.temporal_envelope.size() == 1, ( std::string( "one kernel weight: " ) + c.name ).c_str() );
        if ( !c.separable )
            CHECK( std::abs( e.temporal_envelope[0] - Type::complex( 1.0, 0.0 ) ) < 1e-15,
                   ( std::string( "a temporal chain has a unit kernel weight: " ) + c.name ).c_str() );
    }

    Envelope sep = buildChain( { term( "add", { f } ), term( "multiply", { g } ) } );
    sep.updateTemporal( 13.0 );
    const Type::complex fg = chainTemporalValue( f, 13.0 ) * chainTemporalValue( g, 13.0 );
    CHECK( std::abs( sep.temporal_envelope[0] - fg ) < 1e-15, "a separable chain's weight is the product of its factors" );

    Envelope moving = buildChain( { term( "add", { f } ), term( "multiply", { k } ) } );
    moving.addMove( Envelope::Move::Linear, 1.0, 0.0 );
    CHECK( moving.isSeparableChain() && moving.resolvedComputeMode() == Envelope::ComputeMode::Device,
           "a moving separable chain is inlined for its motion" );

    Envelope cached = buildChain( { term( "add", {} ), term( "max", { f } ) } );
    cached.compute_mode = Envelope::ComputeMode::Cached;
    cached.normalizeComputeMode( "pump", false );
    CHECK( cached.compute_mode == Envelope::ComputeMode::Device, "'compute cached' on a temporal chain becomes device" );

    Envelope loaded;
    loaded.addSpacial( 1.0, 10.0, 10.0, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    loaded.addSpacial( 1.0, 10.0, 10.0, 0.0, 0.0, 1.0, "gauss", "multiply", "none" );
    loaded.addTemporal( "drive.txt" );
    loaded.finalizeLayers( std::string(), false );
    CHECK( loaded.isTemporalChain() && loaded.chainNeedsHost(), "a `time load` factor keeps the chain on the host" );
    CHECK( loaded.resolvedComputeMode() == Envelope::ComputeMode::Cached, "a host-refreshed chain resolves to cached" );
    loaded.compute_mode = Envelope::ComputeMode::Device;
    loaded.normalizeComputeMode( "pump", false );
    CHECK( loaded.compute_mode == Envelope::ComputeMode::Cached, "'compute device' on a host-refreshed chain becomes cached" );

    Envelope file_sep;
    file_sep.addSpacial( "profile.npy", 1.0, "add" );
    file_sep.addSpacial( 1.0, 10.0, 10.0, 0.0, 0.0, 1.0, "gauss", "multiply", "none" );
    file_sep.addTemporal( 20.0, 10.0, 1.0, "gauss" );
    file_sep.finalizeLayers( std::string(), false );
    CHECK( file_sep.isSeparableChain() && !file_sep.chainNeedsHost(), "a separable chain may hold a file-loaded term" );

    Envelope file_tmp;
    file_tmp.addSpacial( "profile.npy", 1.0, "add" );
    file_tmp.addSpacial( 1.0, 10.0, 10.0, 0.0, 0.0, 1.0, "gauss", "max", "none" );
    file_tmp.addTemporal( 20.0, 10.0, 1.0, "gauss" );
    file_tmp.finalizeLayers( std::string(), false );
    CHECK( file_tmp.isTemporalChain() && file_tmp.chainNeedsHost(), "a temporal chain with a file-loaded term stays on the host" );
}

/**
 * @brief Pins that a separable chain's cached spatial part times its temporal weight equals the
 * per-term evaluation (each term scaled by its temporal factor before combining) at several times.
 */
static void testSeparableEqualsPerTerm() {
    std::printf( "-- unit: separable chain S(x)*T(t) == per-term evaluation --\n" );
    const ChainTemporal f{ "gauss", 20.0, 10.0, 1.0 };
    const ChainTemporal g{ "cos", 5.0, 30.0, 0.3 };
    const ChainTemporal h{ "gauss", 8.0, 4.0, 2.0 };
    const ChainTemporal z{ "iexp", 10.0, 8.0, 0.0 };
    const std::vector<std::vector<ChainTerm>> chains = {
        { { 30.0, 30.0, 0.0, 4.0, "lattice", "add", {} }, { 1.0, 50.0, 0.0, 8.0, "sech", "multiply", { f } } },
        { { 3.0, 12.0, 1.0, 1.0, "gauss", "add", { g } }, { 2.0, 20.0, -3.0, 2.0, "sech", "subtract", { g } },
          { 4.0, 8.0, 2.0, 1.0, "lorentz", "max", { g } }, { 1.0, 30.0, 0.0, 1.0, "gauss", "min+conjugate", { g } } },
        { { 3.0, 12.0, 1.0, 1.0, "gauss", "add", { f } }, { 0.5, 20.0, -3.0, 1.0, "gauss", "adaptive+complex+add", {} },
          { 2.0, 15.0, 0.0, 1.0, "disk", "replace", { h } }, { 1.0, 25.0, 4.0, 1.0, "parabola", "average+real", { h } },
          { 2.0, 25.0, 0.0, 1.0, "exp", "divide", {} }, { 1.5, 25.0, 0.0, 1.0, "gauss", "multiply", { z, f } } },
    };
    const int N = 16;
    const Envelope::Dimensions dim( N, N, 60.0, 60.0, 4.0, 4.0 );
    for ( std::size_t ci = 0; ci < chains.size(); ++ci ) {
        Envelope sep = buildChain( chains[ci] );
        CHECK( sep.isSeparableChain(), "test chain is separable" );
        std::vector<Type::complex> s( (std::size_t)N * N );
        sep.cache.resize( sep.size() );
        sep.calculate( s.data(), 0, dim, 0.0, true, 0.0 );
        for ( const Type::real t : { 0.0, 7.5, 20.0, 33.0 } ) {
            sep.updateTemporal( t );
            const Type::complex T = sep.temporal_envelope[0];
            Envelope ref = buildChain( chains[ci], &t );
            std::vector<Type::complex> r( (std::size_t)N * N );
            ref.cache.resize( ref.size() );
            ref.calculate( r.data(), 0, dim, 0.0, true, t );
            double scale = 1e-300, worst = 0.0;
            for ( const auto& v : r ) scale = std::max( scale, (double)std::abs( v ) );
            for ( std::size_t i = 0; i < r.size(); ++i ) worst = std::max( worst, (double)std::abs( s[i] * T - r[i] ) / scale );
            char msg[128];
            std::snprintf( msg, sizeof( msg ), "chain %zu: S*T equals the per-term evaluation at t=%.1f (err %.2e)", ci, (double)t, worst );
            CHECK( worst < 1e-13, msg );
        }
    }
}

/**
 * @brief Pins the cache_after keyword's parsing, serialization, and default.
 */
static void testCacheAfterKeyword() {
    std::printf( "-- unit: cache_after keyword --\n" );
    Envelope e = reparse( "pump", { "1", "add", "width", "2", "2", "move", "linear", "1", "0", "cache_after", "5" } );
    CHECK( e.cache_after_steps == 5, "cache_after parsed" );
    const std::string r = e.toRunstring( "pump", true );
    CHECK( r.find( "cache_after 5" ) != std::string::npos, "cache_after serialized" );
    Envelope d = reparse( "pump", { "1", "add", "width", "2", "2" } );
    CHECK( d.cache_after_steps == 10, "cache_after defaults to 10" );
    CHECK( d.toRunstring( "pump", true ).find( "cache_after" ) == std::string::npos, "default cache_after not serialized" );
}

/**
 * @brief Pins that an unknown envelope type, behaviour or ads token raises a runtime_error that
 * names the token and lists the valid ones, instead of a bare out_of_range.
 */
static void testUnknownTokens() {
    std::printf( "-- unit: unknown envelope tokens --\n" );
    const auto message_of = []( const std::vector<std::string>& tokens ) -> std::string {
        try {
            (void)reparse( "pump", tokens );
        } catch ( const std::runtime_error& e ) {
            return e.what();
        } catch ( ... ) {
            return "<wrong exception type>";
        }
        return "<no exception>";
    };

    const std::string bad_type = message_of( { "1", "add", "width", "2", "2", "type", "bogus" } );
    CHECK( bad_type.find( "'bogus'" ) != std::string::npos, "unknown type names the token" );
    CHECK( bad_type.find( "gauss" ) != std::string::npos, "unknown type lists the valid types" );

    const std::string bad_behaviour = message_of( { "1", "bogus", "width", "2", "2" } );
    CHECK( bad_behaviour.find( "'bogus'" ) != std::string::npos, "unknown behaviour names the token" );
    CHECK( bad_behaviour.find( "multiply" ) != std::string::npos, "unknown behaviour lists the valid ones" );

    const std::string bad_ads = message_of( { "1", "add", "width", "2", "2", "ads", "bogus" } );
    CHECK( bad_ads.find( "'bogus'" ) != std::string::npos, "unknown ads value names the token" );
    CHECK( bad_ads.find( "auto" ) != std::string::npos, "unknown ads value lists the keywords" );

    const std::string fine = message_of( { "1", "add", "width", "2", "2", "ads", "auto" } );
    CHECK( fine == "<no exception>", "ads auto still parses" );
}

/**
 * @brief Runs every envelope-movement case and returns non-zero on any failed check.
 */
int main() {
    testParseMoveAndCompute();
    testAutoResolution();
    testRunstringRoundtrip();
    testLinearMoveShift();
    testCustomMove();
    testCustomMoveShift();
    testStaticMovingSplit();
    testBehaviourChain();
    testChainSeparability();
    testSeparableEqualsPerTerm();
    testCacheAfterKeyword();
    testUnknownTokens();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ENVELOPE MOVE CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
