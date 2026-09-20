// matrix_registry_test.cpp — host-only unit tests for the C1 subplan-04
// MatrixRegistry: building the declared-slot list from a SystemDocument, the
// ordered `state` component list, the synthesized `envelope` init layers and
// the allocation gate.
//
// No CUDA, no Vulkan, no device.

#include <cstdio>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/matrix_registry.hpp"

using namespace PHOENIX;
using namespace PHOENIX::System;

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

static MatrixBuildOptions gpscalarOptions( bool reservoir = true, bool stochastic = false, bool dense = false ) {
    MatrixBuildOptions o;
    o.N_c = 64;
    o.N_r = 64;
    o.use_reservoir = reservoir;
    o.use_stochastic = stochastic;
    o.use_fft = true;
    o.use_twin_mode = false;
    o.dense = dense;
    return o;
}

static void testGpscalarSlots() {
    std::printf( "-- unit: gpscalar matrix registry --\n" );
    selectActiveSystem( "gpscalar" );
    const SystemDocument& doc = activeDocument();

    MatrixRegistry reg;
    reg.build( doc, gpscalarOptions() );

    CHECK( reg.size() == doc.matrices.size(), "one slot per declared matrix" );

    const MatrixSlot* psi = reg.slot( "psi" );
    CHECK( psi != nullptr, "psi slot exists" );
    CHECK( psi && psi->role == MatrixRole::State, "psi is state" );
    CHECK( psi && psi->complex_family, "psi is complex" );
    CHECK( psi && psi->active, "psi is unconditional" );

    const MatrixSlot* n = reg.slot( "n" );
    CHECK( n && n->role == MatrixRole::State, "n is state" );
    CHECK( n && n->only_when && *n->only_when == "PHOENIX_USE_RESERVOIR", "n gated by reservoir" );

    const MatrixSlot* pump = reg.slot( "pump" );
    CHECK( pump && pump->role == MatrixRole::Input, "pump is input" );
    CHECK( pump && !pump->complex_family, "pump is real" );

    const MatrixSlot* dW = reg.slot( "dW" );
    CHECK( dW && dW->regen, "dW is regen" );
    CHECK( dW && !dW->active, "dW inactive while stochastic is off" );

    // The ordered state list is what subplans 10/11 consume.
    const std::vector<int> states = reg.stateComponents();
    CHECK( states.size() == 2, "gpscalar has two state components" );
    CHECK( states.size() == 2 && reg.slot( states[0] ).name == "psi", "state[0] == psi" );
    CHECK( states.size() == 2 && reg.slot( states[1] ).name == "n", "state[1] == n" );

    // Synthesized envelope init layers.
    const MatrixSlot* initialState = reg.slot( "psi" );
    bool has_envelope = false;
    for ( const InitLayer& l : initialState->init )
        if ( l.kind == InitKind::Envelope && l.arg == "initialState" ) has_envelope = true;
    CHECK( has_envelope, "psi gets an envelope initialState layer" );

    const MatrixSlot* pulse = reg.slot( "pulse" );
    bool pulse_env = false;
    for ( const InitLayer& l : pulse->init )
        if ( l.kind == InitKind::Envelope && l.arg == "pulse" ) pulse_env = true;
    CHECK( pulse_env, "pulse gets an envelope pulse layer" );

    // dW declares `init random gaussian`.
    const MatrixSlot* dw = reg.slot( "dW" );
    bool dw_random = false;
    for ( const InitLayer& l : dw->init )
        if ( l.kind == InitKind::Random ) dw_random = true;
    CHECK( dw_random, "dW declares a random init layer" );
}

static void testGptetmStateOrder() {
    std::printf( "-- unit: gptetm state order --\n" );
    selectActiveSystem( "gptetm" );
    MatrixBuildOptions o;
    o.use_twin_mode = true;
    o.use_reservoir = true;
    o.use_fft = true;
    MatrixRegistry reg;
    reg.build( activeDocument(), o );

    const std::vector<int> states = reg.stateComponents();
    CHECK( states.size() == 4, "gptetm has four state components" );
    const char* expected[] = { "psi_plus", "psi_minus", "n_plus", "n_minus" };
    for ( std::size_t i = 0; i < states.size() && i < 4; ++i )
        CHECK( reg.slot( states[i] ).name == expected[i], "gptetm state order" );

    const MatrixSlot* minus = reg.slot( "psi_minus" );
    CHECK( minus && minus->complex_family, "psi_minus complex" );
}

static void testGating() {
    std::printf( "-- unit: allocation gating --\n" );
    selectActiveSystem( "gpscalar" );

    MatrixRegistry off;
    off.build( activeDocument(), gpscalarOptions( /*reservoir=*/false, /*stochastic=*/false ) );
    CHECK( off.slot( "n" ) && !off.slot( "n" )->active, "n inactive without reservoir" );

    MatrixRegistry on;
    on.build( activeDocument(), gpscalarOptions( /*reservoir=*/true, /*stochastic=*/true ) );
    CHECK( on.slot( "n" ) && on.slot( "n" )->active, "n active with reservoir" );
    CHECK( on.slot( "dW" ) && on.slot( "dW" )->active, "dW active with stochastic" );

    MatrixRegistry dense;
    dense.build( activeDocument(), gpscalarOptions( /*reservoir=*/false, /*stochastic=*/false, /*dense=*/true ) );
    CHECK( dense.slot( "n" ) && dense.slot( "n" )->active, "-dense forces n active" );
    CHECK( dense.slot( "dW" ) && dense.slot( "dW" )->active, "-dense forces dW active" );
}

static void testSyntheticDoc() {
    std::printf( "-- unit: synthetic document --\n" );
    const std::string src =
        "-- Matrices --\n"
        "a : complex64 | complex32 & matrix & state & group left\n"
        "b : float64 & matrix & state & group right\n"
        "c : complex64 & matrix & input\n"
        "-- Envelopes --\n"
        "envA : target a, complex, spatial\n"
        "-- Kernel --\n"
        "    out(a)[i] = in(a)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "synthetic" );
    CHECK( r.ok(), "synthetic doc parses" );

    MatrixRegistry reg;
    reg.build( r.document, MatrixBuildOptions{} );
    CHECK( reg.stateComponents().size() == 2, "two state components" );
    CHECK( reg.stateComponentsInGroup( "left" ).size() == 1, "left group has one state" );
    CHECK( reg.stateComponentsInGroup( "right" ).size() == 1, "right group has one state" );
    CHECK( !reg.slot( "b" )->complex_family, "b is real" );
    CHECK( reg.slot( "c" )->role == MatrixRole::Input, "c is input" );
    bool env = false;
    for ( const InitLayer& l : reg.slot( "a" )->init )
        if ( l.kind == InitKind::Envelope && l.arg == "envA" ) env = true;
    CHECK( env, "a has the synthesized envA layer" );
}

static void testOutputSelection() {
    std::printf( "-- unit: declarative output selection --\n" );

    const auto selected = []( const MatrixRegistry& reg, const std::vector<std::string>& keys, bool initial ) {
        std::vector<std::string> out;
        for ( const MatrixSlot& s : reg.slots() ) {
            if ( !s.active ) continue;
            if ( initial ? selectedForInitialOutput( s, keys ) : selectedForRuntimeOutput( s, keys ) ) out.push_back( s.output_name );
        }
        return out;
    };
    const auto has = []( const std::vector<std::string>& v, const std::string& n ) {
        for ( const std::string& s : v ) if ( s == n ) return true;
        return false;
    };

    // gpscalar: default `mat,scalar` reproduces the old fileoutputkeys.
    selectActiveSystem( "gpscalar" );
    MatrixRegistry gp;
    gp.build( activeDocument(), gpscalarOptions( /*reservoir=*/true ) );
    const std::vector<std::string> gp_out = selected( gp, { "mat", "scalar" }, /*initial=*/false );
    CHECK( gp_out.size() == 3, "gpscalar runtime output has three matrices" );
    CHECK( has( gp_out, "wavefunction_plus" ) && has( gp_out, "reservoir_plus" ) && has( gp_out, "fft_plus" ),
           "gpscalar runtime output names match the old list" );
    CHECK( gp.slot( "psi" ) && gp.slot( "psi" )->output_name == "wavefunction_plus", "psi on-disk name" );
    CHECK( gp.slot( "pump" ) && !gp.slot( "pump" )->output && gp.slot( "pump" )->output_name == "pump_plus",
           "pump is named but not runtime-output" );

    // gptetm: the full six-name list.
    selectActiveSystem( "gptetm" );
    MatrixBuildOptions o;
    o.use_twin_mode = true;
    o.use_reservoir = true;
    o.use_fft = true;
    MatrixRegistry tetm;
    tetm.build( activeDocument(), o );
    const std::vector<std::string> tetm_out = selected( tetm, { "mat", "scalar" }, /*initial=*/false );
    CHECK( tetm_out.size() == 6, "gptetm runtime output has six matrices" );
    for ( const char* n : { "wavefunction_plus", "wavefunction_minus", "reservoir_plus", "reservoir_minus", "fft_plus", "fft_minus" } )
        CHECK( has( tetm_out, n ), "gptetm runtime output name present" );

    // Explicit name override: a declared name selects one matrix; `scalar`
    // selects none.
    CHECK( selected( gp, { "psi" }, false ).size() == 1, "explicit declared name selects one" );
    CHECK( has( selected( gp, { "psi" }, false ), "wavefunction_plus" ), "explicit name resolves to on-disk name" );
    CHECK( selected( gp, { "wavefunction_plus" }, false ).size() == 1, "explicit on-disk name selects one" );
    CHECK( selected( gp, { "scalar" }, false ).empty(), "scalar selects no matrices" );

    // Initial selection defaults to every matrix with a source (state + input).
    const std::vector<std::string> init = selected( gp, { "mat", "scalar" }, /*initial=*/true );
    CHECK( has( init, "wavefunction_plus" ) && has( init, "reservoir_plus" ) && has( init, "pump_plus" )
               && has( init, "pulse_plus" ) && has( init, "potential_plus" ) && has( init, "fft_mask_plus" ),
           "initial selection includes the envelope inputs" );

    // Keywords are recognized; arbitrary names are not.
    CHECK( isOutputKeyword( "mat" ) && isOutputKeyword( "scalar" ) && isOutputKeyword( "initial" ),
           "output keywords recognized" );
    CHECK( !isOutputKeyword( "psi" ), "a matrix name is not a keyword" );
}

int main() {
    testGpscalarSlots();
    testGptetmStateOrder();
    testGating();
    testSyntheticDoc();
    testOutputSelection();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL MATRIX REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
