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

int main() {
    testGpscalarSlots();
    testGptetmStateOrder();
    testGating();
    testSyntheticDoc();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL MATRIX REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
