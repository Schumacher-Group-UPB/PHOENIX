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

    // C1 subplan 19: envelopes are `& envelope` matrices; the parser synthesizes
    // their amp pair, and no envelope init layer is synthesized.
    CHECK( doc.matrix( "psi" ) && !doc.matrix( "psi" )->envelope, "psi is not an envelope" );
    CHECK( doc.matrix( "pump" ) && doc.matrix( "pump" )->envelope, "pump is an envelope matrix" );
    CHECK( reg.slot( "pump_amp" ) && !reg.slot( "pump_amp" )->grid, "pump_amp is a non-grid amplitude slot" );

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
        "c : complex64 & matrix & input & envelope\n"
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
    CHECK( r.document.matrix( "c" )->envelope, "c is an envelope matrix" );
    CHECK( reg.slot( "c_amp" ) && reg.slot( "c_amp_next" ), "c amp pair synthesized" );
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

    // --- C1 subplan 18: `all`, globs, `not`, multi-group selection ---

    // `all` selects every active grid matrix; 1-D amplitude buffers are excluded.
    // C1 subplan 19 adds the initial_state / initial_reservoir envelope inputs.
    const std::vector<std::string> all_out = selected( gp, { "all" }, /*initial=*/false );
    CHECK( all_out.size() == 10, "`all` selects ten grid matrices" );
    CHECK( has( all_out, "wavefunction_plus" ) && has( all_out, "reservoir_plus" ) && has( all_out, "pump_plus" )
               && has( all_out, "pulse_plus" ) && has( all_out, "potential_plus" ) && has( all_out, "fft_plus" )
               && has( all_out, "fft_mask_plus" ) && has( all_out, "rk_error" )
               && has( all_out, "initial_state" ) && has( all_out, "initial_reservoir" ),
           "`all` selects every grid matrix" );
    CHECK( !has( all_out, "pump_amp" ) && !has( all_out, "pump_amp_next" ) && !has( all_out, "dW" ),
           "`all` excludes the 1-D amplitude/noise buffers" );
    CHECK( !gp.slot( "pump_amp" )->grid && !gp.slot( "dW" )->grid, "amplitude/noise slots are non-grid" );

    // `not <pattern>` subtracts from the current set (globs included).
    const std::vector<std::string> all_but_fft = selected( gp, { "all", "not", "fft*" }, /*initial=*/false );
    CHECK( all_but_fft.size() == 8, "`all not fft*` drops the two FFT buffers" );
    CHECK( !has( all_but_fft, "fft_plus" ) && !has( all_but_fft, "fft_mask_plus" ), "`not fft*` excludes both fft buffers" );
    CHECK( has( all_but_fft, "wavefunction_plus" ), "`not fft*` keeps the other matrices" );

    // Whitespace/comma/`not` tokenization is equivalent.
    const auto names = []( const std::vector<std::string>& v ) {
        std::string s;
        for ( const std::string& n : v ) { if ( !s.empty() ) s += ','; s += n; }
        return s;
    };
    CHECK( names( selected( gp, { "all", "not", "pulse*" }, false ) )
               == names( selected( gp, { "all not pulse*" }, false ) ),
           "whitespace-separated tokens parse like separate tokens" );
    CHECK( names( selected( gp, { "all,not,fft*" }, false ) ) == names( all_but_fft ),
           "comma-separated tokens parse like separate tokens" );

    // `not` alone (nothing added) selects nothing; last match wins.
    CHECK( selected( gp, { "not", "pulse*" }, false ).empty(), "`not pulse*` with an empty start selects nothing" );
    CHECK( has( selected( gp, { "not", "fft*", "all" }, false ), "fft_plus" ),
           "a later `all` re-adds what an earlier `not` removed" );

    // Globs match the declared name and the on-disk alias.
    const std::vector<std::string> amp_only = selected( gp, { "*_amp" }, false );
    CHECK( amp_only.size() == 6 && has( amp_only, "pump_amp" ) && has( amp_only, "pulse_amp" )
               && has( amp_only, "potential_amp" ) && has( amp_only, "fft_mask_amp" )
               && has( amp_only, "initial_state_amp" ) && has( amp_only, "initial_reservoir_amp" ),
           "glob `*_amp` matches the amplitude matrices" );
    CHECK( has( selected( gp, { "wave*" }, false ), "wavefunction_plus" ), "glob matches the on-disk alias" );
    CHECK( isGlobPattern( "fft*" ) && isGlobPattern( "p?mp" ) && !isGlobPattern( "psi" ), "glob detection" );

    // Multi-group: `all` still selects the matrix once; the writer iterates groups.
    selectActiveSystem( "gpscalar" );
    MatrixBuildOptions multi = gpscalarOptions( /*reservoir=*/true );
    multi.envelope_groups["pump"] = 3;
    MatrixRegistry gp_multi;
    gp_multi.build( activeDocument(), multi );
    CHECK( gp_multi.slot( "pump" ) && gp_multi.slot( "pump" )->group_count == 3, "pump carries three groups" );
    CHECK( has( selected( gp_multi, { "all" }, false ), "pump_plus" ), "`all` selects a multi-group matrix once" );

    // Token parser resolves `not` and the `all`-only keyword set.
    const std::vector<OutputToken> toks = parseOutputTokens( { "all", "not", "fft*" } );
    CHECK( toks.size() == 2 && toks[0].pattern == "all" && !toks[0].exclude
               && toks[1].pattern == "fft*" && toks[1].exclude,
           "parseOutputTokens resolves the not prefix" );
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
