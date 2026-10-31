// Unit tests for the declared-matrix registry: slots, allocation gating,
// state-component ordering and declarative output selection. Host-only.

#include <cstdio>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/matrix_registry.hpp"

using namespace PHOENIX;
using namespace PHOENIX::System;

static int g_checks = 0;
static int g_failures = 0;

#define CHECK( cond, msg )                                                 \
    do {                                                                   \
        ++g_checks;                                                        \
        if ( !( cond ) ) {                                                 \
            ++g_failures;                                                  \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg );   \
        }                                                                  \
    } while ( 0 )

// gpscalar's only_when guards are resolved via the evaluated guard map; the
// test supplies them directly (the guard names are the system file's data).
static MatrixBuildOptions gpscalarOptions( bool reservoir = true, bool stochastic = false ) {
    MatrixBuildOptions o;
    o.N_c = 64;
    o.N_r = 64;
    o.guards["PHOENIX_USE_RESERVOIR"] = reservoir ? 1 : 0;
    o.guards["PHOENIX_USE_STOCHASTIC"] = stochastic ? 1 : 0;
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
    CHECK( psi && psi->fft && psi->fft_mask && *psi->fft_mask == "fft_mask", "psi fft + mask" );

    const MatrixSlot* n = reg.slot( "n" );
    CHECK( n && n->role == MatrixRole::State, "n is state" );
    CHECK( n && n->only_when && *n->only_when == "PHOENIX_USE_RESERVOIR", "n gated by reservoir" );
    CHECK( n && n->error_exclude, "n excluded from the adaptive error norm" );

    const MatrixSlot* pump = reg.slot( "pump" );
    CHECK( pump && pump->role == MatrixRole::Input, "pump is input" );
    CHECK( pump && !pump->complex_family, "pump is real" );

    const MatrixSlot* dW = reg.slot( "dW" );
    CHECK( dW && dW->regen, "dW is regen" );
    CHECK( dW && dW->random, "dW declares a random init" );
    CHECK( dW && !dW->active, "dW inactive while stochastic is off" );

    const std::vector<int> states = reg.stateComponents();
    CHECK( states.size() == 2, "gpscalar has two state components" );
    CHECK( states.size() == 2 && reg.slot( states[0] ).name == "psi", "state[0] == psi" );
    CHECK( states.size() == 2 && reg.slot( states[1] ).name == "n", "state[1] == n" );

    // Envelopes are `& envelope` matrices; the parser synthesizes their amp
    // pair. The `& fft` on psi synthesizes the psi_fft spectrum child.
    CHECK( doc.matrix( "psi" ) && !doc.matrix( "psi" )->envelope, "psi is not an envelope" );
    CHECK( doc.matrix( "pump" ) && doc.matrix( "pump" )->envelope, "pump is an envelope matrix" );
    CHECK( reg.slot( "pump_amp" ) && !reg.slot( "pump_amp" )->grid, "pump_amp is a non-grid amplitude slot" );
    const MatrixSlot* fps = reg.slot( "psi_fft" );
    CHECK( fps && fps->fft_scratch && fps->output, "psi_fft spectrum child synthesized + output" );
}

static void testGptetmStateOrder() {
    std::printf( "-- unit: gptetm state order --\n" );
    selectActiveSystem( "gptetm" );
    MatrixBuildOptions o;
    o.guards["PHOENIX_USE_RESERVOIR"] = 1;
    MatrixRegistry reg;
    reg.build( activeDocument(), o );

    const std::vector<int> states = reg.stateComponents();
    CHECK( states.size() == 4, "gptetm has four state components" );
    const char* expected[] = { "psi_plus", "psi_minus", "n_plus", "n_minus" };
    for ( std::size_t i = 0; i < states.size() && i < 4; ++i )
        CHECK( reg.slot( states[i] ).name == expected[i], "gptetm state order" );

    const MatrixSlot* minus = reg.slot( "psi_minus" );
    CHECK( minus && minus->complex_family, "psi_minus complex" );
    CHECK( !minus->error_exclude, "psi_minus part of the error norm" );
    CHECK( reg.slot( "n_plus" )->error_exclude, "n_plus excluded from the error norm" );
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
}

static void testSyntheticDoc() {
    std::printf( "-- unit: synthetic document --\n" );
    const std::string src =
        "-- Matrices --\n"
        "a : complex64 | complex32 & state & group left\n"
        "b : float64 & state & group right\n"
        "c : complex64 & input & envelope\n"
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

    // gpscalar: output names are the matrix names now (psi, n) plus the
    // synthesized psi_fft spectrum child.
    selectActiveSystem( "gpscalar" );
    MatrixRegistry gp;
    gp.build( activeDocument(), gpscalarOptions( /*reservoir=*/true ) );
    const std::vector<std::string> gp_out = selected( gp, { "mat", "scalar" }, /*initial=*/false );
    CHECK( gp_out.size() == 3, "gpscalar runtime output has three matrices" );
    CHECK( has( gp_out, "psi" ) && has( gp_out, "n" ) && has( gp_out, "psi_fft" ),
           "gpscalar runtime output names are the matrix names" );
    CHECK( gp.slot( "psi" ) && gp.slot( "psi" )->output_name == "psi", "psi on-disk name" );
    CHECK( gp.slot( "pump" ) && !gp.slot( "pump" )->output && gp.slot( "pump" )->output_name == "pump",
           "pump is named but not runtime-output" );

    // gptetm: the declared states + spectra.
    selectActiveSystem( "gptetm" );
    MatrixBuildOptions o;
    o.guards["PHOENIX_USE_RESERVOIR"] = 1;
    MatrixRegistry tetm;
    tetm.build( activeDocument(), o );
    const std::vector<std::string> tetm_out = selected( tetm, { "mat", "scalar" }, /*initial=*/false );
    CHECK( tetm_out.size() == 6, "gptetm runtime output has six matrices" );
    for ( const char* n : { "psi_plus", "psi_minus", "n_plus", "n_minus", "psi_plus_fft", "psi_minus_fft" } )
        CHECK( has( tetm_out, n ), "gptetm runtime output name present" );

    // Explicit name override: a declared name selects one matrix; `scalar`
    // selects none.
    CHECK( selected( gp, { "psi" }, false ).size() == 1, "explicit declared name selects one" );
    CHECK( selected( gp, { "scalar" }, false ).empty(), "scalar selects no matrices" );

    // Initial selection defaults to every matrix with a source (state + input).
    const std::vector<std::string> init = selected( gp, { "mat", "scalar" }, /*initial=*/true );
    CHECK( has( init, "psi" ) && has( init, "n" ) && has( init, "pump" )
               && has( init, "pulse" ) && has( init, "potential" ) && has( init, "fft_mask" ),
           "initial selection includes the envelope inputs" );

    // Keywords are recognized; arbitrary names are not.
    CHECK( isOutputKeyword( "mat" ) && isOutputKeyword( "scalar" ) && isOutputKeyword( "initial" ),
           "output keywords recognized" );
    CHECK( !isOutputKeyword( "psi" ), "a matrix name is not a keyword" );

    // `all` selects every active grid matrix; 1-D amplitude buffers are excluded.
    const std::vector<std::string> all_out = selected( gp, { "all" }, /*initial=*/false );
    CHECK( all_out.size() == 10, "`all` selects ten grid matrices" );
    CHECK( has( all_out, "psi" ) && has( all_out, "n" ) && has( all_out, "pump" )
               && has( all_out, "pulse" ) && has( all_out, "potential" ) && has( all_out, "fft_mask" )
               && has( all_out, "psi_fft" ) && has( all_out, "rk_error" )
               && has( all_out, "initial_state" ) && has( all_out, "initial_reservoir" ),
           "`all` selects every grid matrix" );
    CHECK( !has( all_out, "pump_amp" ) && !has( all_out, "pump_amp_next" ) && !has( all_out, "dW" ),
           "`all` excludes the 1-D amplitude buffers and the inactive noise field" );
    CHECK( !gp.slot( "pump_amp" )->grid, "amplitude slots are non-grid" );

    // `not <pattern>` subtracts from the current set (globs included).
    const std::vector<std::string> all_but_fft = selected( gp, { "all", "not", "fft*" }, /*initial=*/false );
    CHECK( all_but_fft.size() == 8, "`all not fft*` drops both FFT buffers (fft_mask and psi_fft)" );
    CHECK( !has( all_but_fft, "fft_mask" ), "`not fft*` excludes the mask" );
    CHECK( !has( all_but_fft, "psi_fft" ), "`not fft*` also excludes the synthesized psi_fft child" );
    CHECK( has( all_but_fft, "psi" ), "`not fft*` keeps the other matrices" );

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
    CHECK( has( selected( gp, { "not", "fft*", "all" }, false ), "fft_mask" ),
           "a later `all` re-adds what an earlier `not` removed" );

    // `never` is the switch-off marker: it deselects everything after it, so the
    // single-token list written by `--output never` selects nothing in either pass.
    CHECK( isOutputKeyword( "never" ), "`never` is a reserved keyword" );
    CHECK( selected( gp, { "never" }, false ).empty(), "`never` selects nothing" );
    CHECK( selected( gp, { "never" }, /*initial=*/true ).empty(), "`never` also silences the initial dump" );
    CHECK( selected( gp, { "all", "never" }, false ).empty(), "`never` clears an earlier `all`" );

    // The pseudo-keywords (scalar/max/all) go through the same left-to-right
    // evaluation. A raw vector search ignored `not`, so `all not scalar` and
    // `not all` used to keep scalar.txt alive.
    const std::initializer_list<const char*> scalar_aliases = { "scalar", "max", "all" };
    CHECK( selectionSelects( { "mat", "scalar" }, scalar_aliases ), "scalar is selected by default" );
    CHECK( !selectionSelects( { "all", "not", "scalar" }, scalar_aliases ), "`all not scalar` deselects scalar" );
    CHECK( !selectionSelects( { "not", "all" }, scalar_aliases ), "`not all` deselects scalar" );
    CHECK( selectionSelects( { "all" }, scalar_aliases ), "`all` implies the scalar series" );
    CHECK( !selectionSelects( { "never" }, scalar_aliases ), "`never` deselects the scalar series" );
    CHECK( !selectionSelects( { "mat" }, scalar_aliases ), "`mat` alone does not select the scalar series" );

    // Globs match the declared name.
    const std::vector<std::string> amp_only = selected( gp, { "*_amp" }, false );
    CHECK( amp_only.size() == 6 && has( amp_only, "pump_amp" ) && has( amp_only, "pulse_amp" )
               && has( amp_only, "potential_amp" ) && has( amp_only, "fft_mask_amp" )
               && has( amp_only, "initial_state_amp" ) && has( amp_only, "initial_reservoir_amp" ),
           "glob `*_amp` matches the amplitude matrices" );
    CHECK( has( selected( gp, { "psi*" }, false ), "psi_fft" ), "glob matches a synthesized name" );
    CHECK( isGlobPattern( "fft*" ) && isGlobPattern( "p?mp" ) && !isGlobPattern( "psi" ), "glob detection" );

    // Multi-group: `all` still selects the matrix once; the writer iterates groups.
    selectActiveSystem( "gpscalar" );
    MatrixBuildOptions multi = gpscalarOptions( /*reservoir=*/true );
    multi.envelope_groups["pump"] = 3;
    MatrixRegistry gp_multi;
    gp_multi.build( activeDocument(), multi );
    CHECK( gp_multi.slot( "pump" ) && gp_multi.slot( "pump" )->group_count == 3, "pump carries three groups" );
    CHECK( has( selected( gp_multi, { "all" }, false ), "pump" ), "`all` selects a multi-group matrix once" );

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

