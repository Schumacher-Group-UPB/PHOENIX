/**
 * @file matrix_registry_test.cpp
 * @brief Pins matrix-slot building, allocation gating, state order, and output selection.
 */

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

/**
 * @brief Supplies the guard map that gpscalar's `only_when` conditions are resolved against.
 * @param[in] reservoir [bool] True to enable the reservoir guard.
 * @param[in] stochastic [bool] True to enable the stochastic guard.
  * @return [MatrixBuildOptions] Build options with the requested guards.
 */
static MatrixBuildOptions gpscalarOptions( bool reservoir = true, bool stochastic = false ) {
    MatrixBuildOptions o;
    o.N_c = 64;
    o.N_r = 64;
    o.guards["PHOENIX_USE_RESERVOIR"] = reservoir ? 1 : 0;
    o.guards["PHOENIX_USE_STOCHASTIC"] = stochastic ? 1 : 0;
    return o;
}

/**
 * @brief Pins gpscalar's slots: roles, gating, state order, and the synthesized amp and FFT children.
 */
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

    CHECK( doc.matrix( "psi" ) && !doc.matrix( "psi" )->envelope, "psi is not an envelope" );
    CHECK( doc.matrix( "pump" ) && doc.matrix( "pump" )->envelope, "pump is an envelope matrix" );
    CHECK( reg.slot( "pump_amp" ) && !reg.slot( "pump_amp" )->grid, "pump_amp is a non-grid amplitude slot" );
    const MatrixSlot* fps = reg.slot( "psi_fft" );
    CHECK( fps && fps->fft_scratch && fps->output, "psi_fft spectrum child synthesized + output" );
}

/**
 * @brief Pins gptetm's four state components, their order, and their error-norm membership.
 */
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

/**
 * @brief Pins that the reservoir and stochastic guards gate allocation.
 */
static void testGating() {
    std::printf( "-- unit: allocation gating --\n" );
    selectActiveSystem( "gpscalar" );

    MatrixRegistry off;
    off.build( activeDocument(), gpscalarOptions( false, false ) );
    CHECK( off.slot( "n" ) && !off.slot( "n" )->active, "n inactive without reservoir" );

    MatrixRegistry on;
    on.build( activeDocument(), gpscalarOptions( true, true ) );
    CHECK( on.slot( "n" ) && on.slot( "n" )->active, "n active with reservoir" );
    CHECK( on.slot( "dW" ) && on.slot( "dW" )->active, "dW active with stochastic" );
}

/**
 * @brief Pins slot building from a synthetic document, including state groups and the amp pair.
 */
static void testSyntheticDoc() {
    std::printf( "-- unit: synthetic document --\n" );
    const std::string src =
        "-- Matrices --\n"
        "a : complex64 | complex32 & state & group left\n"
        "b : complex64 & state & group right\n"
        "d : float64 & input\n"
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
    CHECK( reg.slot( "b" )->complex_family, "b is complex" );
    CHECK( reg.slot( "d" ) && !reg.slot( "d" )->complex_family, "d is real" );
    CHECK( reg.slot( "c" )->role == MatrixRole::Input, "c is input" );
    CHECK( r.document.matrix( "c" )->envelope, "c is an envelope matrix" );
    CHECK( reg.slot( "c_amp" ) && reg.slot( "c_amp_next" ), "c amp pair synthesized" );
}

/**
 * @brief Pins the output-selection grammar: names, globs, keywords, and left-to-right `not`/`never`.
 * Tokens evaluate left to right: a name or glob adds matching matrices, `not` subtracts, and
 * `never` clears everything before it, so a lone `--output never` silences both passes.
 */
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

    selectActiveSystem( "gpscalar" );
    MatrixRegistry gp;
    gp.build( activeDocument(), gpscalarOptions( true ) );
    const std::vector<std::string> gp_out = selected( gp, { "mat", "scalar" }, false );
    CHECK( gp_out.size() == 3, "gpscalar runtime output has three matrices" );
    CHECK( has( gp_out, "psi" ) && has( gp_out, "n" ) && has( gp_out, "psi_fft" ),
           "gpscalar runtime output names are the matrix names" );
    CHECK( gp.slot( "psi" ) && gp.slot( "psi" )->output_name == "psi", "psi on-disk name" );
    CHECK( gp.slot( "pump" ) && !gp.slot( "pump" )->output && gp.slot( "pump" )->output_name == "pump",
           "pump is named but not runtime-output" );

    selectActiveSystem( "gptetm" );
    MatrixBuildOptions o;
    o.guards["PHOENIX_USE_RESERVOIR"] = 1;
    MatrixRegistry tetm;
    tetm.build( activeDocument(), o );
    const std::vector<std::string> tetm_out = selected( tetm, { "mat", "scalar" }, false );
    CHECK( tetm_out.size() == 6, "gptetm runtime output has six matrices" );
    for ( const char* n : { "psi_plus", "psi_minus", "n_plus", "n_minus", "psi_plus_fft", "psi_minus_fft" } )
        CHECK( has( tetm_out, n ), "gptetm runtime output name present" );

    CHECK( selected( gp, { "psi" }, false ).size() == 1, "explicit declared name selects one" );
    CHECK( selected( gp, { "scalar" }, false ).empty(), "scalar selects no matrices" );

    const std::vector<std::string> init = selected( gp, { "mat", "scalar" }, true );
    CHECK( has( init, "psi" ) && has( init, "n" ) && has( init, "pump" )
               && has( init, "pulse" ) && has( init, "potential" ) && has( init, "fft_mask" ),
           "initial selection includes the envelope inputs" );

    CHECK( isOutputKeyword( "mat" ) && isOutputKeyword( "scalar" ) && isOutputKeyword( "initial" ),
           "output keywords recognized" );
    CHECK( !isOutputKeyword( "psi" ), "a matrix name is not a keyword" );

    const std::vector<std::string> all_out = selected( gp, { "all" }, false );
    CHECK( all_out.size() == 10, "`all` selects ten grid matrices" );
    CHECK( has( all_out, "psi" ) && has( all_out, "n" ) && has( all_out, "pump" )
               && has( all_out, "pulse" ) && has( all_out, "potential" ) && has( all_out, "fft_mask" )
               && has( all_out, "psi_fft" ) && has( all_out, "rk_error" )
               && has( all_out, "initial_state" ) && has( all_out, "initial_reservoir" ),
           "`all` selects every grid matrix" );
    CHECK( !has( all_out, "pump_amp" ) && !has( all_out, "pump_amp_next" ) && !has( all_out, "dW" ),
           "`all` excludes the 1-D amplitude buffers and the inactive noise field" );
    CHECK( !gp.slot( "pump_amp" )->grid, "amplitude slots are non-grid" );

    const std::vector<std::string> all_but_fft = selected( gp, { "all", "not", "fft*" }, false );
    CHECK( all_but_fft.size() == 8, "`all not fft*` drops both FFT buffers (fft_mask and psi_fft)" );
    CHECK( !has( all_but_fft, "fft_mask" ), "`not fft*` excludes the mask" );
    CHECK( !has( all_but_fft, "psi_fft" ), "`not fft*` also excludes the synthesized psi_fft child" );
    CHECK( has( all_but_fft, "psi" ), "`not fft*` keeps the other matrices" );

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

    CHECK( selected( gp, { "not", "pulse*" }, false ).empty(), "`not pulse*` with an empty start selects nothing" );
    CHECK( has( selected( gp, { "not", "fft*", "all" }, false ), "fft_mask" ),
           "a later `all` re-adds what an earlier `not` removed" );

    CHECK( isOutputKeyword( "never" ), "`never` is a reserved keyword" );
    CHECK( selected( gp, { "never" }, false ).empty(), "`never` selects nothing" );
    CHECK( selected( gp, { "never" }, true ).empty(), "`never` also silences the initial dump" );
    CHECK( selected( gp, { "all", "never" }, false ).empty(), "`never` clears an earlier `all`" );

    const std::initializer_list<const char*> scalar_aliases = { "scalar", "max", "all" };
    CHECK( selectionSelects( { "mat", "scalar" }, scalar_aliases ), "scalar is selected by default" );
    CHECK( !selectionSelects( { "all", "not", "scalar" }, scalar_aliases ), "`all not scalar` deselects scalar" );
    CHECK( !selectionSelects( { "not", "all" }, scalar_aliases ), "`not all` deselects scalar" );
    CHECK( selectionSelects( { "all" }, scalar_aliases ), "`all` implies the scalar series" );
    CHECK( !selectionSelects( { "never" }, scalar_aliases ), "`never` deselects the scalar series" );
    CHECK( !selectionSelects( { "mat" }, scalar_aliases ), "`mat` alone does not select the scalar series" );

    const std::vector<std::string> amp_only = selected( gp, { "*_amp" }, false );
    CHECK( amp_only.size() == 6 && has( amp_only, "pump_amp" ) && has( amp_only, "pulse_amp" )
               && has( amp_only, "potential_amp" ) && has( amp_only, "fft_mask_amp" )
               && has( amp_only, "initial_state_amp" ) && has( amp_only, "initial_reservoir_amp" ),
           "glob `*_amp` matches the amplitude matrices" );
    CHECK( has( selected( gp, { "psi*" }, false ), "psi_fft" ), "glob matches a synthesized name" );
    CHECK( isGlobPattern( "fft*" ) && isGlobPattern( "p?mp" ) && !isGlobPattern( "psi" ), "glob detection" );

    selectActiveSystem( "gpscalar" );
    MatrixBuildOptions multi = gpscalarOptions( true );
    multi.envelope_groups["pump"] = 3;
    MatrixRegistry gp_multi;
    gp_multi.build( activeDocument(), multi );
    CHECK( gp_multi.slot( "pump" ) && gp_multi.slot( "pump" )->group_count == 3, "pump carries three groups" );
    CHECK( has( selected( gp_multi, { "all" }, false ), "pump" ), "`all` selects a multi-group matrix once" );

    const std::vector<OutputToken> toks = parseOutputTokens( { "all", "not", "fft*" } );
    CHECK( toks.size() == 2 && toks[0].pattern == "all" && !toks[0].exclude
               && toks[1].pattern == "fft*" && toks[1].exclude,
           "parseOutputTokens resolves the not prefix" );
}

/**
 * @brief Runs every registry case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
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

