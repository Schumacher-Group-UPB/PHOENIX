/**
 * @file system_parser_test.cpp
 * @brief Pins the system-file grammar and the diagnostics it produces for malformed input.
 */

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "system/definition/builtin_systems.hpp"
#include "system/definition/system_document.hpp"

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

/**
 * @brief Reports whether any collected diagnostic mentions @p needle.
 * @param[in] r [const SystemParseResult&] Parse result to search.
 * @param[in] needle [const std::string&] Substring to look for.
  * @return [bool] True when any diagnostic message contains @p needle.
 */
static bool hasMessage( const SystemParseResult& r, const std::string& needle ) {
    for ( const Diagnostic& d : r.diagnostics )
        if ( d.message.find( needle ) != std::string::npos ) return true;
    return false;
}

/**
 * @brief Pins the smallest valid file: one parameter, one state matrix, one compute kernel.
 */
static void testMinimal() {
    std::printf( "-- unit: minimal system file --\n" );
    const std::string src =
        "-- Parameters --\n"
        "gamma_c : float64 = 0.15\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";

    const SystemParseResult r = parseSystemSource( src, "minimal" );
    CHECK( r.ok(), "minimal file parses" );
    CHECK( r.document.name == "minimal", "name falls back to the source name" );
    CHECK( r.document.params.size() == 1 && r.document.params[0].name == "gamma_c", "one parameter" );
    CHECK( r.document.matrices.size() == 1 && r.document.matrices[0].role == MatrixRole::State, "one state matrix" );
    CHECK( r.document.kernels.size() == 1 && r.document.kernels[0].kind == KernelKind::Compute, "one compute kernel" );
    CHECK( !r.document.hasSsfm(), "no SSFM blocks => SSFM unavailable" );

    const KernelBlock& k = r.document.kernels[0];
    CHECK( k.inputs.size() == 1 && k.inputs[0].name == "psi" && !k.inputs[0].is_output, "in(psi) recorded" );
    CHECK( k.outputs.size() == 1 && k.outputs[0].name == "psi" && k.outputs[0].is_output, "out(psi) recorded" );
    CHECK( k.body.find( "out(psi)[i] = in(psi)[i];" ) != std::string::npos, "body stored verbatim" );
    CHECK( r.document.findMatrix( "psi" ) == 0 && r.document.findParameter( "gamma_c" ) == 0, "index lookups" );
}

/// A file using every construct the grammar supports.
static const char* kFullSrc = R"SRC(-- System --
name : gpscalar
version : 1

-- Parameters --
gamma_c : float64 = 0.15 & range [0, inf)
gamma_r : float64 = 1.0
g_c     : float64 = 0.01 & unit ps^-1 & description "Cavity interaction strength." & example "--system gpscalar g_c 0.01" & live
n_pulses : int32 = 1
use_fft : bool = false
mode : string = "default"
magic_timestep : float64 | float32 = FORMULA(2.0 * pi / N_c)

-- Matrices --
psi_plus  : complex64 | complex32 = 0.0 & state & output
psi_minus : complex64 | complex32 & state & only_when GUARD_TETM
n_plus    : complex64 | complex32 & state & only_when GUARD_RESERVOIR
filtermat_plus : float16 = 1.0 & input
pump_plus : complex64 | complex32 = 0.0 & input & envelope
dW        : float64 | float32 & auxiliary & regen & only_when GUARD_STOCHASTIC & init random gaussian
copy_src  : complex64 & input & init copy psi_plus
fft_plus  : complex64 | complex32 & auxiliary & fft mask filtermat_plus
out_only  : float32 & auxiliary & output

-- Guards --
GUARD_TETM       : psi_minus not empty
GUARD_RESERVOIR  : n_plus not empty or pump_plus not empty
GUARD_STOCHASTIC : dW != 0 and gamma_c > 0.0

-- Kernel --
    var wf = in(psi_plus)[i];
    var gc = gamma_c;
    out(psi_plus)[i] = wf * gc;

-- Kernel SSFM Linear --
    out(psi_plus)[i] = in(psi_plus)[i];

-- Kernel SSFM Nonlinear --
    out(psi_plus)[i] = in(psi_plus)[i];

-- Kernel SSFM Independent --
    out(psi_plus)[i] = in(psi_plus)[i];

-- Summation Hook --
    out(psi_plus)[i] += dW[i];
)SRC";

/**
 * @brief Pins the full fixture: attributes, formulas, guards, init layers, SSFM blocks, and the hook.
 */
static void testFull() {
    std::printf( "-- unit: full system file --\n" );
    const SystemParseResult r = parseSystemSource( kFullSrc, "gpscalar.system" );
    if ( !r.ok() ) {
        std::printf( "%s\n", formatDiagnostics( r.diagnostics, "gpscalar.system" ).c_str() );
    }
    CHECK( r.ok(), "full file parses" );

    const SystemDocument& d = r.document;
    CHECK( d.name == "gpscalar" && d.version == "1", "system metadata" );

    CHECK( d.params.size() == 7, "seven parameters" );
    const ParameterDecl* gc = d.parameter( "gamma_c" );
    CHECK( gc && gc->type.kind == ScalarKind::Numeric && gc->type.primary() == PHOENIX::DSL::VectorType::Float64,
           "gamma_c float64" );
    CHECK( gc && gc->range.has_value() && gc->range->min == 0.0 && gc->range->min_inclusive
               && std::isinf( gc->range->max ) && !gc->range->max_inclusive,
           "gamma_c range [0, inf)" );
    const ParameterDecl* gcc = d.parameter( "g_c" );
    CHECK( gcc && gcc->unit == "ps^-1" && gcc->live, "g_c unit + live attribute" );
    CHECK( gcc && gcc->description == "Cavity interaction strength.", "g_c description parsed" );
    CHECK( gcc && gcc->examples.size() == 1 && gcc->examples[0].find( "g_c" ) != std::string::npos,
           "g_c example parsed" );
    const ParameterDecl* np = d.parameter( "n_pulses" );
    CHECK( np && np->type.primary() == PHOENIX::DSL::VectorType::Int32, "n_pulses int32" );
    const ParameterDecl* uf = d.parameter( "use_fft" );
    CHECK( uf && uf->type.kind == ScalarKind::Bool && uf->default_text == "false", "use_fft bool default" );
    const ParameterDecl* md = d.parameter( "mode" );
    CHECK( md && md->type.kind == ScalarKind::String && md->default_text == "default", "quoted string default" );
    const ParameterDecl* mt = d.parameter( "magic_timestep" );
    CHECK( mt && mt->derived_formula.has_value()
               && mt->derived_formula->kind == ExprAst::Kind::Binary
               && mt->derived_formula->op == "/",
           "derived FORMULA parsed to an AST" );

    CHECK( d.matrices.size() == 12, "twelve matrices" );
    const MatrixDecl* ps = d.matrix( "psi_plus" );
    CHECK( ps && ps->role == MatrixRole::State && ps->output, "psi_plus state + output" );
    CHECK( ps && ps->default_text == "0.0" && ps->init.size() == 1 && ps->init[0].kind == InitKind::Default
               && ps->init[0].arg == "0.0",
           "'= 0.0' after the type is the default (a default init layer)" );
    const MatrixDecl* pm = d.matrix( "psi_minus" );
    CHECK( pm && pm->role == MatrixRole::State && pm->only_when && *pm->only_when == "GUARD_TETM",
           "psi_minus only_when guard" );
    const MatrixDecl* dw = d.matrix( "dW" );
    CHECK( dw && dw->regen && dw->only_when && *dw->only_when == "GUARD_STOCHASTIC", "dW regen + guard" );
    CHECK( dw && dw->init.size() == 1 && dw->init[0].kind == InitKind::Random && dw->init[0].arg == "gaussian",
           "dW random init layer" );
    const MatrixDecl* fp = d.matrix( "fft_plus" );
    CHECK( fp && fp->fft && fp->fft_mask && *fp->fft_mask == "filtermat_plus", "fft + mask" );
    const MatrixDecl* fps = d.matrix( "fft_plus_fft" );
    CHECK( fps && fps->fft_target && *fps->fft_target == "fft_plus", "fft spectrum child synthesized" );
    const MatrixDecl* cs = d.matrix( "copy_src" );
    CHECK( cs && cs->init.size() == 1 && cs->init[0].kind == InitKind::Copy && cs->init[0].arg == "psi_plus",
           "copy init layer" );
    const MatrixDecl* pp = d.matrix( "pump_plus" );
    CHECK( pp && pp->envelope, "pump_plus is an & envelope matrix" );
    CHECK( d.matrix( "pump_plus_amp" ) && d.matrix( "pump_plus_amp_next" ), "amp pair synthesized" );
    const MatrixDecl* oo = d.matrix( "out_only" );
    CHECK( oo && oo->role == MatrixRole::Auxiliary && oo->output, "'& output' is a flag, not a role" );
    const std::vector<int> states = d.stateMatrices();
    CHECK( states.size() == 3 && states[0] == 0 && states[1] == 1 && states[2] == 2, "ordered state list" );

    const std::vector<int> envs = d.envelopeMatrices();
    CHECK( envs.size() == 1 && d.matrices[(std::size_t)envs[0]].name == "pump_plus", "one envelope matrix" );

    CHECK( d.guards.size() == 3, "three guards" );
    const GuardDecl* gt = d.guard( "GUARD_TETM" );
    CHECK( gt && gt->expr.kind == ExprAst::Kind::NotEmpty && gt->expr.text == "psi_minus", "not-empty guard" );
    const GuardDecl* gr = d.guard( "GUARD_RESERVOIR" );
    CHECK( gr && gr->expr.kind == ExprAst::Kind::Binary && gr->expr.op == "or" && gr->expr.children.size() == 2,
           "or guard" );
    const GuardDecl* gs = d.guard( "GUARD_STOCHASTIC" );
    CHECK( gs && gs->expr.kind == ExprAst::Kind::Binary && gs->expr.op == "and", "and guard" );

    CHECK( d.kernels.size() == 4, "compute + three SSFM kernels" );
    CHECK( d.hasSsfm(), "SSFM available when all three blocks exist" );
    const KernelBlock* kc = d.kernel( KernelKind::Compute );
    CHECK( kc && kc->body.find( "out(psi_plus)[i] = wf * gc;" ) != std::string::npos, "compute body verbatim" );
    bool scalar_gc = false;
    for ( const std::string& s : kc->scalars )
        if ( s == "gamma_c" ) scalar_gc = true;
    CHECK( scalar_gc, "compute body references gamma_c" );

    CHECK( d.summation.has_value(), "summation hook present" );
    bool hook_dw = false, hook_out = false;
    if ( d.summation ) {
        for ( const BindingDecl& b : d.summation->bindings ) {
            if ( b.name == "dW" && !b.is_output ) hook_dw = true;
            if ( b.name == "psi_plus" && b.is_output ) hook_out = true;
        }
    }
    CHECK( hook_dw && hook_out, "summation hook bindings" );
}

/**
 * @brief Pins the three embedded systems as parsed by the same parser as external files.
 */
static void testBuiltins() {
    std::printf( "-- unit: embedded built-in systems --\n" );

    CHECK( Builtin::names().size() == 3, "three built-in systems" );
    CHECK( Builtin::names()[0] == "gpscalar" && Builtin::names()[1] == "gptetm"
               && Builtin::names()[2] == "nlse2d", "built-in order" );
    CHECK( Builtin::contains( "gpscalar" ) && Builtin::contains( "gptetm" )
               && Builtin::contains( "nlse2d" ), "contains()" );
    CHECK( !Builtin::contains( "nope" ), "contains() rejects unknown" );
    CHECK( Builtin::text( "gpscalar" ) != nullptr && Builtin::text( "gptetm" ) != nullptr
               && Builtin::text( "nlse2d" ) != nullptr, "text() returns sources" );
    CHECK( Builtin::text( "nope" ) == nullptr, "text() nullptr for unknown" );

    const SystemParseResult gs = parseSystemSource( Builtin::text( "gpscalar" ), "gpscalar" );
    if ( !gs.ok() ) {
        std::printf( "%s\n", formatDiagnostics( gs.diagnostics, "gpscalar" ).c_str() );
    }
    CHECK( gs.ok(), "gpscalar parses" );

    const SystemDocument& d = gs.document;
    CHECK( d.name == "gpscalar" && d.version == "1", "gpscalar metadata" );

    CHECK( d.params.size() == 11, "gpscalar has eleven parameters" );
    CHECK( !d.parameter( "g_pm" ) && !d.parameter( "delta_LT" ) && !d.parameter( "minus_i_over_h_bar_s" ),
           "gpscalar declares no TE/TM-only parameter" );
    const ParameterDecl* dtd = d.parameter( "dt_default" );
    CHECK( dtd && dtd->derived_formula && dtd->type.primary() == PHOENIX::DSL::VectorType::Float64,
           "dt_default is a real derived parameter" );
    const ParameterDecl* gc = d.parameter( "gamma_c" );
    CHECK( gc && gc->type.primary() == PHOENIX::DSL::VectorType::Float64 && gc->default_text == "0.15",
           "gamma_c default/type" );
    CHECK( gc && gc->range.has_value() && gc->range->min == 0.0 && gc->range->min_inclusive
               && std::isinf( gc->range->max ) && !gc->range->max_inclusive,
           "gamma_c range [0, inf)" );
    CHECK( gc && gc->unit == "ps^-1" && gc->live, "gamma_c unit + live" );
    const ParameterDecl* mes = d.parameter( "m_eff_scaled" );
    CHECK( mes && mes->derived_formula && mes->description.find( "Kinetic prefactor" ) != std::string::npos,
           "derived parameter takes its description from a continuation line" );
    const ParameterDecl* dw = d.parameter( "stochastic_amplitude" );
    CHECK( dw && dw->default_text == "0.0", "stochastic_amplitude default" );

    CHECK( d.matrix( "psi_plus" ) == nullptr && d.matrix( "psi_minus" ) == nullptr, "no plus/minus matrices" );
    const MatrixDecl* ps = d.matrix( "psi" );
    CHECK( ps && ps->role == MatrixRole::State && ps->output, "psi state + output" );
    const MatrixDecl* np = d.matrix( "n" );
    CHECK( np && np->role == MatrixRole::State && np->only_when && *np->only_when == "PHOENIX_USE_RESERVOIR",
           "n gated by reservoir" );
    const MatrixDecl* dWm = d.matrix( "dW" );
    CHECK( dWm && dWm->regen && dWm->only_when && *dWm->only_when == "PHOENIX_USE_STOCHASTIC",
           "dW regen + stochastic guard" );
    CHECK( dWm && dWm->init.size() == 1 && dWm->init[0].kind == InitKind::Random, "dW random init" );
    CHECK( dWm && dWm->init.size() == 1 && dWm->init[0].scale == "stochastic_amplitude",
           "dW noise scaled by stochastic_amplitude" );
    CHECK( ps && ps->fft && ps->fft_mask && *ps->fft_mask == "fft_mask", "psi fft + mask" );
    CHECK( d.matrix( "psi_fft" ) != nullptr, "psi_fft spectrum child synthesized" );
    const std::vector<int> states = d.stateMatrices();
    CHECK( states.size() == 2, "two state components (psi, n)" );

    const MatrixDecl* pulse = d.matrix( "pulse" );
    CHECK( pulse && pulse->envelope && pulse->role == MatrixRole::Input, "pulse is an input envelope matrix" );
    const MatrixDecl* init = d.matrix( "initial_state" );
    CHECK( init && init->envelope, "initial_state is an envelope matrix" );
    CHECK( d.matrix( "pulse_amp" ) && d.matrix( "pulse_amp_next" ), "pulse amp pair synthesized" );
    CHECK( d.matrix( "initial_state_amp" ), "initial_state amp pair synthesized" );

    CHECK( d.guards.size() == 5, "five guards" );
    CHECK( d.guard( "PHOENIX_USE_TETM" ) == nullptr, "no TETM guard in the scalar system" );
    const GuardDecl* sto = d.guard( "PHOENIX_USE_STOCHASTIC" );
    CHECK( sto && sto->expr.kind == ExprAst::Kind::Binary && sto->expr.op == ">", "stochastic guard comparison" );

    CHECK( d.kernels.size() == 4 && d.hasSsfm(), "compute + SSFM trio" );
    const KernelBlock* kc = d.kernel( KernelKind::Compute );
    CHECK( kc && kc->body.find( "out(psi)[i] = wf_plus;" ) != std::string::npos, "compute body present" );
    CHECK( kc && kc->body.find( "psi_minus" ) == std::string::npos
               && kc->body.find( "psi_plus" ) == std::string::npos
               && kc->body.find( "in_wf_plus" ) == std::string::npos,
           "scalar body has no TETM/minus/legacy names" );
    bool scalar_gc = false;
    for ( const std::string& s : kc->scalars )
        if ( s == "gamma_c" ) scalar_gc = true;
    CHECK( scalar_gc, "compute body references gamma_c" );
    bool accessor_ok = false;
    for ( const BindingDecl& b : kc->inputs )
        if ( b.name == "psi" ) accessor_ok = true;
    CHECK( accessor_ok, "compute body binds in(psi)" );

    CHECK( d.summation.has_value(), "summation hook present" );
    bool hook_dw = false;
    if ( d.summation )
        for ( const BindingDecl& b : d.summation->bindings )
            if ( b.name == "dW" ) hook_dw = true;
    CHECK( hook_dw, "summation hook references dW" );

    const SystemParseResult gt = parseSystemSource( Builtin::text( "gptetm" ), "gptetm" );
    if ( !gt.ok() ) {
        std::printf( "%s\n", formatDiagnostics( gt.diagnostics, "gptetm" ).c_str() );
    }
    CHECK( gt.ok(), "gptetm parses" );
    CHECK( gt.document.name == "gptetm", "gptetm metadata" );
    CHECK( gt.document.params.size() == 14, "gptetm has fourteen parameters" );
    const ParameterDecl* gpm = gt.document.parameter( "g_pm" );
    CHECK( gpm && gpm->default_text == "-6.0e-7", "negative default preserved" );
    const ParameterDecl* mis = gt.document.parameter( "minus_i_over_h_bar_s" );
    CHECK( mis && mis->derived_formula && mis->type.primary() == PHOENIX::DSL::VectorType::Complex64,
           "minus_i_over_h_bar_s is a complex derived parameter" );
    const MatrixDecl* gdw = gt.document.matrix( "dW" );
    CHECK( gdw && gdw->init.size() == 1 && gdw->init[0].scale == "stochastic_amplitude",
           "gptetm dW noise scaled by stochastic_amplitude" );
    CHECK( gt.document.matrices.size() == 44, "gptetm has the plus/minus matrix set + synthesized amps" );
    const MatrixDecl* gtm = gt.document.matrix( "psi_minus" );
    CHECK( gtm && gtm->role == MatrixRole::State && !gtm->only_when, "gptetm psi_minus unconditional" );
    CHECK( gt.document.stateMatrices().size() == 4, "gptetm four state components" );
    CHECK( gt.document.guard( "PHOENIX_USE_TETM" ) == nullptr, "gptetm declares no (dead) TETM guard" );
    const KernelBlock* gtk = gt.document.kernel( KernelKind::Compute );
    CHECK( gtk && gtk->body.find( "out(psi_plus)[i] = result;" ) != std::string::npos
               && gtk->body.find( "out(psi_minus)[i] = result;" ) != std::string::npos,
           "gptetm compute body has both twin branches" );
    CHECK( gtk && gtk->body.find( "in_wf_plus" ) == std::string::npos, "gptetm accessor rewrite applied" );

    const SystemParseResult nl = parseSystemSource( Builtin::text( "nlse2d" ), "nlse2d" );
    if ( !nl.ok() ) {
        std::printf( "%s\n", formatDiagnostics( nl.diagnostics, "nlse2d" ).c_str() );
    }
    CHECK( nl.ok(), "nlse2d parses" );
    CHECK( nl.document.hasSsfm(), "nlse2d declares the SSFM trio" );
    const MatrixDecl* nlpsi = nl.document.matrix( "psi" );
    CHECK( nlpsi && nlpsi->fft, "nlse2d psi carries & fft" );
    const KernelBlock* nlauto = nl.document.kernel( KernelKind::SsfmNonlinear );
    CHECK( nlauto && nlauto->auto_body && nlauto->body.empty(), "nlse2d SSFM nonlinear is 'auto'" );
    const KernelBlock* nlind = nl.document.kernel( KernelKind::SsfmIndependent );
    CHECK( nlind && !nlind->auto_body && nlind->body.find( "out(psi)[i] = in(psi)[i];" ) != std::string::npos,
           "nlse2d SSFM independent copies the state" );
}

/**
 * @brief Pins the `& envelope` rules: legal on an input, illegal on a state, never hand-declared.
 */
static void testKindNamespaces() {
    std::printf( "-- unit: envelope declaration rules --\n" );
    const std::string ok_src =
        "-- Matrices --\n"
        "psi : complex64 & state\n"
        "pulse : complex64 & input & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = 0;\n";
    const SystemParseResult r = parseSystemSource( ok_src, "names.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "names.system" ).c_str() );
    CHECK( r.ok(), "input envelope matrix accepted" );
    CHECK( r.document.matrix( "pulse" )->envelope && r.document.matrix( "pulse_amp" ), "amp synthesized" );

    const std::string bad_src =
        "-- Matrices --\n"
        "psi : complex64 & state & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = 0;\n";
    const SystemParseResult rb = parseSystemSource( bad_src, "bad.system" );
    CHECK( !rb.ok() && hasMessage( rb, "state" ) && hasMessage( rb, "envelope" ),
           "state + envelope rejected" );

    const std::string dup_amp =
        "-- Matrices --\n"
        "psi : complex64 & state\n"
        "pulse : complex64 & input & envelope\n"
        "pulse_amp : complex64 & auxiliary\n"
        "-- Kernel --\n"
        "    out(psi)[i] = 0;\n";
    const SystemParseResult rd = parseSystemSource( dup_amp, "dup.system" );
    CHECK( !rd.ok() && hasMessage( rd, "must not be declared by hand" ),
           "hand-declared synthesized amp rejected" );
}

/**
 * @brief Pins `& file_name`: the on-disk name, its fallback to the matrix name, and its rejections.
 */
static void testFileNaming() {
    std::printf( "-- unit: file naming --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 & state & output & file_name wavefunction_plus\n"
        "n   : complex64 & state & file_name reservoir_plus\n"
        "pump : complex64 & input & file_name pump_plus\n"
        "aux : complex64 & auxiliary\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "out.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "out.system" ).c_str() );
    CHECK( r.ok(), "file naming parses" );

    const MatrixDecl* psi = r.document.matrix( "psi" );
    CHECK( psi && psi->output && psi->file_name == "wavefunction_plus" && psi->fileName() == "wavefunction_plus",
           "& output & file_name sets flag + name" );
    const MatrixDecl* n = r.document.matrix( "n" );
    CHECK( n && !n->output && n->fileName() == "reservoir_plus", "& file_name alone is name-only" );
    const MatrixDecl* pump = r.document.matrix( "pump" );
    CHECK( pump && !pump->output && pump->fileName() == "pump_plus", "input file_name" );
    const MatrixDecl* aux = r.document.matrix( "aux" );
    CHECK( aux && aux->file_name.empty() && aux->fileName() == "aux", "fileName() falls back to the matrix name" );

    const std::string dup =
        "-- Matrices --\n"
        "a : complex64 & state & output & file_name same\n"
        "b : complex64 & state & output & file_name same\n"
        "-- Kernel --\n"
        "    out(a)[i] = in(a)[i];\n";
    const SystemParseResult rd = parseSystemSource( dup, "dup.system" );
    CHECK( !rd.ok() && hasMessage( rd, "more than one matrix" ), "duplicate file name rejected" );

    const std::string too_many =
        "-- Matrices --\n"
        "a : complex64 & state & file_name one two\n"
        "-- Kernel --\n"
        "    out(a)[i] = in(a)[i];\n";
    const SystemParseResult rt = parseSystemSource( too_many, "many.system" );
    CHECK( !rt.ok() && hasMessage( rt, "needs exactly one file name" ), "& file_name rejects extra tokens" );
}

/**
 * @brief Pins that a malformed source fails and names @p needle in its diagnostics.
 * @param[in] label [const char*] Name of the case, reported on failure.
 * @param[in] src [const std::string&] Malformed system source.
 * @param[in] needle [const std::string&] Substring the diagnostics must contain.
 */
static void expectError( const char* label, const std::string& src, const std::string& needle ) {
    const SystemParseResult r = parseSystemSource( src, "bad.system" );
    CHECK( !r.ok(), label );
    if ( !r.ok() && !hasMessage( r, needle ) ) {
        ++g_failures;
        std::printf( "FAIL [%s] expected diagnostic containing '%s', got:\n%s\n", label, needle.c_str(),
                     formatDiagnostics( r.diagnostics, "bad.system" ).c_str() );
    }
    ++g_checks;
}

/**
 * @brief Pins the diagnostics for malformed files, all collected in a single pass.
 */
static void testInvalid() {
    std::printf( "-- unit: invalid system files --\n" );

    expectError( "missing kernel block",
                 "-- Parameters --\nfoo : float64 = 1.0\n",
                 "missing required '-- Kernel --'" );

    expectError( "unknown datatype",
                 "-- Parameters --\nfoo : quantum = 1.0\n-- Kernel --\nx\n",
                 "unknown datatype 'quantum'" );

    expectError( "duplicate name",
                 "-- Parameters --\nx : float64 = 1.0\nx : float64 = 2.0\n-- Kernel --\nx\n",
                 "already declared" );

    expectError( "unknown guard reference",
                 "-- Matrices --\nm : complex64 & state & only_when NOPE\n-- Kernel --\nout(m)[i] = 0;\n",
                 "unknown guard 'NOPE'" );

    expectError( "real state matrix",
                 "-- Matrices --\nn : float64 | float32 & state\n-- Kernel --\nout(n)[i] = in(n)[i];\n",
                 "state matrix 'n' must be complex" );

    expectError( "in()/out() on a non-state matrix",
                 "-- Matrices --\nm : complex64 & input\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "only valid for a state matrix" );

    expectError( "retired Envelopes section",
                 "-- Envelopes --\np : target nope, complex\n-- Kernel --\nx\n",
                 "retired" );

    expectError( "unknown matrix attribute",
                 "-- Matrices --\nm : complex64 & bogus\n-- Kernel --\nx\n",
                 "unknown matrix attribute 'bogus'" );

    expectError( "unknown parameter attribute",
                 "-- Parameters --\np : float64 = 1.0 & bogus\n-- Kernel --\nx\n",
                 "unknown parameter attribute 'bogus'" );

    expectError( "description needs a value",
                 "-- Parameters --\np : float64 = 1.0 & description\n-- Kernel --\nx\n",
                 "'description' needs a value" );

    expectError( "partial SSFM set",
                 "-- Kernel --\nx\n-- Kernel SSFM Linear --\ny\n",
                 "all three" );

    expectError( "malformed guard",
                 "-- Guards --\nG : (a and)\n-- Kernel --\nx\n",
                 "expected an identifier" );

    expectError( "declaration outside a section",
                 "foo : float64 = 1.0\n-- Kernel --\nx\n",
                 "declaration outside of a section" );

    expectError( "unknown section",
                 "-- Bogus --\n-- Kernel --\nx\n",
                 "unknown section" );

    expectError( "unterminated range",
                 "-- Parameters --\np : float64 = 1.0 & range [0\n-- Kernel --\nx\n",
                 "unterminated range" );

    expectError( "precision not highest-first",
                 "-- Parameters --\np : float32 | float64 = 1.0\n-- Kernel --\nx\n",
                 "highest first" );

    expectError( "reserved name",
                 "-- Parameters --\nmatrix : float64 = 1.0\n-- Kernel --\nx\n",
                 "reserved name" );

    const std::string multi =
        "-- Parameters --\n"
        "a : quantum = 1.0\n"
        "-- Matrices --\n"
        "m : complex64 & state & only_when NOPE\n"
        "-- Kernel --\n"
        "out(m)[i] = 0;\n";
    const SystemParseResult r = parseSystemSource( multi, "multi.system" );
    CHECK( !r.ok(), "multi-error file rejected" );
    CHECK( r.diagnostics.size() >= 2, "multiple diagnostics collected in one pass" );

    bool line_ok = false;
    for ( const Diagnostic& d : r.diagnostics ) {
        if ( d.message.find( "unknown datatype" ) != std::string::npos ) {
            line_ok = ( d.line == 2 ) && d.source_line.find( "a : quantum" ) != std::string::npos;
        }
    }
    CHECK( line_ok, "diagnostic carries line number + source line" );

    const std::string rendered = formatDiagnostics( r.diagnostics, "multi.system" );
    CHECK( rendered.find( "multi.system:" ) != std::string::npos, "diagnostics rendered with the source name" );
}

/**
 * @brief Pins the `stability_omega` key of `-- System --`: acceptance, absence and its diagnostics.
 */
static void testStabilityOmega() {
    std::printf( "-- unit: stability_omega --\n" );
    const auto source = []( const std::string& system_lines ) {
        return "-- System --\n" + system_lines +
               "-- Parameters --\n"
               "g_c : float64 = 0.1\n"
               "-- Matrices --\n"
               "psi : complex64 | complex32 & state\n"
               "-- Kernel --\n"
               "out(psi)[i] = in(psi)[i];\n";
    };

    const SystemParseResult ok = parseSystemSource(
        source( "name : s\nstability_omega : max(g_c * abs2(in(psi)), 0.5 * g_c) / 2\n" ), "s.system" );
    if ( !ok.ok() ) std::printf( "%s\n", formatDiagnostics( ok.diagnostics, "s.system" ).c_str() );
    CHECK( ok.ok(), "a stability_omega line parses" );
    CHECK( ok.document.stability_omega == "max(g_c * abs2(in(psi)), 0.5 * g_c) / 2",
           "the expression is stored verbatim, commas included" );
    CHECK( ok.document.stability_omega_line == 3, "the declaration line is recorded" );

    const SystemParseResult none = parseSystemSource( source( "name : s\n" ), "s.system" );
    CHECK( none.ok() && none.document.stability_omega.empty() && none.document.stability_omega_line == 0,
           "a system without the line has no stability expression" );

    CHECK( hasMessage( parseSystemSource( source( "stability_omega :\n" ), "s.system" ), "no expression" ),
           "an empty expression is rejected" );
    CHECK( hasMessage( parseSystemSource( source( "stability_omega : g_c * (abs2(in(psi))\n" ), "s.system" ), "unbalanced" ),
           "an unbalanced expression is rejected" );
    CHECK( hasMessage( parseSystemSource( source( "stability_omega : g_c\nstability_omega : 2 * g_c\n" ), "s.system" ),
                       "duplicate 'stability_omega'" ),
           "a second declaration is rejected" );
    CHECK( hasMessage( parseSystemSource( source( "stability_omegas : g_c\n" ), "s.system" ), "stability_omega)" ),
           "the unknown-key diagnostic lists stability_omega" );

    for ( const char* name : { "gpscalar", "gptetm", "nlse2d" } ) {
        const SystemParseResult r = parseSystemSource( Builtin::text( name ), name );
        CHECK( r.ok() && !r.document.stability_omega.empty(), "built-in systems declare stability_omega" );
    }
}

/**
 * @brief Pins the `-- Observables --` section: reducers, attributes, and its diagnostics.
 */
static void testObservables() {
    std::printf( "-- unit: -- Observables -- section --\n" );
    const std::string src =
        "-- Parameters --\n"
        "g_c : float64 = 0.1\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "n   : complex64 | complex32 & state\n"
        "-- Observables --\n"
        "norm     : sum cabs2(in(psi))\n"
        "max_dens : absmax cabs2(in(psi)) & unit 1/mum^2\n"
        "left     : sum cabs2(in(psi)) * step(0.0 - coord_x)\n"
        "         & key analysis & every 3\n"
        "phase    : field arg(in(psi))\n"
        "curv     : none lap(cabs2(in(psi))) & every 2\n"
        "-- Kernel --\n"
        "out(psi)[i] = in(psi)[i];\n";

    const SystemParseResult r = parseSystemSource( src, "obs.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "obs.system" ).c_str() );
    CHECK( r.ok(), "observables file parses" );
    CHECK( r.document.observables.size() == 5, "five observables" );

    const SystemDocument& d = r.document;
    CHECK( d.findObservable( "norm" ) == 0, "observable index lookup" );
    const ObservableDecl* norm = d.findObservable( "norm" ) >= 0 ? &d.observables[0] : nullptr;
    CHECK( norm && norm->reducer == "sum" && norm->key == "scalar", "norm: sum / scalar" );
    CHECK( norm && norm->expression == "cabs2(in(psi))", "norm expression captured" );

    const ObservableDecl* mx = d.findObservable( "max_dens" ) >= 0 ? &d.observables[1] : nullptr;
    CHECK( mx && mx->reducer == "absmax" && mx->unit == "1/mum^2", "absmax + unit" );

    const ObservableDecl* lf = d.findObservable( "left" ) >= 0 ? &d.observables[2] : nullptr;
    CHECK( lf && lf->key == "analysis" && lf->every == 3, "analysis key + every" );

    const ObservableDecl* ph = d.findObservable( "phase" ) >= 0 ? &d.observables[3] : nullptr;
    const ObservableDecl* cv = d.findObservable( "curv" ) >= 0 ? &d.observables[4] : nullptr;
    CHECK( ph && ph->reducer == "field" && ph->expression == "arg(in(psi))", "field reducer" );
    CHECK( cv && cv->reducer == "field" && cv->expression == "lap(cabs2(in(psi)))" && cv->every == 2, "none is an alias of field" );

    expectError( "unknown reducer",
                 "-- Matrices --\nm : complex64 & state\n-- Observables --\no : median cabs2(in(m))\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "unknown reducer" );
    expectError( "unbalanced parentheses",
                 "-- Matrices --\nm : complex64 & state\n-- Observables --\no : sum cabs2(in(m)\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "unbalanced parentheses" );
    expectError( "bad observable key",
                 "-- Matrices --\nm : complex64 & state\n-- Observables --\no : sum cabs2(in(m)) & key bogus\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "key must be" );
    expectError( "duplicate observable",
                 "-- Matrices --\nm : complex64 & state\n-- Observables --\no : sum cabs2(in(m))\no : mean cabs2(in(m))\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "already declared as a observable" );
}

/**
 * @brief Pins typed and complex derived parameters and their declaration-order rules.
 */
static void testDerivedFormulas() {
    std::printf( "-- unit: typed and complex derived parameters --\n" );
    const std::string src =
        "-- Parameters --\n"
        "h : float64 | float32 = 2.0\n"
        "k : float64 | float32 = FORMULA(-0.5 * h * h / dx)\n"
        "  & description \"Typed real.\" & unit ps\n"
        "c : complex64 | complex32 = FORMULA(minus_i / h)\n"
        "u : float64 | float32 = FORMULA(k + pi + m_e / e_e)\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "derived" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "derived" ).c_str() );
    CHECK( r.ok(), "typed/complex formula file parses" );

    const ParameterDecl* k = r.document.parameter( "k" );
    CHECK( k && k->derived_formula && k->type.primary() == PHOENIX::DSL::VectorType::Float64,
           "typed real formula keeps its declared type" );
    CHECK( k && k->description == "Typed real." && k->unit == "ps",
           "typed formula takes its attributes from a continuation line" );
    CHECK( k && k->derived_formula->kind == ExprAst::Kind::Binary && k->derived_formula->op == "/",
           "typed formula AST root is the division" );
    const ParameterDecl* c = r.document.parameter( "c" );
    CHECK( c && c->derived_formula && c->type.primary() == PHOENIX::DSL::VectorType::Complex64,
           "complex formula parameter" );
    const ParameterDecl* u = r.document.parameter( "u" );
    CHECK( u && u->derived_formula && u->type.numeric.size() == 2
               && u->type.numeric[0] == PHOENIX::DSL::VectorType::Float64
               && u->type.numeric[1] == PHOENIX::DSL::VectorType::Float32,
           "typed float64 | float32 formula over the SI built-ins" );
}

/**
 * @brief Pins the diagnostics a derived formula raises.
 */
static void testDerivedFormulaErrors() {
    std::printf( "-- unit: derived-parameter diagnostics --\n" );
    const std::string tail = "-- Matrices --\npsi : complex64 & state\n-- Kernel --\nout(psi)[i] = in(psi)[i];\n";

    expectError( "formula forward reference",
                 "-- Parameters --\na : float64 = FORMULA(b * 2.0)\nb : float64 = 1.0\n" + tail,
                 "'b' is declared later" );
    expectError( "formula unknown identifier",
                 "-- Parameters --\na : float64 = FORMULA(nope * dx)\n" + tail,
                 "unknown identifier 'nope'" );
    expectError( "formula unknown identifier (not a built-in)",
                 "-- Parameters --\na : float64 = FORMULA(N * 2.0)\n" + tail,
                 "unknown identifier 'N'" );
    for ( const char* tv : { "t", "dt", "t_max" } )
        expectError( "formula over a per-step time built-in",
                     "-- Parameters --\na : float64 = FORMULA(2.0 * " + std::string( tv ) + ")\n" + tail,
                     "'" + std::string( tv ) + "' changes during a run; derived parameters are evaluated at setup" );
    expectError( "formula takes no range",
                 "-- Parameters --\na : float64 = FORMULA(2.0 * dx) & range [0, 1]\n" + tail,
                 "a FORMULA parameter takes no range or value set" );
    expectError( "parameter shadows an SI built-in",
                 "-- Parameters --\nm_e : float64 = 1.0\n" + tail,
                 "'m_e' is a built-in scalar" );
    expectError( "complex base parameter",
                 "-- Parameters --\nz : complex64 = 1.0\n" + tail,
                 "complex types are only allowed for derived parameters" );
    expectError( "bool formula",
                 "-- Parameters --\nz : bool = FORMULA(1.0)\n" + tail,
                 "must be numeric" );
    expectError( "parameter shadows a built-in",
                 "-- Parameters --\ndx : float64 = 1.0\n" + tail,
                 "'dx' is a built-in scalar" );
    expectError( "complex dt_default",
                 "-- Parameters --\ndt_default : complex64 | complex32 = FORMULA(minus_i)\n" + tail,
                 "'dt_default' is the reserved default-timestep parameter" );
}

/**
 * @brief Pins `& init random <flavour> [scale <parameter>]` and its diagnostics.
 */
static void testInitRandomScale() {
    std::printf( "-- unit: init random scale --\n" );
    const std::string ok_src =
        "-- Parameters --\n"
        "amp : float64 | float32 = 0.5\n"
        "-- Matrices --\n"
        "psi : complex64 & state\n"
        "noise : complex64 | complex32 & auxiliary & regen & init random gaussian scale amp\n"
        "plain : complex64 | complex32 & auxiliary & regen & init random uniform\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i] + noise[i] + plain[i];\n";
    const SystemParseResult r = parseSystemSource( ok_src, "scale" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "scale" ).c_str() );
    CHECK( r.ok(), "init random scale parses" );
    const MatrixDecl* n = r.document.matrix( "noise" );
    CHECK( n && n->init.size() == 1 && n->init[0].kind == InitKind::Random && n->init[0].arg == "gaussian"
               && n->init[0].scale == "amp",
           "scale parameter recorded on the random layer" );
    const MatrixDecl* p = r.document.matrix( "plain" );
    CHECK( p && p->init.size() == 1 && p->init[0].scale.empty(), "no scale => empty" );

    const std::string tail = "-- Kernel --\nout(psi)[i] = in(psi)[i];\n";
    expectError( "scale names an unknown parameter",
                 "-- Matrices --\npsi : complex64 & state\n"
                 "noise : complex64 & auxiliary & regen & init random gaussian scale nope\n" + tail,
                 "scales its noise by unknown parameter 'nope'" );
    expectError( "scale names a string parameter",
                 "-- Parameters --\nlbl : string = x\n-- Matrices --\npsi : complex64 & state\n"
                 "noise : complex64 & auxiliary & regen & init random gaussian scale lbl\n" + tail,
                 "non-numeric parameter 'lbl'" );
    expectError( "malformed scale clause",
                 "-- Matrices --\npsi : complex64 & state\n"
                 "noise : complex64 & auxiliary & regen & init random gaussian amp\n" + tail,
                 "expected '& init random <flavour> [scale <parameter>]'" );
}

/// Grammar-v2 fixture: `&`-separated attributes, continuation lines, and `//` comments.
static const char* kV2Src = R"SRC(// full-line comment before any section
-- Parameters --
h     : float64 | float32 = 2.0      // trailing comment
      & range (0, 10]                // range via '&'
      & unit "ps^-1"
      & description "Uses & and // inside quotes" & example "--system x h 2"
      & example "--system x h 3"
      & live
mode  : string = "x // y" & set {"x // y", z} & structural
k     : float64 | float32 = FORMULA(-0.5 * h * h / dx)
      & description "A typed FORMULA with its attributes on a continuation line." & unit ps

-- Matrices --
psi   : complex64 | complex32 = 0.0 & state & output & file_name wavefunction
      & fft mask mask
      & init envelope seed
seed  : complex64 | complex32 = 0.0 & input & envelope
mask  : float64 | float32 = 1.0 & input & envelope
noise : complex64 | complex32 & auxiliary & regen & init random gaussian scale h
aux   : float32 & auxiliary & count 3 & group g & label "A & B"

-- Observables --
norm  : sum cabs2(in(psi)) & unit 1
edge  : max cabs2(in(psi)) * step(coord_x)   // trailing comment
      & key analysis & every 4

-- Kernel --
    // Bodies stay verbatim: '#' is the preprocessor here.
    #if 1
    out(psi)[i] = in(psi)[i] + noise[i] + aux[i];
    #endif
)SRC";

/**
 * @brief Pins the v2 declaration form: `&`-separated attributes, continuation lines, trailing comments.
 */
static void testGrammarV2() {
    std::printf( "-- unit: grammar v2 --\n" );
    const SystemParseResult r = parseSystemSource( kV2Src, "v2.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "v2.system" ).c_str() );
    CHECK( r.ok(), "v2 file parses" );
    const SystemDocument& d = r.document;

    const ParameterDecl* h = d.parameter( "h" );
    CHECK( h && h->default_text == "2.0", "default survives a trailing comment" );
    CHECK( h && h->range && h->range->min == 0.0 && !h->range->min_inclusive && h->range->max == 10.0
               && h->range->max_inclusive,
           "'& range (0, 10]' on a continuation line" );
    CHECK( h && h->unit == "ps^-1", "quoted unit" );
    CHECK( h && h->description == "Uses & and // inside quotes", "'&' and '//' inside a quoted description kept" );
    CHECK( h && h->examples.size() == 2 && h->examples[1] == "--system x h 3", "repeatable example" );
    CHECK( h && h->live && !h->restart && !h->structural, "live" );

    const ParameterDecl* mode = d.parameter( "mode" );
    CHECK( mode && mode->default_text == "x // y", "'//' inside a quoted default kept" );
    CHECK( mode && mode->set.size() == 2 && mode->set[0] == "x // y" && mode->set[1] == "z", "'& set {...}'" );
    CHECK( mode && mode->structural && !mode->live, "structural" );

    const ParameterDecl* k = d.parameter( "k" );
    CHECK( k && k->derived_formula && k->unit == "ps"
               && k->description == "A typed FORMULA with its attributes on a continuation line.",
           "typed FORMULA + continuation attributes" );

    const MatrixDecl* psi = d.matrix( "psi" );
    CHECK( psi && psi->role == MatrixRole::State && psi->output, "state + output" );
    CHECK( psi && psi->file_name == "wavefunction" && psi->fileName() == "wavefunction", "file_name" );
    CHECK( psi && psi->fft && psi->fft_mask && *psi->fft_mask == "mask", "fft mask on a continuation line" );
    CHECK( psi && psi->default_text == "0.0" && psi->init.size() == 2 && psi->init[0].kind == InitKind::Default
               && psi->init[1].kind == InitKind::Envelope && psi->init[1].arg == "seed",
           "default layer first, then the declared init layers" );
    const MatrixDecl* seed = d.matrix( "seed" );
    CHECK( seed && seed->role == MatrixRole::Input && seed->envelope, "input envelope" );
    const MatrixDecl* noise = d.matrix( "noise" );
    CHECK( noise && noise->role == MatrixRole::Auxiliary && noise->regen && noise->default_text.empty()
               && noise->init.size() == 1 && noise->init[0].kind == InitKind::Random
               && noise->init[0].arg == "gaussian" && noise->init[0].scale == "h",
           "init random <flavour> scale <param>" );
    const MatrixDecl* aux = d.matrix( "aux" );
    CHECK( aux && aux->group_count == 3 && aux->group && *aux->group == "g" && aux->label == "A & B",
           "count / group / quoted label with '&'" );

    const int ni = d.findObservable( "norm" );
    const int ei = d.findObservable( "edge" );
    CHECK( ni >= 0 && d.observables[(std::size_t)ni].unit == "1" && d.observables[(std::size_t)ni].key == "scalar",
           "observable '& unit'" );
    CHECK( ei >= 0 && d.observables[(std::size_t)ei].key == "analysis" && d.observables[(std::size_t)ei].every == 4
               && d.observables[(std::size_t)ei].expression == "cabs2(in(psi)) * step(coord_x)",
           "observable '& key' / '& every' on a continuation line; trailing comment stripped" );

    const KernelBlock* kc = d.kernel( KernelKind::Compute );
    CHECK( kc && kc->body.find( "#if 1" ) != std::string::npos, "'#' inside a body is kept" );

    const SystemParseResult rl = parseSystemSource( "-- Parameters --\n"
                                                    "p : float64 = 1.0\n"
                                                    "  & bogus\n"
                                                    "-- Kernel --\nx\n",
                                                    "line.system" );
    bool line_ok = false;
    for ( const Diagnostic& dg : rl.diagnostics )
        if ( dg.message.find( "unknown parameter attribute 'bogus'" ) != std::string::npos )
            line_ok = dg.line == 3 && dg.source_line.find( "& bogus" ) != std::string::npos;
    CHECK( line_ok, "a continuation-line error reports the continuation line" );
}

/**
 * @brief Pins that every removed v1 form is rejected with a diagnostic naming its replacement.
 */
static void testRemovedForms() {
    std::printf( "-- unit: removed v1 forms --\n" );
    const std::string kernel = "-- Kernel --\nout(psi)[i] = in(psi)[i];\n";
    const std::string mats = "-- Matrices --\npsi : complex64 & state\n";

    expectError( "'& matrix'",
                 "-- Matrices --\npsi : complex64 & matrix & state\n" + kernel,
                 "'& matrix' was removed: every declaration in -- Matrices -- is a matrix; delete it" );
    expectError( "'& default <v>'",
                 "-- Matrices --\npsi : complex64 & state & default 0.0\n" + kernel,
                 "write the default after the type: 'name : <types> = <v>'" );
    expectError( "'& optional'",
                 "-- Matrices --\npsi : complex64 & state & optional\n" + kernel,
                 "removed: '& only_when <guard>' already makes a matrix optional" );
    expectError( "'& output <file>'",
                 "-- Matrices --\npsi : complex64 & state & output wf\n" + kernel,
                 "use '& output & file_name <file>'" );
    expectError( "'& output_name <f>'",
                 "-- Matrices --\npsi : complex64 & state & output_name wf\n" + kernel,
                 "renamed to '& file_name <f>'" );
    expectError( "matrix without a role",
                 mats + "aux : complex64 & output\n" + kernel,
                 "needs exactly one role: '& state', '& input' or '& auxiliary'" );
    expectError( "matrix with two roles",
                 mats + "aux : complex64 & input & auxiliary\n" + kernel,
                 "needs exactly one role: '& state', '& input' or '& auxiliary'" );
    expectError( "untyped FORMULA",
                 "-- Parameters --\nname : FORMULA(2.0 * dx)\n" + mats + kernel,
                 "give the derived parameter a type: 'name : float64 | float32 = FORMULA(...)'" );
    expectError( "parameter attributes without '&'",
                 "-- Parameters --\ng : float64 = 0.15 [0, inf) description \"x\" live\n" + mats + kernel,
                 "parameter attributes are '&'-separated, e.g. '= 0.15 & range [0, inf) & description \"...\"'" );
    expectError( "bare range",
                 "-- Parameters --\ng : float64 = 0.15 [0, inf)\n" + mats + kernel,
                 "parameter attributes are '&'-separated" );
    expectError( "bare set",
                 "-- Parameters --\ng : string = a {a, b}\n" + mats + kernel,
                 "parameter attributes are '&'-separated" );
    expectError( "FORMULA with a bare attribute tail",
                 "-- Parameters --\ng : float64 = FORMULA(2.0 * dx) unit ps\n" + mats + kernel,
                 "parameter attributes are '&'-separated" );
    expectError( "'desc'",
                 "-- Parameters --\ng : float64 = 1.0 & desc \"x\"\n" + mats + kernel,
                 "use 'description' / 'example'" );
    expectError( "'examples'",
                 "-- Parameters --\ng : float64 = 1.0 & examples \"x\"\n" + mats + kernel,
                 "use 'description' / 'example'" );
    expectError( "observable attributes without '&'",
                 mats + "-- Observables --\no : sum cabs2(in(psi)) unit 1 key analysis\n" + kernel,
                 "observable attributes are '&'-separated" );
    expectError( "'#' comment line",
                 "# old-style comment\n" + mats + kernel,
                 "'#' is reserved for the kernel preprocessor; use '//' for comments" );

    expectError( "continuation with no open declaration",
                 "-- Parameters --\ng : float64 = 1.0\n\n& live\n" + mats + kernel,
                 "continuation line with no declaration to continue" );
    expectError( "continuation after a guard",
                 mats + "-- Guards --\nG : psi not empty\n  & live\n" + kernel,
                 "continuation line with no declaration to continue" );
    expectError( "more than one lifecycle attribute",
                 "-- Parameters --\ng : float64 = 1.0 & live & restart\n" + mats + kernel,
                 "more than one of '& live', '& restart', '& structural'" );
    expectError( "empty '&' segment",
                 "-- Parameters --\ng : float64 = 1.0 & & live\n" + mats + kernel,
                 "empty '&' attribute" );
    expectError( "flag with arguments",
                 "-- Matrices --\npsi : complex64 & state & normalize yes\n" + kernel,
                 "'& normalize' takes no arguments" );
}

/**
 * @brief Runs every parser case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testMinimal();
    testFull();
    testBuiltins();
    testDerivedFormulas();
    testDerivedFormulaErrors();
    testInitRandomScale();
    testKindNamespaces();
    testFileNaming();
    testObservables();
    testStabilityOmega();
    testInvalid();
    testGrammarV2();
    testRemovedForms();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
