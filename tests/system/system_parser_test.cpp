// system_parser_test.cpp — host-only unit tests for the system-file parser.
// Exercises the grammar end to end: valid minimal/full fixtures,
// accessor scanning, guard/formula ASTs, and a battery of malformed fixtures
// whose collected diagnostics are asserted.
//
// No CUDA, no Vulkan, no device: the parser is host-only by construction.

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

// Does any diagnostic message contain `needle`?
static bool hasMessage( const SystemParseResult& r, const std::string& needle ) {
    for ( const Diagnostic& d : r.diagnostics )
        if ( d.message.find( needle ) != std::string::npos ) return true;
    return false;
}

// Minimal valid file

static void testMinimal() {
    std::printf( "-- unit: minimal system file --\n" );
    const std::string src =
        "-- Parameters --\n"
        "gamma_c : float64 = 0.15\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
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

// Full fixture (covers every construct the parser supports)

static const char* kFullSrc = R"SRC(-- System --
name : gpscalar
version : 1

-- Parameters --
gamma_c : float64 = 0.15 [0, inf)
gamma_r : float64 = 1.0
g_c     : float64 = 0.01 unit ps^-1 description "Cavity interaction strength." example "--system gpscalar g_c 0.01" live
n_pulses : int32 = 1
use_fft : bool = false
mode : string = "default"
magic_timestep : FORMULA(2.0 * pi / N)

-- Matrices --
psi_plus  : complex64 | complex32 & matrix & state & output & default 0.0
psi_minus : complex64 | complex32 & matrix & state & only_when GUARD_TETM
n_plus    : complex64 | complex32 & matrix & state & only_when GUARD_RESERVOIR
filtermat_plus : float16 & matrix & input & default 1.0
pump_plus : complex64 | complex32 & matrix & input & envelope & default 0.0
dW        : float64 | float32 & matrix & regen & only_when GUARD_STOCHASTIC & init random gaussian
copy_src  : complex64 & matrix & input & init copy psi_plus
fft_plus  : complex64 | complex32 & matrix & auxiliary & fft mask filtermat_plus
out_only  : float32 & matrix & output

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

static void testFull() {
    std::printf( "-- unit: full system file --\n" );
    const SystemParseResult r = parseSystemSource( kFullSrc, "gpscalar.system" );
    if ( !r.ok() ) {
        std::printf( "%s\n", formatDiagnostics( r.diagnostics, "gpscalar.system" ).c_str() );
    }
    CHECK( r.ok(), "full file parses" );

    const SystemDocument& d = r.document;
    CHECK( d.name == "gpscalar" && d.version == "1", "system metadata" );

    // Parameters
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

    // Matrices (nine declared + two synthesized pump_plus amp buffers + the
    // synthesized fft_plus spectrum child).
    CHECK( d.matrices.size() == 12, "twelve matrices" );
    const MatrixDecl* ps = d.matrix( "psi_plus" );
    CHECK( ps && ps->role == MatrixRole::State && ps->output, "psi_plus state + output" );
    const MatrixDecl* pm = d.matrix( "psi_minus" );
    CHECK( pm && pm->role == MatrixRole::State && pm->only_when && *pm->only_when == "GUARD_TETM" && pm->optional,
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
    CHECK( oo && oo->role == MatrixRole::Output && oo->output, "& output only => output role + flag" );
    const std::vector<int> states = d.stateMatrices();
    CHECK( states.size() == 3 && states[0] == 0 && states[1] == 1 && states[2] == 2, "ordered state list" );

    // Envelopes (one slot per `& envelope` matrix).
    const std::vector<int> envs = d.envelopeMatrices();
    CHECK( envs.size() == 1 && d.matrices[(std::size_t)envs[0]].name == "pump_plus", "one envelope matrix" );

    // Guards
    CHECK( d.guards.size() == 3, "three guards" );
    const GuardDecl* gt = d.guard( "GUARD_TETM" );
    CHECK( gt && gt->expr.kind == ExprAst::Kind::NotEmpty && gt->expr.text == "psi_minus", "not-empty guard" );
    const GuardDecl* gr = d.guard( "GUARD_RESERVOIR" );
    CHECK( gr && gr->expr.kind == ExprAst::Kind::Binary && gr->expr.op == "or" && gr->expr.children.size() == 2,
           "or guard" );
    const GuardDecl* gs = d.guard( "GUARD_STOCHASTIC" );
    CHECK( gs && gs->expr.kind == ExprAst::Kind::Binary && gs->expr.op == "and", "and guard" );

    // Kernels
    CHECK( d.kernels.size() == 4, "compute + three SSFM kernels" );
    CHECK( d.hasSsfm(), "SSFM available when all three blocks exist" );
    const KernelBlock* kc = d.kernel( KernelKind::Compute );
    CHECK( kc && kc->body.find( "out(psi_plus)[i] = wf * gc;" ) != std::string::npos, "compute body verbatim" );
    bool scalar_gc = false;
    for ( const std::string& s : kc->scalars )
        if ( s == "gamma_c" ) scalar_gc = true;
    CHECK( scalar_gc, "compute body references gamma_c" );

    // Summation hook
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

// Embedded built-in systems

static void testBuiltins() {
    std::printf( "-- unit: embedded built-in systems --\n" );

    // Registry
    CHECK( Builtin::names().size() == 3, "three built-in systems" );
    CHECK( Builtin::names()[0] == "gpscalar" && Builtin::names()[1] == "gptetm"
               && Builtin::names()[2] == "nlse2d", "built-in order" );
    CHECK( Builtin::contains( "gpscalar" ) && Builtin::contains( "gptetm" )
               && Builtin::contains( "nlse2d" ), "contains()" );
    CHECK( !Builtin::contains( "nope" ), "contains() rejects unknown" );
    CHECK( Builtin::text( "gpscalar" ) != nullptr && Builtin::text( "gptetm" ) != nullptr
               && Builtin::text( "nlse2d" ) != nullptr, "text() returns sources" );
    CHECK( Builtin::text( "nope" ) == nullptr, "text() nullptr for unknown" );

    // gpscalar parses with the same parser as external files.
    const SystemParseResult gs = parseSystemSource( Builtin::text( "gpscalar" ), "gpscalar" );
    if ( !gs.ok() ) {
        std::printf( "%s\n", formatDiagnostics( gs.diagnostics, "gpscalar" ).c_str() );
    }
    CHECK( gs.ok(), "gpscalar parses" );

    const SystemDocument& d = gs.document;
    CHECK( d.name == "gpscalar" && d.version == "1", "gpscalar metadata" );

    // Parameters: the GP physics set, with faithful defaults.
    CHECK( d.params.size() == 10, "gpscalar has ten parameters" );
    const ParameterDecl* gc = d.parameter( "gamma_c" );
    CHECK( gc && gc->type.primary() == PHOENIX::DSL::VectorType::Float64 && gc->default_text == "0.15",
           "gamma_c default/type" );
    CHECK( gc && gc->range.has_value() && gc->range->min == 0.0 && gc->range->min_inclusive
               && std::isinf( gc->range->max ) && !gc->range->max_inclusive,
           "gamma_c range [0, inf)" );
    CHECK( gc && gc->unit == "ps^-1" && gc->live, "gamma_c unit + live" );
    const ParameterDecl* gpm = d.parameter( "g_pm" );
    CHECK( gpm && gpm->default_text == "-6.0e-7", "negative default preserved" );
    const ParameterDecl* dw = d.parameter( "stochastic_amplitude" );
    CHECK( dw && dw->default_text == "0.0", "stochastic_amplitude default" );

    // Matrices: scalar-only — no `_minus`, no `_plus` suffix.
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
    CHECK( ps && ps->fft && ps->fft_mask && *ps->fft_mask == "fft_mask", "psi fft + mask" );
    CHECK( d.matrix( "psi_fft" ) != nullptr, "psi_fft spectrum child synthesized" );
    const std::vector<int> states = d.stateMatrices();
    CHECK( states.size() == 2, "two state components (psi, n)" );

    // Envelopes are `& envelope` matrices.
    const MatrixDecl* pulse = d.matrix( "pulse" );
    CHECK( pulse && pulse->envelope && pulse->role == MatrixRole::Input, "pulse is an input envelope matrix" );
    const MatrixDecl* init = d.matrix( "initial_state" );
    CHECK( init && init->envelope, "initial_state is an envelope matrix" );
    CHECK( d.matrix( "pulse_amp" ) && d.matrix( "pulse_amp_next" ), "pulse amp pair synthesized" );
    CHECK( d.matrix( "initial_state_amp" ), "initial_state amp pair synthesized" );

    // Guards: five, no TETM (the scalar system has no twin branch).
    CHECK( d.guards.size() == 5, "five guards" );
    CHECK( d.guard( "PHOENIX_USE_TETM" ) == nullptr, "no TETM guard in the scalar system" );
    const GuardDecl* sto = d.guard( "PHOENIX_USE_STOCHASTIC" );
    CHECK( sto && sto->expr.kind == ExprAst::Kind::Binary && sto->expr.op == ">", "stochastic guard comparison" );

    // Kernels: compute + the SSFM trio (SSFM available), scalar bodies only.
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

    // Summation hook carries the Langevin term.
    CHECK( d.summation.has_value(), "summation hook present" );
    bool hook_dw = false;
    if ( d.summation )
        for ( const BindingDecl& b : d.summation->bindings )
            if ( b.name == "dW" ) hook_dw = true;
    CHECK( hook_dw, "summation hook references dW" );

    // gptetm: the TE/TM twin system — plus/minus state, TETM body, no scalar suffix.
    const SystemParseResult gt = parseSystemSource( Builtin::text( "gptetm" ), "gptetm" );
    if ( !gt.ok() ) {
        std::printf( "%s\n", formatDiagnostics( gt.diagnostics, "gptetm" ).c_str() );
    }
    CHECK( gt.ok(), "gptetm parses" );
    CHECK( gt.document.name == "gptetm", "gptetm metadata" );
    CHECK( gt.document.params.size() == 10, "gptetm has ten parameters" );
    CHECK( gt.document.matrices.size() == 38, "gptetm has the plus/minus matrix set + synthesized amps" );
    const MatrixDecl* gtm = gt.document.matrix( "psi_minus" );
    CHECK( gtm && gtm->role == MatrixRole::State && !gtm->only_when, "gptetm psi_minus unconditional" );
    CHECK( gt.document.stateMatrices().size() == 4, "gptetm four state components" );
    CHECK( gt.document.guard( "PHOENIX_USE_TETM" ) != nullptr, "gptetm declares TETM guard" );
    const KernelBlock* gtk = gt.document.kernel( KernelKind::Compute );
    CHECK( gtk && gtk->body.find( "out(psi_plus)[i] = result;" ) != std::string::npos
               && gtk->body.find( "out(psi_minus)[i] = result;" ) != std::string::npos,
           "gptetm compute body has both twin branches" );
    CHECK( gtk && gtk->body.find( "in_wf_plus" ) == std::string::npos, "gptetm accessor rewrite applied" );
}

// Per-kind symbol namespaces

static void testKindNamespaces() {
    std::printf( "-- unit: envelope declaration rules --\n" );
    // `& envelope` is legal on an input matrix (the slot name is the matrix
    // name); a duplicate matrix is still rejected, and `& state & envelope` is
    // a hard error.
    const std::string ok_src =
        "-- Matrices --\n"
        "psi : complex64 & matrix & state\n"
        "pulse : complex64 & matrix & input & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = 0;\n";
    const SystemParseResult r = parseSystemSource( ok_src, "names.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "names.system" ).c_str() );
    CHECK( r.ok(), "input envelope matrix accepted" );
    CHECK( r.document.matrix( "pulse" )->envelope && r.document.matrix( "pulse_amp" ), "amp synthesized" );

    const std::string bad_src =
        "-- Matrices --\n"
        "psi : complex64 & matrix & state & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = 0;\n";
    const SystemParseResult rb = parseSystemSource( bad_src, "bad.system" );
    CHECK( !rb.ok() && hasMessage( rb, "state" ) && hasMessage( rb, "envelope" ),
           "state + envelope rejected" );

    const std::string dup_amp =
        "-- Matrices --\n"
        "psi : complex64 & matrix & state\n"
        "pulse : complex64 & matrix & input & envelope\n"
        "pulse_amp : complex64 & matrix & auxiliary\n"
        "-- Kernel --\n"
        "    out(psi)[i] = 0;\n";
    const SystemParseResult rd = parseSystemSource( dup_amp, "dup.system" );
    CHECK( !rd.ok() && hasMessage( rd, "must not be declared by hand" ),
           "hand-declared synthesized amp rejected" );
}

// Declarative output naming

static void testOutputNaming() {
    std::printf( "-- unit: output naming --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 & matrix & state & output wavefunction_plus\n"
        "n   : complex64 & matrix & state & output_name reservoir_plus\n"
        "pump : complex64 & matrix & input & output_name pump_plus\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "out.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "out.system" ).c_str() );
    CHECK( r.ok(), "output naming parses" );

    const MatrixDecl* psi = r.document.matrix( "psi" );
    CHECK( psi && psi->output && psi->output_name == "wavefunction_plus", "& output <name> sets flag + name" );
    const MatrixDecl* n = r.document.matrix( "n" );
    CHECK( n && !n->output && n->output_name == "reservoir_plus", "& output_name is name-only" );
    const MatrixDecl* pump = r.document.matrix( "pump" );
    CHECK( pump && !pump->output && pump->output_name == "pump_plus", "input output_name" );

    // Duplicate on-disk names are rejected.
    const std::string dup =
        "-- Matrices --\n"
        "a : complex64 & matrix & state & output same\n"
        "b : complex64 & matrix & state & output same\n"
        "-- Kernel --\n"
        "    out(a)[i] = in(a)[i];\n";
    const SystemParseResult rd = parseSystemSource( dup, "dup.system" );
    CHECK( !rd.ok() && hasMessage( rd, "more than one matrix" ), "duplicate output name rejected" );

    // `& output` takes at most one name.
    const std::string too_many =
        "-- Matrices --\n"
        "a : complex64 & matrix & state & output one two\n"
        "-- Kernel --\n"
        "    out(a)[i] = in(a)[i];\n";
    const SystemParseResult rt = parseSystemSource( too_many, "many.system" );
    CHECK( !rt.ok() && hasMessage( rt, "at most one file name" ), "& output rejects extra tokens" );
}

// Malformed fixtures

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
                 "-- Matrices --\nm : complex64 & matrix & state & only_when NOPE\n-- Kernel --\nout(m)[i] = 0;\n",
                 "unknown guard 'NOPE'" );

    expectError( "in()/out() on a non-state matrix",
                 "-- Matrices --\nm : complex64 & matrix & input\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "only valid for a state matrix" );

    expectError( "retired Envelopes section",
                 "-- Envelopes --\np : target nope, complex\n-- Kernel --\nx\n",
                 "retired" );

    expectError( "unknown matrix attribute",
                 "-- Matrices --\nm : complex64 & matrix & bogus\n-- Kernel --\nx\n",
                 "unknown matrix attribute 'bogus'" );

    expectError( "unknown parameter attribute",
                 "-- Parameters --\np : float64 = 1.0 bogus\n-- Kernel --\nx\n",
                 "unknown parameter attribute 'bogus'" );

    expectError( "description needs a value",
                 "-- Parameters --\np : float64 = 1.0 description\n-- Kernel --\nx\n",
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

    expectError( "missing & matrix",
                 "-- Matrices --\nm : complex64 & state\n-- Kernel --\nx\n",
                 "must be declared with '& matrix'" );

    expectError( "unterminated range",
                 "-- Parameters --\np : float64 = 1.0 [0\n-- Kernel --\nx\n",
                 "unterminated range" );

    expectError( "precision not highest-first",
                 "-- Parameters --\np : float32 | float64 = 1.0\n-- Kernel --\nx\n",
                 "highest first" );

    expectError( "reserved name",
                 "-- Parameters --\nmatrix : float64 = 1.0\n-- Kernel --\nx\n",
                 "reserved name" );

    // Multiple independent errors must all be collected in one pass.
    const std::string multi =
        "-- Parameters --\n"
        "a : quantum = 1.0\n"
        "-- Matrices --\n"
        "m : complex64 & matrix & state & only_when NOPE\n"
        "-- Kernel --\n"
        "out(m)[i] = 0;\n";
    const SystemParseResult r = parseSystemSource( multi, "multi.system" );
    CHECK( !r.ok(), "multi-error file rejected" );
    CHECK( r.diagnostics.size() >= 2, "multiple diagnostics collected in one pass" );

    // Diagnostics carry the offending line number and source text.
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

static void testObservables() {
    std::printf( "-- unit: -- Observables -- section --\n" );
    const std::string src =
        "-- Parameters --\n"
        "g_c : float64 = 0.1\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
        "n   : complex64 | complex32 & matrix & state\n"
        "-- Observables --\n"
        "norm     : sum cabs2(in(psi))\n"
        "max_dens : absmax cabs2(in(psi)) unit 1/mum^2\n"
        "left     : sum cabs2(in(psi)) * step(0.0 - coord_x) key analysis every 3\n"
        "-- Kernel --\n"
        "out(psi)[i] = in(psi)[i];\n";

    const SystemParseResult r = parseSystemSource( src, "obs.system" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "obs.system" ).c_str() );
    CHECK( r.ok(), "observables file parses" );
    CHECK( r.document.observables.size() == 3, "three observables" );

    const SystemDocument& d = r.document;
    CHECK( d.findObservable( "norm" ) == 0, "observable index lookup" );
    const ObservableDecl* norm = d.findObservable( "norm" ) >= 0 ? &d.observables[0] : nullptr;
    CHECK( norm && norm->reducer == "sum" && norm->key == "scalar", "norm: sum / scalar" );
    CHECK( norm && norm->expression == "cabs2(in(psi))", "norm expression captured" );

    const ObservableDecl* mx = d.findObservable( "max_dens" ) >= 0 ? &d.observables[1] : nullptr;
    CHECK( mx && mx->reducer == "absmax" && mx->unit == "1/mum^2", "absmax + unit" );

    const ObservableDecl* lf = d.findObservable( "left" ) >= 0 ? &d.observables[2] : nullptr;
    CHECK( lf && lf->key == "analysis" && lf->every == 3, "analysis key + every" );

    // Errors.
    expectError( "unknown reducer",
                 "-- Matrices --\nm : complex64 & matrix & state\n-- Observables --\no : median cabs2(in(m))\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "unknown reducer" );
    expectError( "unbalanced parentheses",
                 "-- Matrices --\nm : complex64 & matrix & state\n-- Observables --\no : sum cabs2(in(m)\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "unbalanced parentheses" );
    expectError( "bad observable key",
                 "-- Matrices --\nm : complex64 & matrix & state\n-- Observables --\no : sum cabs2(in(m)) key bogus\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "key must be" );
    expectError( "duplicate observable",
                 "-- Matrices --\nm : complex64 & matrix & state\n-- Observables --\no : sum cabs2(in(m))\no : mean cabs2(in(m))\n-- Kernel --\nout(m)[i] = in(m)[i];\n",
                 "already declared as a observable" );
}

int main() {
    testMinimal();
    testFull();
    testBuiltins();
    testKindNamespaces();
    testOutputNaming();
    testObservables();
    testInvalid();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
