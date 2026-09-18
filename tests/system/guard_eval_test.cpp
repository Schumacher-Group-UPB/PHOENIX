// guard_eval_test.cpp — host-only unit tests for the C1 subplan-05 guard
// evaluator (include/system/definition/guard_eval.hpp +
// source/system/definition/guard_eval.cpp).
//
// Covers the three leaf kinds (parameter comparison, envelope emptiness,
// matrix presence), the and/or/not combinators, guard-to-guard references,
// the `-dense` matrix-presence override, and the two built-in systems' guards.
//
// No CUDA, no Vulkan, no device.

#include <cstdio>
#include <map>
#include <string>

#include "system/definition/active_system.hpp"
#include "system/definition/guard_eval.hpp"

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

namespace {

GuardEvalContext makeCtx( const std::map<std::string, double>& params,
                          const std::map<std::string, bool>& envelopes ) {
    GuardEvalContext ctx;
    ctx.parameter = [params]( const std::string& name, double& out ) -> bool {
        const auto it = params.find( name );
        if ( it == params.end() ) return false;
        out = it->second;
        return true;
    };
    ctx.envelope_nonempty = [envelopes]( const std::string& name ) -> bool {
        const auto it = envelopes.find( name );
        return it != envelopes.end() && it->second;
    };
    return ctx;
}

int guard( const std::map<std::string, int>& m, const std::string& name ) {
    const auto it = m.find( name );
    return it == m.end() ? -1 : it->second;
}

const char* kFixture =
    "-- Parameters --\n"
    "p : float64 = 0.0\n"
    "q : float64 = 2.0\n"
    "-- Matrices --\n"
    "a : complex64 & matrix & state\n"
    "b : complex64 & matrix & state & only_when G_B\n"
    "-- Envelopes --\n"
    "envA : target a, complex, spatial\n"
    "-- Guards --\n"
    "G_B   : q > 1.0\n"
    "G_AND : envA not empty and G_B\n"
    "G_OR  : envA empty or G_B\n"
    "G_NOT : not G_B\n"
    "G_MAT : b not empty\n"
    "-- Kernel --\n"
    "    out(a)[i] = in(a)[i];\n";

void testLeafKinds() {
    std::printf( "-- unit: guard leaf kinds --\n" );
    const SystemParseResult r = parseSystemSource( kFixture, "fixture" );
    CHECK( r.ok(), "fixture parses" );

    // q = 2 (G_B true), envA non-empty.
    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 2.0 } }, { { "envA", true } } ) );
        CHECK( guard( m, "G_B" ) == 1, "parameter comparison true" );
        CHECK( guard( m, "G_AND" ) == 1, "envelope-not-empty and guard" );
        CHECK( guard( m, "G_OR" ) == 1, "or true" );
        CHECK( guard( m, "G_NOT" ) == 0, "not of true" );
        CHECK( guard( m, "G_MAT" ) == 1, "gated matrix present when its guard is true" );
    }

    // q = 0 (G_B false), envA non-empty.
    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 0.0 } }, { { "envA", true } } ) );
        CHECK( guard( m, "G_B" ) == 0, "parameter comparison false" );
        CHECK( guard( m, "G_AND" ) == 0, "and with false" );
        CHECK( guard( m, "G_OR" ) == 0, "envA empty false or G_B false" );
        CHECK( guard( m, "G_NOT" ) == 1, "not of false" );
        CHECK( guard( m, "G_MAT" ) == 0, "gated matrix absent when its guard is false" );
    }

    // q = 2 (G_B true), envA empty.
    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 2.0 } }, { { "envA", false } } ) );
        CHECK( guard( m, "G_AND" ) == 0, "and with empty envelope" );
        CHECK( guard( m, "G_OR" ) == 1, "envA empty true or G_B" );
    }

    // -dense forces a gated matrix present even when its guard is false.
    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 0.0 } }, { { "envA", false } } ),
                                       /*dense=*/true );
        CHECK( guard( m, "G_MAT" ) == 1, "-dense forces gated matrix present" );
    }
}

void testSingleExpr() {
    std::printf( "-- unit: single-expression evaluation --\n" );
    const SystemParseResult r = parseSystemSource( kFixture, "fixture" );
    CHECK( r.ok(), "fixture parses" );

    const GuardDecl* gb = r.document.guard( "G_B" );
    CHECK( gb != nullptr, "G_B exists" );
    const GuardEvalContext ctx = makeCtx( { { "q", 5.0 } }, {} );
    const bool value = evaluateGuardExpr( r.document, gb->expr, ctx, {} );
    CHECK( value, "5.0 > 1.0" );
}

void testBuiltinGuards() {
    std::printf( "-- unit: built-in system guards --\n" );

    selectActiveSystem( "gpscalar" );
    {
        // Reservoir on (a pump envelope is present), stochastic off.
        const auto m = evaluateGuards( activeDocument(),
                                       makeCtx( { { "stochastic_amplitude", 0.0 } },
                                                { { "pump", true }, { "pulse", false },
                                                  { "potential", false }, { "initialReservoir", false } } ) );
        CHECK( guard( m, "PHOENIX_USE_RESERVOIR" ) == 1, "gpscalar reservoir on with pump" );
        CHECK( guard( m, "PHOENIX_USE_PUMP" ) == 1, "gpscalar pump on" );
        CHECK( guard( m, "PHOENIX_USE_PULSE" ) == 0, "gpscalar pulse off" );
        CHECK( guard( m, "PHOENIX_USE_STOCHASTIC" ) == 0, "gpscalar stochastic off at zero amplitude" );
        CHECK( guard( m, "PHOENIX_USE_TETM" ) == -1, "gpscalar declares no TETM guard" );
    }
    {
        // Reservoir on via the initial reservoir only; stochastic on.
        const auto m = evaluateGuards( activeDocument(),
                                       makeCtx( { { "stochastic_amplitude", 0.5 } },
                                                { { "pump", false }, { "pulse", true },
                                                  { "potential", false }, { "initialReservoir", true } } ) );
        CHECK( guard( m, "PHOENIX_USE_RESERVOIR" ) == 1, "gpscalar reservoir on via initial reservoir" );
        CHECK( guard( m, "PHOENIX_USE_PULSE" ) == 1, "gpscalar pulse on" );
        CHECK( guard( m, "PHOENIX_USE_STOCHASTIC" ) == 1, "gpscalar stochastic on" );
    }

    selectActiveSystem( "gptetm" );
    {
        const auto m = evaluateGuards( activeDocument(),
                                       makeCtx( { { "stochastic_amplitude", 0.0 } }, {} ) );
        CHECK( guard( m, "PHOENIX_USE_TETM" ) == 1, "gptetm TETM on (psi_minus is unconditional)" );
        CHECK( guard( m, "PHOENIX_USE_RESERVOIR" ) == 0, "gptetm reservoir off without pump/initial" );
    }
}

} // namespace

int main() {
    testLeafKinds();
    testSingleExpr();
    testBuiltinGuards();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL GUARD EVAL CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
