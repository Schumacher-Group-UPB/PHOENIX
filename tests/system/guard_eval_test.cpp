/**
 * @file guard_eval_test.cpp
 * @brief Pins the guard evaluator's leaf kinds, combinators, guard references, and built-in guards.
 */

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

/**
 * @brief Builds an evaluation context backed by the given parameter and envelope maps.
 * @param[in] params [const std::map<std::string, double>&] Parameter values by name.
 * @param[in] envelopes [const std::map<std::string, bool>&] Envelope presence by name.
  * @return [GuardEvalContext] The evaluation context.
 */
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

/**
 * @brief Reads a guard's tri-state result from the map, or -1 when the guard was not declared.
 * @param[in] m [const std::map<std::string, int>&] Guard results by name.
 * @param[in] name [const std::string&] Guard to look up.
  * @return [int] The guard's tri-state result, or -1 when @p name is not in @p m.
 */
int guard( const std::map<std::string, int>& m, const std::string& name ) {
    const auto it = m.find( name );
    return it == m.end() ? -1 : it->second;
}

/// System source using every guard form: comparison, emptiness, and and/or/not.
const char* kFixture =
    "-- Parameters --\n"
    "p : float64 = 0.0\n"
    "q : float64 = 2.0\n"
    "-- Matrices --\n"
    "a : complex64 & state\n"
    "b : complex64 & state & only_when G_B\n"
    "ea : complex64 & input & envelope\n"
    "-- Guards --\n"
    "G_B   : q > 1.0\n"
    "G_AND : ea not empty and G_B\n"
    "G_OR  : ea empty or G_B\n"
    "G_NOT : not G_B\n"
    "G_MAT : b not empty\n"
    "-- Kernel --\n"
    "    out(a)[i] = in(a)[i];\n";

/**
 * @brief Pins the three leaf kinds and their and/or/not combinations.
 */
void testLeafKinds() {
    std::printf( "-- unit: guard leaf kinds --\n" );
    const SystemParseResult r = parseSystemSource( kFixture, "fixture" );
    CHECK( r.ok(), "fixture parses" );

    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 2.0 } }, { { "ea", true } } ) );
        CHECK( guard( m, "G_B" ) == 1, "parameter comparison true" );
        CHECK( guard( m, "G_AND" ) == 1, "envelope-not-empty and guard" );
        CHECK( guard( m, "G_OR" ) == 1, "or true" );
        CHECK( guard( m, "G_NOT" ) == 0, "not of true" );
        CHECK( guard( m, "G_MAT" ) == 1, "gated matrix present when its guard is true" );
    }

    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 0.0 } }, { { "ea", true } } ) );
        CHECK( guard( m, "G_B" ) == 0, "parameter comparison false" );
        CHECK( guard( m, "G_AND" ) == 0, "and with false" );
        CHECK( guard( m, "G_OR" ) == 0, "ea empty false or G_B false" );
        CHECK( guard( m, "G_NOT" ) == 1, "not of false" );
        CHECK( guard( m, "G_MAT" ) == 0, "gated matrix absent when its guard is false" );
    }

    {
        const auto m = evaluateGuards( r.document,
                                       makeCtx( { { "q", 2.0 } }, { { "ea", false } } ) );
        CHECK( guard( m, "G_AND" ) == 0, "and with empty envelope" );
        CHECK( guard( m, "G_OR" ) == 1, "ea empty true or G_B" );
    }

}

/**
 * @brief Pins evaluation of a single guard expression against a bare context.
 */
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

/**
 * @brief Pins the guards gpscalar and gptetm declare for representative states.
 */
void testBuiltinGuards() {
    std::printf( "-- unit: built-in system guards --\n" );

    selectActiveSystem( "gpscalar" );
    {
        const auto m = evaluateGuards( activeDocument(),
                                       makeCtx( { { "stochastic_amplitude", 0.0 } },
                                                { { "pump", true }, { "pulse", false },
                                                  { "potential", false }, { "initial_reservoir", false } } ) );
        CHECK( guard( m, "PHOENIX_USE_RESERVOIR" ) == 1, "gpscalar reservoir on with pump" );
        CHECK( guard( m, "PHOENIX_USE_PUMP" ) == 1, "gpscalar pump on" );
        CHECK( guard( m, "PHOENIX_USE_PULSE" ) == 0, "gpscalar pulse off" );
        CHECK( guard( m, "PHOENIX_USE_STOCHASTIC" ) == 0, "gpscalar stochastic off at zero amplitude" );
        CHECK( guard( m, "PHOENIX_USE_TETM" ) == -1, "gpscalar declares no TETM guard" );
    }
    {
        const auto m = evaluateGuards( activeDocument(),
                                       makeCtx( { { "stochastic_amplitude", 0.5 } },
                                                { { "pump", false }, { "pulse", true },
                                                  { "potential", false }, { "initial_reservoir", true } } ) );
        CHECK( guard( m, "PHOENIX_USE_RESERVOIR" ) == 1, "gpscalar reservoir on via initial reservoir" );
        CHECK( guard( m, "PHOENIX_USE_PULSE" ) == 1, "gpscalar pulse on" );
        CHECK( guard( m, "PHOENIX_USE_STOCHASTIC" ) == 1, "gpscalar stochastic on" );
    }

    selectActiveSystem( "gptetm" );
    {
        const auto m = evaluateGuards( activeDocument(),
                                       makeCtx( { { "stochastic_amplitude", 0.0 } }, {} ) );
        CHECK( guard( m, "PHOENIX_USE_TETM" ) == -1, "gptetm declares no TETM guard (its bodies are twin-only)" );
        CHECK( guard( m, "PHOENIX_USE_RESERVOIR" ) == 0, "gptetm reservoir off without pump/initial" );
    }
}

}

/**
 * @brief Runs the guard cases and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testLeafKinds();
    testSingleExpr();
    testBuiltinGuards();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL GUARD EVAL CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
