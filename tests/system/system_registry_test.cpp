// system_registry_test.cpp — host-only unit tests for the system-derived
// ParameterRegistry (C1 subplan 03).
//
// Asserts that the descriptors synthesized from a parsed SystemDocument match
// the document's declarations (names, types, units, ranges, defaults) and that
// derived formulas evaluate correctly. No CUDA, no Vulkan, no device.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/formula_eval.hpp"
#include "system/parameter_registry.hpp"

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

static const ParameterDescriptor* find( const std::vector<ParameterDescriptor>& ds, const std::string& key ) {
    for ( const auto& d : ds )
        if ( d.cli_key && key == d.cli_key ) return &d;
    return nullptr;
}

// The ten GP physics scalars, in declaration order, with their defaults/units.
static void testGpscalarDescriptors() {
    std::printf( "-- unit: system descriptors for gpscalar --\n" );

    selectActiveSystem( "gpscalar" );
    const SystemDocument& doc = activeDocument();
    CHECK( doc.name == "gpscalar", "active document is gpscalar" );
    CHECK( doc.params.size() == 10, "gpscalar declares 10 parameters" );

    const std::vector<ParameterDescriptor> ds = ParameterRegistry::systemParameters( doc );
    CHECK( ds.size() == 10, "one descriptor per declared parameter" );

    const char* expected_names[] = { "gamma_c", "gamma_r", "g_c", "g_r", "R", "g_pm", "delta_LT", "m_eff",
                                     "h_bar_s", "stochastic_amplitude" };
    for ( std::size_t i = 0; i < ds.size(); ++i ) {
        CHECK( ds[i].cli_key && std::string( ds[i].cli_key ) == expected_names[i], "descriptor name/order" );
        CHECK( ds[i].system_scoped, "descriptor is system-scoped" );
        CHECK( ds[i].type == ParamType::Real, "GP scalar is a real" );
        CHECK( ds[i].category == ParamCategory::System, "GP scalar is in the System category" );
        CHECK( ds[i].get && ds[i].set, "descriptor has get/set" );
        CHECK( ds[i].kernel_member != nullptr, "GP scalar is kernel-visible" );
    }

    const ParameterDescriptor* gamma_c = find( ds, "gamma_c" );
    CHECK( gamma_c && gamma_c->unit && std::string( gamma_c->unit ) == "ps^-1", "gamma_c unit" );
    CHECK( gamma_c && gamma_c->min.has_value() && *gamma_c->min == 0.0, "gamma_c lower bound" );
    CHECK( gamma_c && gamma_c->runtime_updatable, "gamma_c is live/runtime-updatable" );
    CHECK( gamma_c && gamma_c->default_text && std::string( gamma_c->default_text ) == "0.15", "gamma_c default text" );

    const ParameterDescriptor* g_pm = find( ds, "g_pm" );
    CHECK( g_pm && g_pm->default_text && std::string( g_pm->default_text ) == "-6.0e-7", "g_pm default text" );
    CHECK( g_pm && !g_pm->min.has_value() && !g_pm->max.has_value(), "g_pm has no range" );

    const ParameterDescriptor* m_eff = find( ds, "m_eff" );
    CHECK( m_eff && m_eff->default_text && std::string( m_eff->default_text ) == "5.6856e-4", "m_eff default text" );
}

// gptetm is a genuinely different system (twin state) but declares the same
// ten parameters.
static void testGptetmDescriptors() {
    std::printf( "-- unit: system descriptors for gptetm --\n" );
    selectActiveSystem( "gptetm" );
    const SystemDocument& doc = activeDocument();
    CHECK( doc.name == "gptetm", "active document is gptetm" );
    CHECK( doc.findMatrix( "psi_minus" ) >= 0, "gptetm declares the twin state" );
    CHECK( ParameterRegistry::systemParameters( doc ).size() == 10, "gptetm has 10 descriptors" );
}

// bool/string declarations map onto the registry's editor types.
static void testKindMapping() {
    std::printf( "-- unit: declaration-kind mapping --\n" );
    const std::string src =
        "-- Parameters --\n"
        "flag_on : bool = true live\n"
        "label : string = hello\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "kinds" );
    CHECK( r.ok(), "synthetic doc parses" );
    const std::vector<ParameterDescriptor> ds = ParameterRegistry::systemParameters( r.document );
    CHECK( ds.size() == 2, "two descriptors" );
    const ParameterDescriptor* b = find( ds, "flag_on" );
    const ParameterDescriptor* s = find( ds, "label" );
    CHECK( b && b->type == ParamType::Bool, "bool maps to ParamType::Bool" );
    CHECK( s && s->type == ParamType::String, "string maps to ParamType::String" );
}

// Derived formulas evaluate against the resolver (D-C1-32).
static void testDerivedFormula() {
    std::printf( "-- unit: derived formula evaluation --\n" );
    const std::string src =
        "-- Parameters --\n"
        "r : float64 = 3.0\n"
        "area : FORMULA(pi * r ^ 2)\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "formula" );
    CHECK( r.ok(), "formula doc parses" );
    const ParameterDecl* area = r.document.parameter( "area" );
    CHECK( area && area->derived_formula.has_value(), "area is derived" );

    double r_value = 2.0;
    const double pi = 3.14159265358979323846;
    const double value = evaluateFormula( *area->derived_formula, [&]( const std::string& name ) {
        if ( name == "r" ) return r_value;
        if ( name == "pi" ) return pi;
        return 0.0;
    } );
    CHECK( std::fabs( value - pi * 4.0 ) < 1e-12, "pi * r^2 evaluated" );

    r_value = 3.0;
    const double value2 = evaluateFormula( *area->derived_formula, [&]( const std::string& name ) {
        if ( name == "r" ) return r_value;
        if ( name == "pi" ) return pi;
        return 0.0;
    } );
    CHECK( std::fabs( value2 - pi * 9.0 ) < 1e-12, "re-evaluates with a new identifier value" );

    // Derived parameters are not user-set descriptors.
    CHECK( ParameterRegistry::systemParameters( r.document ).size() == 1,
           "derived parameters are excluded from the registry" );
}

// C1 subplan 13: the registry exposes the namespaced `--envelope` descriptor and
// none of the legacy per-envelope flags (D-C1-4 / D-C1-11 clean break).
static void testEnvelopeCliSurface() {
    std::printf( "-- unit: namespaced envelope CLI surface --\n" );
    selectActiveSystem( "gpscalar" );
    const std::vector<ParameterDescriptor>& all = ParameterRegistry::all();
    CHECK( find( all, "--envelope" ) != nullptr, "--envelope descriptor exists" );
    CHECK( find( all, "--system" ) != nullptr, "--system descriptor exists" );

    const char* legacy[] = { "--pump",      "--pulse",       "--potential",  "--fftMask",
                             "--initialState", "--initialReservoir", "--mask" };
    for ( const char* k : legacy )
        CHECK( find( all, k ) == nullptr, "legacy per-envelope flag removed from the registry" );
}

int main() {
    testGpscalarDescriptors();
    testGptetmDescriptors();
    testKindMapping();
    testDerivedFormula();
    testEnvelopeCliSurface();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL SYSTEM REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
