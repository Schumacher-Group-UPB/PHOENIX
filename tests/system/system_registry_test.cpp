// system_registry_test.cpp — host-only unit tests for the system-derived
// ParameterRegistry.
//
// Asserts that the descriptors synthesized from a parsed SystemDocument match
// the document's declarations (names, types, units, ranges, defaults) and that
// derived formulas evaluate correctly. No CUDA, no Vulkan, no device.

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/formula_eval.hpp"
#include "system/definition/system_catalog.hpp"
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

// Derived formulas evaluate against the resolver.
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

// The registry exposes the namespaced `--envelope` descriptor and none of the
// per-envelope flags.
static void testEnvelopeCliSurface() {
    std::printf( "-- unit: namespaced envelope CLI surface --\n" );
    selectActiveSystem( "gpscalar" );
    const std::vector<ParameterDescriptor>& all = ParameterRegistry::all();
    CHECK( find( all, "--envelope" ) != nullptr, "--envelope descriptor exists" );
    CHECK( find( all, "--system" ) != nullptr, "--system descriptor exists" );
    CHECK( find( all, "--fft" ) != nullptr, "--fft descriptor exists" );
    CHECK( find( all, "--output" ) != nullptr, "--output descriptor exists" );

    const char* legacy[] = { "--pump",      "--pulse",       "--potential",  "--fftMask",
                             "--initialState", "--initialReservoir", "--mask",
                             "--outEvery", "--fftEvery" };
    for ( const char* k : legacy )
        CHECK( find( all, k ) == nullptr, "legacy per-envelope / removed flag absent from the registry" );
}

// The system catalogue lists the embedded built-ins and every
// external `.system` file loaded, rejects malformed files with the parser's
// rendered diagnostics, and never lists an unusable system.
static void testCatalog() {
    std::printf( "-- unit: system catalogue --\n" );

    SystemCatalog cat;
    const auto&   entries = cat.entries();
    CHECK( entries.size() >= 2, "catalogue seeds the built-ins" );
    CHECK( cat.indexOf( "gpscalar" ) >= 0, "gpscalar is listed" );
    CHECK( cat.indexOf( "gptetm" ) >= 0, "gptetm is listed" );
    CHECK( cat.indexOf( "nlse2d" ) >= 0, "nlse2d is listed" );
    CHECK( entries[0].builtin && entries[0].valid, "built-ins are valid + marked builtin" );

    // A valid external file is added under its path, labelled by its declared name.
    const std::string dir  = std::filesystem::temp_directory_path().string();
    const std::string path = ( std::filesystem::path( dir ) / "phoenix_catalog_test.system" ).string();
    {
        std::ofstream f( path );
        f << "-- System --\nname : catalog_test\n"
             "-- Matrices --\npsi : complex64 | complex32 & matrix & state\n"
             "-- Kernel --\n    out(psi)[i] = in(psi)[i];\n";
    }
    std::string err;
    CHECK( cat.addFile( path, err ), "valid external file is added" );
    const int idx = cat.indexOf( path );
    CHECK( idx >= 0, "external entry is listed by its path" );
    CHECK( idx >= 0 && cat.entries()[(std::size_t)idx].label == "catalog_test",
           "label uses the file's declared system name" );
    CHECK( idx >= 0 && !cat.entries()[(std::size_t)idx].builtin, "external entry is not builtin" );

    // A malformed file is rejected with the parser's diagnostics and NOT listed.
    const std::string bad = ( std::filesystem::path( dir ) / "phoenix_catalog_bad.system" ).string();
    {
        std::ofstream f( bad );
        f << "-- Bogus --\n";
    }
    std::string bad_err;
    CHECK( !cat.addFile( bad, bad_err ), "malformed file is rejected" );
    CHECK( bad_err.find( "Invalid system definition" ) != std::string::npos,
           "rejection carries the rendered diagnostics" );
    CHECK( cat.indexOf( bad ) < 0, "malformed file is not listed" );

    // noteActive registers a selection that is not yet listed (a `.phoenix`
    // embedded definition or a CLI `--system <path>`).
    cat.noteActive( "embedded_sys",
                    std::string( "-- Matrices --\npsi : complex64 | complex32 & matrix & state\n"
                                 "-- Kernel --\n    out(psi)[i] = in(psi)[i];\n" ) );
    CHECK( cat.indexOf( "embedded_sys" ) >= 0, "noteActive adds an unlisted system" );
    CHECK( cat.entries().back().valid, "noteActive entry is parsed + valid" );

    std::error_code ec;
    std::filesystem::remove( path, ec );
    std::filesystem::remove( bad, ec );
}

// The unit-aware cadence grammar (--output every / --fft every) and its
// registry sub-descriptors.
static void testCadence() {
    std::printf( "-- unit: cadence grammar --\n" );

    CadenceUnit u = CadenceUnit::Iterations;
    CHECK( parseCadenceUnit( "it", u ) && u == CadenceUnit::Iterations, "it parses" );
    CHECK( parseCadenceUnit( "ps", u ) && u == CadenceUnit::Picoseconds, "ps parses" );
    CHECK( parseCadenceUnit( "s",  u ) && u == CadenceUnit::Seconds, "s parses" );
    CHECK( !parseCadenceUnit( "fortnight", u ), "unknown unit rejected" );
    CHECK( std::string( cadenceUnitName( CadenceUnit::Seconds ) ) == "s", "unit name" );
    CHECK( formatCadence( Cadence{ 0.5, CadenceUnit::Seconds, true } ) == "0.5 s", "formatCadence s" );
    CHECK( formatCadence( Cadence{ 10.0, CadenceUnit::Iterations, true } ) == "10 it", "formatCadence it" );

    selectActiveSystem( "gpscalar" );
    const std::vector<ParameterDescriptor>& all = ParameterRegistry::all();
    CHECK( find( all, "--fft" ) != nullptr, "--fft descriptor exists" );
    CHECK( find( all, "--output" ) != nullptr, "--output descriptor exists" );
    const auto* oc = find( all, "--outputCadence" );
    const auto* ou = find( all, "--outputCadenceUnit" );
    const auto* fc = find( all, "--fftCadence" );
    const auto* fu = find( all, "--fftCadenceUnit" );
    CHECK( oc && oc->get && oc->set, "--outputCadence editable" );
    CHECK( ou && ou->get && ou->set && ou->choices, "--outputCadenceUnit combo" );
    CHECK( fc && fc->get && fc->set, "--fftCadence editable" );
    CHECK( fu && fu->get && fu->set && fu->choices, "--fftCadenceUnit combo" );
}

int main() {
    testGpscalarDescriptors();
    testGptetmDescriptors();
    testKindMapping();
    testDerivedFormula();
    testEnvelopeCliSurface();
    testCadence();
    testCatalog();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL SYSTEM REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
