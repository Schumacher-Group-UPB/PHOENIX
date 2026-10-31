// system_registry_test.cpp — host-only unit tests for the system-derived
// ParameterRegistry.
//
// Asserts that the descriptors synthesized from a parsed SystemDocument match
// the document's declarations (names, types, units, ranges, defaults) and that
// derived formulas evaluate correctly. No CUDA, no Vulkan, no device.

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/builtin_scalars.hpp"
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

// The eight scalar-GP physics scalars, in declaration order, with their
// defaults/units. The three derived parameters get no descriptor.
static void testGpscalarDescriptors() {
    std::printf( "-- unit: system descriptors for gpscalar --\n" );

    selectActiveSystem( "gpscalar" );
    const SystemDocument& doc = activeDocument();
    CHECK( doc.name == "gpscalar", "active document is gpscalar" );
    CHECK( doc.params.size() == 11, "gpscalar declares 8 base + 3 derived parameters" );

    const std::vector<ParameterDescriptor> ds = ParameterRegistry::systemParameters( doc );
    CHECK( ds.size() == 8, "one descriptor per declared base parameter" );

    const char* expected_names[] = { "gamma_c", "gamma_r", "g_c", "g_r", "R", "m_eff", "h_bar_s",
                                     "stochastic_amplitude" };
    for ( std::size_t i = 0; i < ds.size(); ++i ) {
        CHECK( ds[i].cli_key && std::string( ds[i].cli_key ) == expected_names[i], "descriptor name/order" );
        CHECK( ds[i].system_scoped, "descriptor is system-scoped" );
        CHECK( ds[i].type == ParamType::Real, "GP scalar is a real" );
        CHECK( ds[i].category == ParamCategory::System, "GP scalar is in the System category" );
        CHECK( ds[i].get && ds[i].set, "descriptor has get/set" );
        CHECK( ds[i].kernel_member == nullptr, "system parameters live in system_values, not a kernel field" );
    }

    const ParameterDescriptor* gamma_c = find( ds, "gamma_c" );
    CHECK( gamma_c && gamma_c->unit && std::string( gamma_c->unit ) == "ps^-1", "gamma_c unit" );
    CHECK( gamma_c && gamma_c->min.has_value() && *gamma_c->min == 0.0, "gamma_c lower bound" );
    CHECK( gamma_c && gamma_c->runtime_updatable, "gamma_c is live/runtime-updatable" );
    CHECK( gamma_c && gamma_c->default_text && std::string( gamma_c->default_text ) == "0.15", "gamma_c default text" );

    const ParameterDescriptor* g_c = find( ds, "g_c" );
    CHECK( g_c && g_c->default_text && std::string( g_c->default_text ) == "3.0e-6", "g_c default text" );
    CHECK( g_c && !g_c->min.has_value() && !g_c->max.has_value(), "g_c has no range" );
    CHECK( find( ds, "g_pm" ) == nullptr && find( ds, "delta_LT" ) == nullptr,
           "the TE/TM-only parameters are gptetm's alone" );

    const ParameterDescriptor* m_eff = find( ds, "m_eff" );
    CHECK( m_eff && m_eff->default_text && std::string( m_eff->default_text ) == "5.6856e-4", "m_eff default text" );
}

// gptetm is a genuinely different system (twin state) and adds the TE/TM
// coupling parameters g_pm / delta_LT to the scalar set.
static void testGptetmDescriptors() {
    std::printf( "-- unit: system descriptors for gptetm --\n" );
    selectActiveSystem( "gptetm" );
    const SystemDocument& doc = activeDocument();
    CHECK( doc.name == "gptetm", "active document is gptetm" );
    CHECK( doc.findMatrix( "psi_minus" ) >= 0, "gptetm declares the twin state" );
    const std::vector<ParameterDescriptor> ds = ParameterRegistry::systemParameters( doc );
    CHECK( ds.size() == 10, "gptetm has 10 descriptors" );
    CHECK( doc.params.size() == 14, "gptetm declares 10 base + 4 derived parameters" );
    const ParameterDescriptor* g_pm = find( ds, "g_pm" );
    CHECK( g_pm && g_pm->default_text && std::string( g_pm->default_text ) == "-6.0e-7", "g_pm default text" );
    CHECK( g_pm && !g_pm->min.has_value() && !g_pm->max.has_value(), "g_pm has no range" );
}

// bool/string declarations map onto the registry's editor types.
static void testKindMapping() {
    std::printf( "-- unit: declaration-kind mapping --\n" );
    const std::string src =
        "-- Parameters --\n"
        "flag_on : bool = true & live\n"
        "label : string = hello\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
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
        "area : float64 | float32 = FORMULA(pi * r ^ 2)\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "formula" );
    CHECK( r.ok(), "formula doc parses" );
    const ParameterDecl* area = r.document.parameter( "area" );
    CHECK( area && area->derived_formula.has_value(), "area is derived" );

    double r_value = 2.0;
    const double pi = 3.14159265358979323846;
    const auto resolve = [&]( const std::string& name ) -> FormulaValue {
        if ( name == "r" ) return r_value;
        if ( name == "pi" ) return pi;
        return 0.0;
    };
    const FormulaValue value = evaluateFormula( *area->derived_formula, resolve );
    CHECK( !isComplex( value ) && std::fabs( std::get<double>( value ) - pi * 4.0 ) < 1e-12, "pi * r^2 evaluated" );

    r_value = 3.0;
    const FormulaValue value2 = evaluateFormula( *area->derived_formula, resolve );
    CHECK( !isComplex( value2 ) && std::fabs( std::get<double>( value2 ) - pi * 9.0 ) < 1e-12,
           "re-evaluates with a new identifier value" );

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

    // The off switch is the part users could not find before: keep it in the
    // tooltip (plain help + markdown) and in the sub-row table (terminal).
    {
        const auto* out = find( all, "--output" );
        CHECK( out && out->tooltip && std::string( out->tooltip ).find( "never" ) != std::string::npos,
               "--output help mentions `never`" );
        CHECK( out && out->sub_rows && std::string( out->sub_rows ).find( "mat never" ) != std::string::npos,
               "--output help has the `never` switch-off table" );
        CHECK( out && out->arg_signature && std::string( out->arg_signature ).find( "never" ) != std::string::npos,
               "--output signature lists `never`" );
    }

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
             "-- Matrices --\npsi : complex64 | complex32 & state\n"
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
                    std::string( "-- Matrices --\npsi : complex64 | complex32 & state\n"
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
    CHECK( parseCadenceUnit( "walltime", u ) && u == CadenceUnit::Seconds, "walltime parses" );
    CHECK( parseCadenceUnit( "s",  u ) && u == CadenceUnit::Seconds, "s parses (legacy wall alias)" );
    CHECK( !parseCadenceUnit( "fortnight", u ), "unknown unit rejected" );
    CHECK( std::string( cadenceUnitName( CadenceUnit::Seconds ) ) == "walltime", "unit name" );
    CHECK( formatCadence( Cadence{ 0.5, CadenceUnit::Seconds, true } ) == "0.5walltime", "formatCadence walltime" );
    CHECK( formatCadence( Cadence{ 10.0, CadenceUnit::Iterations, true } ) == "10it", "formatCadence it" );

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
    const auto* oe = find( all, "--outputExact" );
    CHECK( oe && oe->get && oe->set, "--outputExact editable (GUI-only exact toggle)" );
    CHECK( Cadence{}.exact == false, "exact landing is opt-in (defaults off)" );
}

// Exact (bitwise) double comparison; prints both values in %a on mismatch.
static bool sameBits( double a, double b, const char* what ) {
    if ( std::memcmp( &a, &b, sizeof( double ) ) == 0 ) return true;
    std::printf( "  %s: got %a, expected %a\n", what, a, b );
    return false;
}

// The GP derivations moved from SystemParameters::calculateAuto() into the
// `.system` files as FORMULAs. They must reproduce the old C++ expressions
// bit for bit, for the declared defaults and for other values.
static void testGpDerivedBitIdentity() {
    std::printf( "-- unit: GP derived formulas are bit-identical to the old C++ --\n" );
    for ( const char* sys : { "gpscalar", "gptetm" } ) {
        selectActiveSystem( sys );
        const SystemDocument& doc = activeDocument();
        const ParameterDecl* m_eff_scaled = doc.parameter( "m_eff_scaled" );
        const ParameterDecl* one_over     = doc.parameter( "one_over_h_bar_s" );
        const ParameterDecl* minus_i_over = doc.parameter( "minus_i_over_h_bar_s" );
        const ParameterDecl* dt_default   = doc.parameter( "dt_default" );
        CHECK( m_eff_scaled && one_over && dt_default, "the GP derived parameters exist" );
        // Only the TE/TM SSFM bodies use -i / h_bar_s.
        CHECK( ( minus_i_over != nullptr ) == ( std::string( sys ) == "gptetm" ),
               "minus_i_over_h_bar_s is declared by gptetm only" );
        if ( !m_eff_scaled || !one_over || !dt_default ) continue;
        CHECK( findBuiltinScalar( "minus_i" ) && findBuiltinScalar( "dx" ) && findBuiltinScalar( "dy" ),
               "formula built-ins are in the table" );
        // dt_default reads the SI built-ins m_e / e_e; they must carry the old
        // literals bit for bit, and stay formula/guard-only.
        CHECK( sameBits( SI::m_e, 9.10938356E-31, "SI::m_e" ) && sameBits( SI::e_e, 1.60217662E-19, "SI::e_e" )
                   && sameBits( SI::h_bar, 1.0545718E-34, "SI::h_bar" ),
               "SI constants keep the historical literals" );
        const BuiltinScalar* bm = findBuiltinScalar( "m_e" );
        const BuiltinScalar* be = findBuiltinScalar( "e_e" );
        const BuiltinScalar* bh = findBuiltinScalar( "h_bar" );
        CHECK( bm && be && bh && !bm->kernel && !be->kernel && !bh->kernel, "SI built-ins are formula/guard-only" );
        CHECK( findBuiltinScalar( "e" ) == nullptr, "Euler's e is not a built-in (a system may declare 'e')" );

        struct Case { double h_bar_s, m_eff, L_x, L_y; unsigned N_c, N_r; };
        const Case cases[] = {
            { std::strtod( doc.parameter( "h_bar_s" )->default_text.c_str(), nullptr ),
              std::strtod( doc.parameter( "m_eff" )->default_text.c_str(), nullptr ), 40.0, 40.0, 128, 128 },
            { 6.582119569e-4, 5.6856e-4, 100.0, 100.0, 400, 400 },
            { 1.0, 1.0, 10.0, 25.0, 64, 200 },
            { 3.3e-3, 7.1e-5, 123.4, 56.7, 511, 257 },
        };
        for ( const Case& c : cases ) {
            // The old calculateAuto() arithmetic, verbatim.
            const double m_e = 9.10938356E-31, e_e = 1.60217662E-19;
            const double dx = c.L_x / ( c.N_c - 1 );
            const double dy = c.L_y / ( c.N_r - 1 );
            const double dt_scaling_factor = m_e / e_e * 1E8 / c.m_eff;
            const double old_m_eff_scaled = -0.5 * c.h_bar_s * c.h_bar_s / c.m_eff;
            const double old_magic = 0.5 * dx * dy / dt_scaling_factor;
            const double old_one_over = 1.0 / c.h_bar_s;
            const std::complex<double> old_minus_i_over( 0.0, -double( 1.0 ) / c.h_bar_s );

            const auto resolve = [&]( const std::string& name ) -> FormulaValue {
                if ( name == "h_bar_s" ) return c.h_bar_s;
                if ( name == "m_eff" ) return c.m_eff;
                if ( name == "dx" ) return dx;
                if ( name == "dy" ) return dy;
                if ( name == "minus_i" ) return std::complex<double>( 0.0, -1.0 );
                if ( name == "m_e" ) return SI::m_e;
                if ( name == "e_e" ) return SI::e_e;
                throw std::runtime_error( "unexpected identifier " + name );
            };
            const FormulaValue a = evaluateFormula( *m_eff_scaled->derived_formula, resolve );
            const FormulaValue b = evaluateFormula( *one_over->derived_formula, resolve );
            const FormulaValue t = evaluateFormula( *dt_default->derived_formula, resolve );
            CHECK( !isComplex( a ) && sameBits( std::get<double>( a ), old_m_eff_scaled, "m_eff_scaled" ),
                   "m_eff_scaled bit-identical" );
            CHECK( !isComplex( b ) && sameBits( std::get<double>( b ), old_one_over, "one_over_h_bar_s" ),
                   "one_over_h_bar_s bit-identical" );
            if ( minus_i_over ) {
                const FormulaValue z = evaluateFormula( *minus_i_over->derived_formula, resolve );
                CHECK( isComplex( z ) && sameBits( std::get<std::complex<double>>( z ).real(), old_minus_i_over.real(), "minus_i_over_h_bar_s.re" )
                           && sameBits( std::get<std::complex<double>>( z ).imag(), old_minus_i_over.imag(), "minus_i_over_h_bar_s.im" ),
                       "minus_i_over_h_bar_s bit-identical (incl. +0.0 real part)" );
            }
            CHECK( !isComplex( t ) && sameBits( std::get<double>( t ), old_magic, "dt_default" ),
                   "dt_default bit-identical to the old magic timestep" );

            // nlse2d declares no dt_default: the generic fallback 0.5 * dx * dy
            // equals the old magic timestep, whose scaling factor cancelled to
            // exactly 1 when m_eff took its auto value m_e / e_e * 1e8.
            const double auto_m_eff = m_e / e_e * 1E8;
            const double old_nlse_factor = m_e / e_e * 1E8 / auto_m_eff;
            CHECK( sameBits( 0.5 * dx * dy, 0.5 * dx * dy / old_nlse_factor, "fallback dt" ),
                   "generic dt fallback equals the old nlse2d magic timestep" );
        }
    }
    selectActiveSystem( "nlse2d" );
    CHECK( activeDocument().parameter( "dt_default" ) == nullptr, "nlse2d uses the generic dt fallback" );
}

// Complex promotion rules: real arithmetic stays real; a complex operand
// promotes; functions and `^` reject complex arguments.
static void testComplexFormula() {
    std::printf( "-- unit: complex formula evaluation --\n" );
    const std::string src =
        "-- Parameters --\n"
        "h : float64 = 4.0\n"
        "z : complex64 | complex32 = FORMULA(2.0 * minus_i / h + 1.0)\n"
        "w2 : complex64 | complex32 = FORMULA(h - imag_unit)\n"
        "bad : complex64 | complex32 = FORMULA(sqrt(minus_i))\n"
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "cx" );
    if ( !r.ok() ) std::printf( "%s\n", formatDiagnostics( r.diagnostics, "cx" ).c_str() );
    CHECK( r.ok(), "complex formula doc parses" );
    if ( !r.ok() ) return;
    const auto resolve = [&]( const std::string& name ) -> FormulaValue {
        if ( name == "h" ) return 4.0;
        if ( name == "minus_i" ) return std::complex<double>( 0.0, -1.0 );
        if ( name == "imag_unit" ) return std::complex<double>( 0.0, 1.0 );
        return 0.0;
    };
    const FormulaValue z = evaluateFormula( *r.document.parameter( "z" )->derived_formula, resolve );
    CHECK( isComplex( z ) && std::get<std::complex<double>>( z ) == std::complex<double>( 1.0, -0.5 ),
           "2 * minus_i / h + 1 = 1 - 0.5i" );
    const FormulaValue w2 = evaluateFormula( *r.document.parameter( "w2" )->derived_formula, resolve );
    CHECK( isComplex( w2 ) && std::get<std::complex<double>>( w2 ) == std::complex<double>( 4.0, -1.0 ),
           "h - imag_unit = 4 - i" );
    bool threw = false;
    try {
        evaluateFormula( *r.document.parameter( "bad" )->derived_formula, resolve );
    } catch ( const std::exception& ) {
        threw = true;
    }
    CHECK( threw, "sqrt of a complex operand is rejected" );
}

int main() {
    testGpscalarDescriptors();
    testGptetmDescriptors();
    testKindMapping();
    testDerivedFormula();
    testGpDerivedBitIdentity();
    testComplexFormula();
    testEnvelopeCliSurface();
    testCadence();
    testCatalog();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL SYSTEM REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
