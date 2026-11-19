/**
 * @file envelope_registry_test.cpp
 * @brief Pins the envelope-slot registry, slot evaluation, layer merging, and the runstring grammar.
 */

#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/envelope.hpp"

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

/**
 * @brief Builds an envelope with one spatial component of amplitude @p amp and a constant time profile.
 * `calculate` reads the per-component cache, which the file-handler overload sizes in
 * prepareCache(); an in-memory test must size it itself.
 * @param[in] amp [Type::real] Amplitude of the spatial component.
  * @return [Envelope] The populated envelope.
 */
static Envelope makeEnvelope( Type::real amp ) {
    Envelope e;
    e.addSpacial( amp, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 0.0, 0.0, 0.0, "constant" );
    e.cache.resize( e.size() );
    return e;
}

/**
 * @brief Describes a 5x5 local grid whose centre lands on an exact sample.
  * @return [Envelope::Dimensions] The 5x5 grid dimensions.
 */
static Envelope::Dimensions dim5() {
    return Envelope::Dimensions( 5, 5, 4.0, 4.0, 1.0, 1.0 );
}

/**
 * @brief Pins one amplitude slot per `& envelope` matrix, in declaration order, targeting its own matrix.
 */
static void testPerMatrixSlots() {
    std::printf( "-- unit: per-matrix slots --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "pulse : complex64 | complex32 & input & envelope\n"
        "mask : float64 | float32 & input & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "slots" );
    CHECK( r.ok(), "synthetic doc parses" );

    EnvelopeRegistry reg;
    reg.build( r.document );

    CHECK( reg.size() == 2, "two declared envelope slots" );
    CHECK( reg.slot( 0 ).name == "pulse" && reg.slot( 1 ).name == "mask", "slot order matches declaration" );
    CHECK( reg.slot( "pulse" )->is_complex, "pulse is complex" );
    CHECK( !reg.slot( "mask" )->is_complex, "mask is real" );
    CHECK( reg.temporalSlots().size() == 2, "every slot is an amplitude slot" );
    CHECK( reg.envelope( "pulse" ) != nullptr, "slot resolves to an Envelope" );

    const auto t = reg.targets( *reg.slot( "pulse" ) );
    CHECK( t.size() == 1 && t[0].matrix == "pulse", "slot targets its own matrix" );

    CHECK( r.document.findMatrix( "pulse_amp" ) >= 0, "pulse_amp synthesized" );
    CHECK( r.document.findMatrix( "pulse_amp_next" ) >= 0, "pulse_amp_next synthesized" );
    CHECK( r.document.matrix( "pulse_amp" )->role == MatrixRole::Auxiliary, "amp is auxiliary" );
}

/**
 * @brief Pins that a slot evaluates into its own matrix and stays real.
 */
static void testEvaluation() {
    std::printf( "-- unit: per-slot evaluation --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state\n"
        "a : complex64 | complex32 & input & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "eval" );
    CHECK( r.ok(), "eval doc parses" );

    EnvelopeRegistry reg;
    reg.build( r.document );
    *reg.envelope( "a" ) = makeEnvelope( 2.0 );

    std::vector<Type::complex> buffer( 25, Type::complex( 0.0, 0.0 ) );
    const Envelope::Dimensions dim = dim5();
    const auto targets = reg.targets( *reg.slot( "a" ) );
    CHECK( targets.size() == 1 && targets[0].matrix == "a", "a targets a" );
    reg.envelope( "a" )->calculate( buffer.data(), Envelope::AllGroups, dim, 0.0, true );

    CHECK( std::fabs( buffer[2 * 5 + 2].real() - 2.0 ) < 1e-9, "slot evaluated into its matrix" );
    CHECK( std::fabs( buffer[2 * 5 + 2].imag() ) < 1e-9, "evaluation stays real" );
}

/**
 * @brief Pins that `& envelope` on a state matrix is a parse error naming the conflict.
 */
static void testStateEnvelopeRejected() {
    std::printf( "-- unit: state + envelope rejected --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & state & envelope\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "bad" );
    CHECK( !r.ok(), "state + envelope is rejected" );
    bool found = false;
    for ( const Diagnostic& d : r.diagnostics )
        if ( d.message.find( "& envelope" ) != std::string::npos ) found = true;
    CHECK( found, "diagnostic names the state/envelope conflict" );
}

/**
 * @brief Pins the slot sets the gpscalar and gptetm systems declare.
 */
static void testBuiltins() {
    std::printf( "-- unit: built-in slot sets --\n" );

    selectActiveSystem( "gpscalar" );
    {
        EnvelopeRegistry reg;
        reg.build( activeDocument() );
        const char* expected[] = { "initial_state", "initial_reservoir", "pump", "pulse", "potential", "fft_mask" };
        CHECK( reg.size() == 6, "gpscalar declares six slots" );
        for ( std::size_t i = 0; i < reg.size() && i < 6; ++i )
            CHECK( reg.slot( i ).name == expected[i], "gpscalar slot name/order" );
        const auto t = reg.targets( *reg.slot( "pulse" ) );
        CHECK( t.size() == 1 && t[0].matrix == "pulse", "gpscalar pulse targets pulse" );
    }

    selectActiveSystem( "gptetm" );
    {
        EnvelopeRegistry reg;
        reg.build( activeDocument() );
        CHECK( reg.find( "pulse_plus" ) >= 0 && reg.find( "pulse_minus" ) >= 0, "gptetm has per-side pulse slots" );
        CHECK( reg.find( "pump_plus" ) >= 0 && reg.find( "pump_minus" ) >= 0, "gptetm has per-side pump slots" );
        const auto pulse = reg.targets( *reg.slot( "pulse_plus" ) );
        CHECK( pulse.size() == 1 && pulse[0].matrix == "pulse_plus", "gptetm pulse_plus targets pulse_plus" );
        CHECK( reg.find( "initial_state" ) >= 0, "gptetm has an initial_state slot" );
    }
}

/**
 * @brief Pins that identical spatial profiles collapse to one buffer summing their temporal amps.
 */
static void testSameSpatialDifferentTime() {
    std::printf( "-- unit: same spatial / different time --\n" );
    Envelope e;
    e.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 0.0, 1.0, 0.0, "gauss" );
    e.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 2.0, 1.0, 0.0, "gauss" );
    e.finalizeLayers( "test" );

    CHECK( e.groupSize() == 1, "identical spatial profiles collapse to one buffer" );
    CHECK( e.size() == 1, "the spatial profile is kept once" );
    CHECK( e.temporal.size() == 2, "both temporal components are kept" );

    e.temporal_envelope.assign( 1, Type::complex( 0.0, 0.0 ) );
    e.updateTemporal( 0.0 );
    const Type::real expected = gaussian_envelope( 0.0, 0.0, 1.0, 0.0 ) + gaussian_envelope( 0.0, 2.0, 1.0, 0.0 );
    CHECK( std::fabs( Math::real( e.temporal_envelope[0] ) - expected ) < 1e-12,
           "layer amp is the host sum of its temporal components" );
}

/**
 * @brief Pins that different spatial profiles sharing a temporal profile merge into one summed buffer.
 */
static void testDifferentSpatialSameTime() {
    std::printf( "-- unit: different spatial / same time --\n" );
    Envelope e;
    e.addSpacial( 2.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 0.0, 1.0, 0.0, "gauss" );
    e.addSpacial( 3.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 0.0, 1.0, 0.0, "gauss" );
    e.finalizeLayers( "test" );

    CHECK( e.groupSize() == 1, "identical temporal profiles collapse to one buffer" );
    CHECK( e.size() == 2, "both spatial profiles are kept" );

    e.cache.resize( e.size() );
    std::vector<Type::complex> buf( 25, Type::complex( 0.0, 0.0 ) );
    e.calculate( buf.data(), 0, dim5() );
    CHECK( std::fabs( buf[2 * 5 + 2].real() - 5.0 ) < 1e-9, "the two spatial profiles sum in the merged buffer" );
}

/**
 * @brief Pins that differing spatial and temporal profiles stay in separate buffers.
 */
static void testBothDifferent() {
    std::printf( "-- unit: different spatial / different time --\n" );
    Envelope e;
    e.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 0.0, 1.0, 0.0, "gauss" );
    e.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    e.addTemporal( 2.0, 1.0, 0.0, "gauss" );
    e.finalizeLayers( "test" );
    CHECK( e.groupSize() == 1, "same spatial / different time -> one buffer" );

    Envelope d;
    d.addSpacial( 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    d.addTemporal( 0.0, 1.0, 0.0, "gauss" );
    d.addSpacial( 2.0, 2.0, 2.0, 0.0, 0.0, 1.0, "local", "add", "none" );
    d.addTemporal( 2.0, 1.0, 0.0, "gauss" );
    d.finalizeLayers( "test" );
    CHECK( d.groupSize() == 2, "different spatial / different time -> two buffers" );
}

/**
 * @brief Splits a string into whitespace-separated tokens.
 * @param[in] s [const std::string&] String to split.
  * @return [std::vector<std::string>] The tokens in order of appearance.
 */
static std::vector<std::string> tokensOf( const std::string& s ) {
    std::istringstream iss( s );
    std::vector<std::string> out;
    std::string w;
    while ( iss >> w ) out.push_back( w );
    return out;
}

/**
 * @brief Parses a runstring, rewriting the per-slot `--envelope <slot>` form into `--<slot>`.
 * @param[in] slot [const std::string&] Envelope slot the runstring belongs to.
 * @param[in] runstring [const std::string&] Runstring using the per-slot `--envelope <slot>` form.
  * @return [Envelope] The envelope parsed from the rewritten runstring.
 */
static Envelope reparse( const std::string& slot, const std::string& runstring ) {
    std::vector<std::string> body = tokensOf( runstring );
    std::vector<std::string> translated;
    for ( std::size_t i = 0; i < body.size(); ) {
        if ( i + 1 < body.size() && body[i] == "--envelope" && body[i + 1] == slot ) {
            translated.push_back( "--" + slot );
            i += 2;
        } else {
            translated.push_back( body[i] );
            i += 1;
        }
    }
    std::vector<std::string> storage;
    storage.push_back( "phoenix" );
    for ( auto& t : translated ) storage.push_back( t );
    std::vector<char*> ptrs;
    for ( auto& s : storage ) ptrs.push_back( s.data() );
    return Envelope::fromCommandlineArguments( (int)ptrs.size(), ptrs.data(), slot, true );
}

/**
 * @brief Pins that the per-term time lists survive a toRunstring/parse round-trip.
 */
static void testRunstringRoundtrip() {
    std::printf( "-- unit: per-layer runstring round-trip --\n" );
    const std::string src =
        "--pulse 1 add width 1 1 pos 0 0 type gauss time gauss 0 1 0 time gauss 2 1 0\n"
        "--pulse 3 add width 1 1 pos 0 0 type gauss time gauss 0 1 0 time gauss 2 1 0\n";
    Envelope a = reparse( "pulse", src );
    CHECK( a.groupSize() == 1, "layers sharing a temporal list merge into one buffer" );
    CHECK( a.size() == 2, "both spatial profiles are kept" );

    const std::string r1 = a.toRunstring( "pulse", true );
    Envelope b = reparse( "pulse", r1 );
    const std::string r2 = b.toRunstring( "pulse", true );
    CHECK( r1 == r2, "toRunstring -> parse -> toRunstring is a fixed point" );
}

/**
 * @brief Runs every envelope-registry case and returns non-zero on any failed check.
  * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testPerMatrixSlots();
    testEvaluation();
    testStateEnvelopeRejected();
    testBuiltins();
    testSameSpatialDifferentTime();
    testDifferentSpatialSameTime();
    testBothDifferent();
    testRunstringRoundtrip();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ENVELOPE REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
