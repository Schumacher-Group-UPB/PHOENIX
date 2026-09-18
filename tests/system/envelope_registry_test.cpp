// envelope_registry_test.cpp — host-only unit tests for the C1 subplan-08
// envelope-slot registry (include/system/definition/envelope_registry.hpp):
// arbitrary slot count, temporal-slot discovery, target-set expansion via the
// matrix `group` tag, the per-target polarization filter, and multi-slot
// stacking (the `Envelope::calculate` clear/accumulate contract).
//
// No CUDA, no Vulkan, no device.

#include <cmath>
#include <cstdio>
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

// A slot's Envelope with one spatial component of amplitude `amp`, `add`
// behaviour and local coordinates (so the grid centre is an exact sample).
static Envelope makeEnvelope( Type::real amp, bool temporal ) {
    Envelope e;
    e.addSpacial( amp, 1.0, 1.0, 0.0, 0.0, 1.0, "local+noDivide", "both", "add", "none" );
    if ( temporal )
        e.addTemporal( 0.0, 1.0, 0.0, "constant" );
    else
        e.addTemporal( 0.0, 0.0, 0.0, "constant" );
    // `calculate` indexes the per-component cache; the file-handler overload
    // sizes it via prepareCache(), which the in-memory test skips.
    e.cache.resize( e.size() );
    return e;
}

static Envelope::Dimensions dim5() {
    return Envelope::Dimensions( 5, 5, 4.0, 4.0, 1.0, 1.0 );
}

static void testTemporalSlots() {
    std::printf( "-- unit: temporal slot discovery --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
        "pulse : complex64 | complex32 & matrix & input\n"
        "mask : float64 | float32 & matrix & input\n"
        "-- Envelopes --\n"
        "pulse : target pulse, complex, spatial, temporal\n"
        "mask : target mask, real, spatial\n"
        "initialState : target psi, complex, spatial\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "temporal" );
    CHECK( r.ok(), "synthetic doc parses" );

    EnvelopeRegistry reg;
    reg.build( r.document, {}, []( const EnvelopeSlot& s ) { return makeEnvelope( 1.0, s.temporal ); } );

    CHECK( reg.size() == 3, "three declared slots" );
    const std::vector<int> ts = reg.temporalSlots();
    CHECK( ts.size() == 1 && reg.slot( (std::size_t)ts[0] ).name == "pulse",
           "only the temporal slot is an amplitude slot" );
    CHECK( reg.slot( "mask" ) && !reg.slot( "mask" )->amplitude, "a spatial slot has no amplitude" );
    CHECK( reg.envelope( "pulse" ) != nullptr, "slot resolves to an Envelope" );
}

// Two slots on one matrix stack in declaration order.
static void testStacking() {
    std::printf( "-- unit: multi-slot stacking --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
        "m : complex64 | complex32 & matrix & input\n"
        "-- Envelopes --\n"
        "a : target m, complex, spatial\n"
        "b : target m, complex, spatial\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "stack" );
    CHECK( r.ok(), "stacking doc parses" );

    EnvelopeRegistry reg;
    reg.build( r.document, {}, []( const EnvelopeSlot& s ) {
        return makeEnvelope( s.name == "a" ? 2.0 : 3.0, s.temporal );
    } );

    // Both slots target `m`; the second is an "arbitrary extra slot" that the
    // registry records and evaluates.
    CHECK( reg.targets( r.document, *reg.slot( "a" ) ).size() == 1, "a targets m" );
    CHECK( reg.targets( r.document, *reg.slot( "b" ) ).size() == 1, "b targets m" );

    std::vector<Type::complex> buffer( 25, Type::complex( 0.0, 0.0 ) );
    const Envelope::Dimensions dim = dim5();
    bool first = true;
    for ( const EnvelopeSlot& s : reg.slots() ) {
        for ( const EnvelopeTarget& t : reg.targets( r.document, s ) ) {
            if ( t.matrix != "m" ) continue;
            s.envelope->calculate( buffer.data(), Envelope::AllGroups, t.polarization, dim, 0.0, first );
            first = false;
        }
    }
    // Centre pixel (col=2,row=2) of the 5x5 local grid: 2 + 3.
    CHECK( std::fabs( buffer[2 * 5 + 2].real() - 5.0 ) < 1e-9, "stacked evaluation is the layered sum" );
    CHECK( std::fabs( buffer[2 * 5 + 2].imag() ) < 1e-9, "stacked evaluation stays real" );
}

// A `both` slot fills the whole group; a `plus` slot leaves the minus side out.
static void testGroupAndPolarization() {
    std::printf( "-- unit: group expansion + polarization filter --\n" );
    const std::string src =
        "-- Matrices --\n"
        "psi : complex64 | complex32 & matrix & state\n"
        "p_plus : complex64 | complex32 & matrix & input & group p\n"
        "p_minus : complex64 | complex32 & matrix & input & group p\n"
        "-- Envelopes --\n"
        "both_env : target p_plus, complex, spatial, polarization both\n"
        "plus_env : target p_plus, complex, spatial, polarization plus\n"
        "-- Kernel --\n"
        "    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "groups" );
    CHECK( r.ok(), "group doc parses" );

    EnvelopeRegistry reg;
    reg.build( r.document, {}, []( const EnvelopeSlot& s ) { return makeEnvelope( 1.0, s.temporal ); } );

    const std::vector<EnvelopeTarget> both = reg.targets( r.document, *reg.slot( "both_env" ) );
    CHECK( both.size() == 2, "both slot spans the two-matrix group" );
    bool plus = false, minus = false;
    for ( const EnvelopeTarget& t : both ) {
        if ( t.matrix == "p_plus" && t.polarization == Envelope::Polarization::Plus ) plus = true;
        if ( t.matrix == "p_minus" && t.polarization == Envelope::Polarization::Minus ) minus = true;
    }
    CHECK( plus && minus, "both slot uses per-target polarization" );

    const std::vector<EnvelopeTarget> plus_only = reg.targets( r.document, *reg.slot( "plus_env" ) );
    CHECK( plus_only.size() == 1 && plus_only[0].matrix == "p_plus",
           "plus-only slot leaves the minus side untouched" );
}

// The built-ins declare exactly the historical envelope set, and gptetm's
// twin matrices resolve through the group tags.
static void testBuiltins() {
    std::printf( "-- unit: built-in slot sets --\n" );

    selectActiveSystem( "gpscalar" );
    {
        EnvelopeRegistry reg;
        reg.build( activeDocument(), {}, []( const EnvelopeSlot& s ) { return makeEnvelope( 1.0, s.temporal ); } );
        const char* expected[] = { "pulse", "pump", "potential", "fftMask", "initialState", "initialReservoir" };
        CHECK( reg.size() == 6, "gpscalar declares six slots" );
        for ( std::size_t i = 0; i < reg.size() && i < 6; ++i )
            CHECK( reg.slot( i ).name == expected[i], "gpscalar slot name/order" );
        CHECK( reg.temporalSlots().size() == 3, "gpscalar has three temporal slots" );
        const auto t = reg.targets( activeDocument(), *reg.slot( "pulse" ) );
        CHECK( t.size() == 1 && t[0].matrix == "pulse", "gpscalar pulse targets pulse" );
    }

    selectActiveSystem( "gptetm" );
    {
        EnvelopeRegistry reg;
        reg.build( activeDocument(), {}, []( const EnvelopeSlot& s ) { return makeEnvelope( 1.0, s.temporal ); } );
        const auto pulse = reg.targets( activeDocument(), *reg.slot( "pulse" ) );
        CHECK( pulse.size() == 2, "gptetm pulse spans pulse_plus + pulse_minus" );
        bool plus = false, minus = false;
        for ( const EnvelopeTarget& t : pulse ) {
            if ( t.matrix == "pulse_plus" && t.polarization == Envelope::Polarization::Plus ) plus = true;
            if ( t.matrix == "pulse_minus" && t.polarization == Envelope::Polarization::Minus ) minus = true;
        }
        CHECK( plus && minus, "gptetm pulse uses per-target polarization" );

        const auto init = reg.targets( activeDocument(), *reg.slot( "initialState" ) );
        CHECK( init.size() == 2, "gptetm initialState spans psi_plus + psi_minus" );
    }
}

int main() {
    testTemporalSlots();
    testStacking();
    testGroupAndPolarization();
    testBuiltins();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    if ( g_failures == 0 ) std::printf( "ALL ENVELOPE REGISTRY CHECKS PASSED\n" );
    return g_failures == 0 ? 0 : 1;
}
