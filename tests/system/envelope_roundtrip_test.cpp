/**
 * @file envelope_roundtrip_test.cpp
 * @brief Pins the single envelope text path: every component kind round-trips through the `--envelope`
 * grammar, shared `a+b` clauses, workspace presets and formula (`expr`) terms.
 */

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "system/definition/active_system.hpp"
#include "system/definition/envelope_registry.hpp"
#include "system/envelope.hpp"
#include "system/envelope_presets.hpp"
#include "system/envelope_runstring.hpp"

using namespace PHOENIX;
using namespace PHOENIX::System;

static int g_failures = 0;
static int g_checks = 0;

#define CHECK( cond, msg )                                               \
    do {                                                                 \
        ++g_checks;                                                      \
        if ( !( cond ) ) {                                               \
            ++g_failures;                                                \
            std::printf( "FAIL [%s:%d] %s\n", __FILE__, __LINE__, msg ); \
        }                                                                \
    } while ( 0 )

/**
 * @brief Parses clause text and aborts the test run on failure.
 * @param[in] text [const std::string&] Clause text.
 * @param[out] slots [std::vector<std::string>&] Receives the slot names.
 * @return [Envelope] The parsed envelope; empty after a reported failure.
 */
static Envelope parseOrFail( const std::string& text, std::vector<std::string>& slots ) {
    Envelope e;
    std::string error;
    if ( !EnvelopeText::parseClause( text, slots, e, error ) ) {
        ++g_checks;
        ++g_failures;
        std::printf( "FAIL parse of '%s': %s\n", text.c_str(), error.c_str() );
    }
    return e;
}

/**
 * @brief True when two envelopes agree on every serialized field.
 * @param[in] a [const Envelope&] First envelope.
 * @param[in] b [const Envelope&] Second envelope.
 * @return [bool] true when all per-term and per-temporal fields and slot settings are equal.
 */
static bool sameEnvelope( const Envelope& a, const Envelope& b ) {
    return a.amp == b.amp && a.width_x == b.width_x && a.width_y == b.width_y && a.x == b.x && a.y == b.y &&
           a.exponent == b.exponent && a.k0_x == b.k0_x && a.k0_y == b.k0_y && a.m == b.m && a.s_type == b.s_type &&
           a.s_behavior == b.s_behavior && a.load_path == b.load_path && a.expr == b.expr && a.ads_mode == b.ads_mode &&
           a.ads_value == b.ads_value && a.move_kind == b.move_kind && a.move_p1 == b.move_p1 && a.move_p2 == b.move_p2 &&
           a.move_p3 == b.move_p3 && a.move_points == b.move_points && a.move_custom_path == b.move_custom_path &&
           a.t0 == b.t0 && a.sigma == b.sigma && a.freq == b.freq && a.s_temp == b.s_temp &&
           a.load_path_temporal == b.load_path_temporal && a.temporal_term == b.temporal_term &&
           a.group_identifier == b.group_identifier && a.compute_mode == b.compute_mode &&
           a.cache_after_steps == b.cache_after_steps;
}

/**
 * @brief Runs one clause through parse, write, parse and write again.
 * @param[in] text [const std::string&] Clause text to start from.
 * @param[in] expect_fragment [const std::string&] Text the written clause must contain; empty to skip.
 */
static void roundtrip( const std::string& text, const std::string& expect_fragment = std::string() ) {
    std::vector<std::string> slots1, slots2;
    const Envelope first = parseOrFail( text, slots1 );
    const std::string written = EnvelopeText::clause( first, slots1 );
    const Envelope second = parseOrFail( written, slots2 );
    const std::string rewritten = EnvelopeText::clause( second, slots2 );
    const std::string label = "round trip: " + text;
    CHECK( first.size() > 0, label.c_str() );
    CHECK( written == rewritten, ( label + " (text is a fixed point)" ).c_str() );
    CHECK( sameEnvelope( first, second ), ( label + " (fields survive)" ).c_str() );
    if ( !expect_fragment.empty() )
        CHECK( written.find( expect_fragment ) != std::string::npos, ( label + " keeps '" + expect_fragment + "'" ).c_str() );
}

/**
 * @brief Every component kind of the grammar survives writing and re-reading.
 */
static void testEveryComponentKind() {
    std::printf( "-- unit: every component kind round-trips --\n" );
    for ( const char* shape : { "gauss", "sech", "lorentz", "disk", "parabola", "sinc", "exp", "lattice", "cross", "gauss+ring",
                                "gauss+outerExponent", "gauss+normalize", "gauss+local", "sech+ring+local" } )
        roundtrip( std::string( "--envelope pump 12.5 add width 4 5 pos -3.25 7 type " ) + shape, std::string( "type " ) + shape );

    for ( const char* op : { "add", "subtract", "multiply", "divide", "replace", "max", "min", "average", "adaptive+add",
                             "add+complex", "multiply+conjugate", "add+real", "add+imag" } )
        roundtrip( std::string( "--envelope pump 1 add width 2 2\n--envelope pump 0.5 " ) + op + " width 3 3 pos 1 1", op );

    roundtrip( "--envelope pump 1 add width 6 6 exponent 2.5", "exponent 2.5" );
    roundtrip( "--envelope pump 1 add width 6 6 charge 3", "charge 3" );
    roundtrip( "--envelope pump 1 add width 6 6 charge -2", "charge -2" );
    roundtrip( "--envelope pump 1 add width 6 6 momenta 0.125 -0.5", "momenta 0.125 -0.5" );
    roundtrip( "--envelope pump 1 add width 6 6 ads auto", "ads auto" );
    roundtrip( "--envelope pump 1 add width 6 6 ads 0.01", "ads 0.01" );
    roundtrip( "--envelope pump 1 add width 6 6 move linear 0.5 -0.25", "move linear 0.5 -0.25" );
    roundtrip( "--envelope pump 1 add width 6 6 move orbit 3 0.125", "move orbit 3 0.125" );
    roundtrip( "--envelope pump 1 add width 6 6 move oscillate 1 2 0.5", "move oscillate 1 2 0.5" );
    roundtrip( "--envelope pump 1 add width 6 6 move rotate 0.25", "move rotate 0.25" );
    roundtrip( "--envelope pump 1 add width 6 6 move custom 0,0,0,5,1,2,9,4,4", "move custom" );
    roundtrip( "--envelope pump 1 add width 6 6 move custom load \"my traj.txt\"", "load \"my traj.txt\"" );
    roundtrip( "--envelope pump 1 add width 6 6 compute device cache_after 3", "compute device cache_after 3" );
    roundtrip( "--envelope pump 1 add width 6 6 compute cached", "compute cached" );

    roundtrip( "--envelope pump 2 add width 6 6 time iexp t0 5 sigma 2 freq 1.5", "time iexp t0 5 sigma 2 freq 1.5" );
    roundtrip( "--envelope pump 2 add width 6 6 time cos t0 5 sigma 2 freq 1.5", "time cos" );
    roundtrip( "--envelope pump 2 add width 6 6 time gauss t0 5 sigma 2 freq 2", "time gauss" );
    roundtrip( "--envelope pump 2 add width 6 6 time constant", "time constant" );
    roundtrip( "--envelope pump 2 add width 6 6 time load \"drive file.txt\"", "time load \"drive file.txt\"" );
    roundtrip( "--envelope pump 2 add width 6 6 time gauss t0 5 sigma 2 freq 1 time iexp t0 9 sigma 3 freq 0.5", "time iexp t0 9" );

    roundtrip( "--envelope pump load \"maps/pump 1.npy\" 3 add", "load \"maps/pump 1.npy\" 3 add" );
    roundtrip( "--envelope pump load pump.npy 3 multiply time iexp t0 1 sigma 2 freq 3", "load pump.npy 3 multiply" );
    roundtrip( "--envelope pump load pump.npy 3 add time load drive.txt", "time load drive.txt" );

    roundtrip( "--envelope pump 1 add width 6 6\n--envelope pump 0.25 multiply width 2 2 pos 1 0 time gauss t0 4 sigma 1 freq 1\n"
               "--envelope pump 1 replace width 3 3 move linear 1 0" );
    roundtrip( "--envelope pump 1 add width 6 6 type gauss+ring charge 1 momenta 0.1 0.2 ads auto move orbit 2 0.5 "
               "compute device time iexp t0 3 sigma 2 freq 1",
               "type gauss+ring" );
}

/**
 * @brief Formula terms round-trip with their quoting, including awkward text.
 */
static void testExpressionRoundtrip() {
    std::printf( "-- unit: formula terms round-trip --\n" );
    roundtrip( "--envelope pump 10 add expr \"exp(-(x^2+y^2)/100)\"", "expr \"exp(-(x^2+y^2)/100)\"" );
    roundtrip( "--envelope pump 10 add expr \"exp( -(x^2 + y^2) / 100 )\"", "expr \"exp( -(x^2 + y^2) / 100 )\"" );
    roundtrip( "--envelope pump 10 add expr \"-x\"", "expr \" -x\"" );
    roundtrip( "--envelope pump 1 add expr \"cos(phi) * r\"", "expr \"cos(phi) * r\"" );
    roundtrip( "--envelope pump 4 multiply expr \"step(30-r)\" time gauss t0 5 sigma 2 freq 1" );
    roundtrip( "--envelope pump 1 add width 5 5\n--envelope pump 2 subtract expr \"exp(-r^2/40)\"\n--envelope pump 1 add expr \"x\" compute cached" );

    std::vector<std::string> slots;
    Envelope e;
    std::string error;
    CHECK( !EnvelopeText::parseClause( "--envelope pump 1 add expr \"exp(-q)\"", slots, e, error ) && error.find( "'q'" ) != std::string::npos,
           "unknown formula variable is reported by name" );
    CHECK( !EnvelopeText::parseClause( "--envelope pump 1 add expr \"exp((x\"", slots, e, error ) && !error.empty(),
           "formula syntax error is reported" );
    CHECK( !EnvelopeText::parseClause( "--envelope pump 1 add width 3 3 expr \"x\"", slots, e, error ) && error.find( "width" ) != std::string::npos,
           "formula combined with a shape keyword is rejected" );
    CHECK( !EnvelopeText::parseClause( "--envelope pump 1 add expr \"\"", slots, e, error ), "empty formula is rejected" );
}

/**
 * @brief The formula grid convention matches the built-in profile, and the host-only classification holds.
 */
static void testExpressionEvaluation() {
    std::printf( "-- unit: formula evaluation --\n" );
    const int N = 33;
    const Type::real L = 40.0, d = L / ( N - 1 );
    const Envelope::Dimensions dim( N, N, L, L, d, d );

    std::vector<std::string> slots;
    Envelope formula = parseOrFail( "--envelope pump 3 add expr \"exp(-(x^2+y^2)/100)\"", slots );
    const Type::real w = std::sqrt( 50.0 );
    Envelope builtin;
    builtin.addSpacial( 3.0, w, w, 0.0, 0.0, 1.0, "gauss", "add", "none" );
    builtin.addTemporal( 0.0, 0.0, 0.0, "constant" );
    builtin.finalizeLayers();
    builtin.cache.resize( builtin.size() );
    formula.cache.resize( formula.size() );

    std::vector<Type::complex> a( N * N ), b( N * N );
    formula.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    builtin.calculate( b.data(), 0, dim, 0.0, true, 0.0 );
    double worst = 0.0;
    for ( int i = 0; i < N * N; ++i )
        worst = std::max( worst, std::abs( std::complex<double>( a[i].real() - b[i].real(), a[i].imag() - b[i].imag() ) ) );
    CHECK( worst < 1e-12, "expr gaussian equals the built-in gauss of the same width on dx = L/(N-1)" );
    CHECK( std::fabs( a[( N / 2 ) * N + N / 2].real() - 3.0 ) < 1e-12, "peak at the grid centre equals the amplitude" );

    Envelope coords = parseOrFail( "--envelope pump 1 add expr \"x + 100*y\"", slots );
    coords.cache.resize( coords.size() );
    coords.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    CHECK( std::fabs( a[0].real() - ( -L / 2 - 100 * L / 2 ) ) < 1e-9, "first cell sits at (-L/2, -L/2)" );
    CHECK( std::fabs( a[N * N - 1].real() - ( L / 2 + 100 * L / 2 ) ) < 1e-9, "last cell sits at (+L/2, +L/2)" );

    Envelope neg = parseOrFail( "--envelope pump 1 add expr \"-x^2 + 2^-1\"", slots );
    neg.cache.resize( neg.size() );
    neg.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    CHECK( std::fabs( a[N * N - 1].real() - ( -( L / 2 ) * ( L / 2 ) + 0.5 ) ) < 1e-9, "unary minus binds looser than ^ (-x^2 = -(x^2), 2^-1 = 0.5)" );

    Envelope polar = parseOrFail( "--envelope pump 1 add expr \"r*cos(phi) - x\"", slots );
    polar.cache.resize( polar.size() );
    polar.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    double polar_worst = 0.0;
    for ( int i = 0; i < N * N; ++i ) polar_worst = std::max( polar_worst, std::fabs( (double)a[i].real() ) );
    CHECK( polar_worst < 1e-9, "r*cos(phi) equals x" );

    Envelope product = parseOrFail( "--envelope pump 1 add expr \"1 + 0*x\"\n--envelope pump 2 multiply expr \"x\"", slots );
    product.cache.resize( product.size() );
    product.calculate( a.data(), 0, dim, 0.0, true, 0.0 );
    CHECK( product.isChain() && std::fabs( a[N * N - 1].real() - L ) < 1e-9, "formula terms combine in an operator chain" );

    Envelope timed = parseOrFail( "--envelope pump 1 add expr \"x\" time gauss t0 0 sigma 5 freq 1\n"
                                  "--envelope pump 1 subtract expr \"y\" time cos t0 3 sigma 4 freq 1", slots );
    CHECK( timed.isTemporalChain() && timed.chainNeedsHost() && timed.hasExpression(),
           "a time-dependent formula chain is host-evaluated" );
    CHECK( timed.resolvedComputeMode() == Envelope::ComputeMode::Cached, "a host-evaluated chain resolves to cached" );
    Envelope plain = parseOrFail( "--envelope pump 1 add expr \"x\" compute device", slots );
    CHECK( plain.hasExpression() && plain.resolvedComputeMode() == Envelope::ComputeMode::Device,
           "an explicit device request is kept on the envelope (the solver falls back to the host buffer)" );
}

/**
 * @brief Numbers must be whole tokens, and a formula that overflows is reported by name.
 */
static void testStrictInput() {
    std::printf( "-- unit: strict numbers and non-finite formulas --\n" );
    std::vector<std::string> slots;
    Envelope e;
    std::string error;
    CHECK( !EnvelopeText::parseClause( "--envelope pump 1 add width 2 2 exponent 2x", slots, e, error ) && error.find( "'2x'" ) != std::string::npos,
           "a partly numeric exponent is an error naming the token" );
    CHECK( !EnvelopeText::parseClause( "--envelope pump 1.5e add width 2 2", slots, e, error ) && error.find( "1.5e" ) != std::string::npos,
           "a partly numeric amplitude is an error" );
    CHECK( EnvelopeText::parseClause( "--envelope pump 1.5e-1 add width 2 2 exponent 2.5", slots, e, error ), "ordinary numbers still parse" );

    const Envelope::Dimensions dim( 5, 5, 4.0, 4.0, 1.0, 1.0 );
    Envelope overflow = parseOrFail( "--envelope pump 1 add expr \"exp(1000)\"", slots );
    overflow.cache.resize( overflow.size() );
    std::vector<Type::complex> buf( 25 );
    bool threw = false;
    try {
        overflow.calculate( buf.data(), 0, dim, 0.0, true, 0.0 );
    } catch ( const std::runtime_error& err ) {
        threw = std::string( err.what() ).find( "exp(1000)" ) != std::string::npos && std::string( err.what() ).find( "non-finite" ) != std::string::npos;
    }
    CHECK( threw, "a non-finite formula value raises an error naming the formula" );
    Envelope hole = parseOrFail( "--envelope pump 1 add expr \"1/x\"", slots );
    hole.cache.resize( hole.size() );
    CHECK( ( hole.calculate( buf.data(), 0, dim, 0.0, true, 0.0 ), true ), "division by zero in a formula is finite (the grammar yields zero)" );
}

/**
 * @brief Builds a registry with the given envelope matrices.
 * @param[in] names [const std::vector<std::string>&] Envelope matrix names, in declaration order.
 * @param[out] registry [EnvelopeRegistry&] Receives the built slots.
 * @return [bool] true when the synthetic document parsed.
 */
static bool buildRegistry( const std::vector<std::string>& names, EnvelopeRegistry& registry ) {
    std::string src = "-- Matrices --\npsi : complex64 | complex32 & state\n";
    for ( const std::string& n : names )
        src += n + " : complex64 | complex32 & input & envelope\n";
    src += "-- Kernel --\n    out(psi)[i] = in(psi)[i];\n";
    const SystemParseResult r = parseSystemSource( src, "roundtrip" );
    if ( !r.ok() ) return false;
    registry.build( r.document );
    return true;
}

/**
 * @brief Parses a runstring into a registry through the production reader.
 * @param[in] text [const std::string&] Runstring text; tokens split on whitespace (no quoting).
 * @param[in,out] registry [EnvelopeRegistry&] Registry that receives the envelopes.
 */
static void readInto( const std::string& text, EnvelopeRegistry& registry ) {
    std::vector<std::string> storage{ "phoenix" };
    std::string cur;
    for ( const char c : text + " " ) {
        if ( c == ' ' || c == '\n' ) {
            if ( !cur.empty() ) storage.push_back( cur );
            cur.clear();
        } else {
            cur.push_back( c );
        }
    }
    std::vector<char*> ptrs;
    for ( std::string& s : storage ) ptrs.push_back( s.data() );
    EnvelopeText::parseSlots( (int)ptrs.size(), ptrs.data(), registry, "roundtrip" );
}

/**
 * @brief A shared `a+b` clause writes and reads back as one clause; unequal slots stay separate.
 */
static void testSharedSlots() {
    std::printf( "-- unit: shared a+b clauses --\n" );
    EnvelopeRegistry reg;
    CHECK( buildRegistry( { "pump_plus", "pump_minus", "pot" }, reg ), "synthetic doc parses" );
    readInto( "--envelope pump_plus+pump_minus 100 add width 8 8 type gauss+ring "
              "--envelope pot 2 add width 3 3",
              reg );
    CHECK( reg.envelope( "pump_plus" )->size() == 1 && reg.envelope( "pump_minus" )->size() == 1, "both channels received the component" );
    CHECK( reg.envelope( "pump_plus" ) != reg.envelope( "pump_minus" ), "each channel owns its envelope" );

    const std::string text = EnvelopeText::clauses( reg );
    const std::size_t joint = text.find( "--envelope pump_plus+pump_minus " );
    CHECK( joint != std::string::npos && text.find( "--envelope pump_plus+pump_minus ", joint + 1 ) == std::string::npos,
           "the shared envelope is written as one joint clause" );
    CHECK( text.find( "--envelope pump_plus " ) == std::string::npos && text.find( "--envelope pump_minus " ) == std::string::npos,
           "no separate per-channel clause remains" );
    CHECK( text.find( "--envelope pot " ) != std::string::npos, "an unrelated slot keeps its own clause" );

    EnvelopeRegistry again;
    CHECK( buildRegistry( { "pump_plus", "pump_minus", "pot" }, again ), "second registry builds" );
    readInto( text, again );
    CHECK( EnvelopeText::clauses( again ) == text, "joint clauses are a fixed point" );
    CHECK( sameEnvelope( *again.envelope( "pump_plus" ), *reg.envelope( "pump_plus" ) ) &&
               sameEnvelope( *again.envelope( "pump_minus" ), *reg.envelope( "pump_minus" ) ),
           "both channels survive the round trip" );

    EnvelopeRegistry diverged;
    CHECK( buildRegistry( { "pump_plus", "pump_minus" }, diverged ), "third registry builds" );
    readInto( "--envelope pump_plus+pump_minus 100 add width 8 8 --envelope pump_minus 5 add width 2 2", diverged );
    const std::string split = EnvelopeText::clauses( diverged );
    CHECK( split.find( '+' ) == std::string::npos || split.find( "pump_plus+pump_minus" ) == std::string::npos,
           "channels that differ are written as separate clauses" );

    std::vector<std::string> slots;
    const Envelope e = parseOrFail( "--envelope pump_plus+pump_minus 1 add width 2 2", slots );
    CHECK( slots.size() == 2 && slots[0] == "pump_plus" && slots[1] == "pump_minus", "parseClause reports the shared slots" );
    CHECK( EnvelopeText::clause( e, slots ).rfind( "--envelope pump_plus+pump_minus ", 0 ) == 0, "clause() writes a joint clause for two slots" );
    CHECK( EnvelopeText::clause( e, {} ).empty(), "no slots, no clause" );

    EnvelopeRegistry bad;
    CHECK( buildRegistry( { "a" }, bad ), "registry for the error case builds" );
    bool threw = false;
    try {
        readInto( "--envelope a+nope 1 add width 2 2", bad );
    } catch ( const std::runtime_error& err ) {
        threw = std::string( err.what() ).find( "Unknown envelope slot 'nope'" ) != std::string::npos;
    }
    CHECK( threw, "an undeclared slot in a joint clause keeps today's error" );
}

/**
 * @brief Presets save, list, load and delete in the workspace folder and report problems as messages.
 */
static void testPresets() {
    std::printf( "-- unit: presets --\n" );
    namespace fs = std::filesystem;
    const fs::path workspace = fs::temp_directory_path() / "phoenix_envelope_preset_test";
    fs::remove_all( workspace );

    std::vector<std::string> slots;
    const Envelope source = parseOrFail( "--envelope pump_plus+pump_minus 7 add width 4 6 pos 1 2 type gauss+ring "
                                         "time iexp t0 3 sigma 2 freq 1\n"
                                         "--envelope pump_plus+pump_minus 2 multiply expr \"exp(-r^2/50)\"",
                                         slots );
    std::string error;
    CHECK( EnvelopePresets::list( workspace ).empty(), "a missing preset folder lists nothing" );
    CHECK( EnvelopePresets::save( workspace, "double ring", source, slots, error ), "save succeeds" );
    CHECK( fs::exists( workspace / "presets" / "envelopes" / "double ring.env" ), "the preset is a .env file in presets/envelopes" );
    CHECK( EnvelopePresets::save( workspace, "alpha", source, { "pump" }, error ), "second save succeeds" );
    const std::vector<std::string> names = EnvelopePresets::list( workspace );
    CHECK( names.size() == 2 && names[0] == "alpha" && names[1] == "double ring", "list returns sorted preset names" );

    Envelope loaded;
    std::vector<std::string> loaded_slots;
    CHECK( EnvelopePresets::load( workspace, "double ring", loaded, loaded_slots, error ), "load succeeds" );
    CHECK( sameEnvelope( loaded, source ), "the loaded preset equals the saved envelope" );
    CHECK( loaded_slots == slots, "the preset remembers its slots" );
    CHECK( EnvelopePresets::save( workspace, "double ring", source, slots, error ), "saving again overwrites" );

    CHECK( !EnvelopePresets::save( workspace, "../escape", source, slots, error ) && !error.empty(), "path separators in a name are rejected" );
    CHECK( !EnvelopePresets::save( workspace, "", source, slots, error ), "an empty name is rejected" );
    CHECK( !EnvelopePresets::save( workspace, "x", Envelope(), slots, error ) && error.find( "empty" ) != std::string::npos, "an empty envelope is not saved" );
    CHECK( !EnvelopePresets::load( workspace, "missing", loaded, loaded_slots, error ) && error.find( "missing" ) != std::string::npos,
           "loading an unknown preset reports its name" );

    {
        std::ofstream broken( workspace / "presets" / "envelopes" / "broken.env" );
        broken << "# comment\n--envelope pump abc add width 2 2\n";
    }
    CHECK( !EnvelopePresets::load( workspace, "broken", loaded, loaded_slots, error ) && error.find( "abc" ) != std::string::npos,
           "a non-numeric amplitude is a message, not an exit" );
    {
        std::ofstream broken( workspace / "presets" / "envelopes" / "old.env" );
        broken << "--envelope pump 10 10 30 0 plus 2 5 gauss\n";
    }
    CHECK( !EnvelopePresets::load( workspace, "old", loaded, loaded_slots, error ) && error.find( "keyword" ) != std::string::npos,
           "the old positional grammar keeps its error text" );
    {
        std::ofstream broken( workspace / "presets" / "envelopes" / "text.env" );
        broken << "hello\n";
    }
    CHECK( !EnvelopePresets::load( workspace, "text", loaded, loaded_slots, error ) && !error.empty(), "arbitrary text is rejected" );

    for ( const char* reserved : { "CON", "con", "Prn", "AUX", "nul", "COM1", "com9", "LPT1", "lpt9", "con.x", "NUL.env", "aux.txt" } )
        CHECK( !EnvelopePresets::validName( reserved, error ) && error.find( "reserved" ) != std::string::npos,
               ( std::string( "reserved device name rejected: " ) + reserved ).c_str() );
    for ( const char* ok : { "COM0", "COM10", "LPT", "console", "my con", "nulled" } )
        CHECK( EnvelopePresets::validName( ok, error ), ( std::string( "ordinary name accepted: " ) + ok ).c_str() );
    CHECK( !EnvelopePresets::validName( "name.", error ) && !EnvelopePresets::validName( "name ", error ),
           "names ending in a dot or a space are rejected" );
    CHECK( !EnvelopePresets::save( workspace, "CON", source, slots, error ), "saving under a reserved name fails" );

    CHECK( EnvelopePresets::remove( workspace, "alpha", error ), "delete succeeds" );
    CHECK( !EnvelopePresets::remove( workspace, "alpha", error ) && !error.empty(), "deleting twice reports the missing preset" );
    fs::remove_all( workspace );
}

/**
 * @brief Runs every envelope round-trip case and returns non-zero on any failed check.
 * @return [int] 0 when every check passed, 1 otherwise.
 */
int main() {
    testEveryComponentKind();
    testExpressionRoundtrip();
    testExpressionEvaluation();
    testStrictInput();
    testSharedSlots();
    testPresets();

    std::printf( "\n%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
