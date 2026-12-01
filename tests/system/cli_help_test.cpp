/**
 * @file cli_help_test.cpp
 * @brief Keeps the command-line help correct: every registry example must parse, unknown flags
 * are rejected, and the Markdown and JSON exports are well formed.
 * @note The checks that run the built executable are skipped with a notice when it is missing.
 */

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "misc/commandline_io.hpp"
#include "system/cli_clause_helpers.hpp"
#include "system/definition/active_system.hpp"
#include "system/parameter_registry.hpp"

#ifndef PHOENIX_TEST_EXE
    #define PHOENIX_TEST_EXE "PHOENIX_GUI"
#endif

namespace {

int g_failures = 0; ///< Number of failed checks.
int g_checks   = 0; ///< Number of checks run.

/**
 * @brief Records one check.
 * @param[in] ok [bool] Condition that must hold.
 * @param[in] what [const std::string&] Description printed on failure.
 */
void check( bool ok, const std::string& what ) {
    ++g_checks;
    if ( ok ) return;
    ++g_failures;
    std::printf( "FAIL: %s\n", what.c_str() );
}

/**
 * @brief Path of the executable under test.
 * @return [std::filesystem::path] `PHOENIX_TEST_EXE` from the environment, else the build's executable (with `.exe` on Windows).
 */
std::filesystem::path exePath() {
    if ( const char* env = std::getenv( "PHOENIX_TEST_EXE" ) ) return env;
    std::filesystem::path p = PHOENIX_TEST_EXE;
    if ( !std::filesystem::exists( p ) && std::filesystem::exists( p.string() + ".exe" ) ) p = p.string() + ".exe";
    return p;
}

/**
 * @brief Result of one run of the executable.
 */
struct RunResult {
    int         code = -1; ///< Exit status.
    std::string output;    ///< Combined stdout and stderr.
};

/**
 * @brief Runs the executable with the given tokens and captures its output.
 * @param[in] tokens [const std::vector<std::string>&] Arguments, each passed as one quoted word.
 * @param[in] scratch [const std::filesystem::path&] Directory for the capture file.
 * @return [RunResult] Exit status and output.
 */
RunResult run( const std::vector<std::string>& tokens, const std::filesystem::path& scratch ) {
    const std::filesystem::path log = scratch / "run.log";
    std::string cmd = "\"\"" + exePath().string() + "\"";
    for ( const std::string& t : tokens ) cmd += " \"" + t + "\"";
    cmd += " > \"" + log.string() + "\" 2>&1\"";
    RunResult r;
    r.code = std::system( cmd.c_str() );
    std::ifstream in( log, std::ios::binary );
    std::ostringstream ss;
    ss << in.rdbuf();
    r.output = ss.str();
    return r;
}

/**
 * @brief Splits text into lines.
 * @param[in] text [const std::string&] Text to split.
 * @return [std::vector<std::string>] Lines without terminators.
 */
std::vector<std::string> lines( const std::string& text ) {
    std::vector<std::string> out;
    std::istringstream iss( text );
    std::string line;
    while ( std::getline( iss, line ) ) {
        if ( !line.empty() && line.back() == '\r' ) line.pop_back();
        out.push_back( line );
    }
    return out;
}

/**
 * @brief Turns an example line into argv tokens, or nothing when it is not a runnable command line.
 * A trailing parenthetical comment is dropped. Lines that start with something other than a flag, or
 * that name an input file the test cannot supply, are skipped.
 * @param[in] example [std::string] One line of a descriptor's examples.
 * @return [std::vector<std::string>] Tokens, empty when the line is skipped.
 */
std::vector<std::string> exampleTokens( std::string example ) {
    const std::size_t paren = example.find( " (" );
    if ( paren != std::string::npos && example.back() == ')' ) example.erase( paren );
    if ( example.empty() || example[0] != '-' ) return {};
    std::vector<std::string> tokens = PHOENIX::CLIO::tokenizeConfigLine( example );
    for ( const std::string& t : tokens ) {
        for ( const char* ext : { ".txt", ".json", ".phoenix", ".system", ".npy", ".log" } ) {
            const std::string e = ext;
            if ( t.size() > e.size() && t.compare( t.size() - e.size(), e.size(), e ) == 0 ) return {};
        }
        if ( t.find( "path/to" ) != std::string::npos ) return {};
    }
    return tokens;
}

/**
 * @brief Converts tokens to the mutable argv form the CLI helpers take.
 * @param[in,out] tokens [std::vector<std::string>&] Tokens; program name is prepended.
 * @return [std::vector<char*>] argv pointing into @p tokens.
 */
std::vector<char*> asArgv( std::vector<std::string>& tokens ) {
    tokens.insert( tokens.begin(), "phoenix" );
    std::vector<char*> argv;
    for ( auto& t : tokens ) argv.push_back( t.data() );
    return argv;
}

/**
 * @brief True when rejectUnknownFlags throws for the given tokens.
 * @param[in] tokens [std::vector<std::string>] Tokens, program name excluded.
 * @return [bool] true when a UsageError is thrown.
 */
bool rejects( std::vector<std::string> tokens ) {
    std::vector<char*> argv = asArgv( tokens );
    try {
        PHOENIX::cli::rejectUnknownFlags( (int)argv.size(), argv.data() );
    } catch ( const PHOENIX::UsageError& ) {
        return true;
    }
    return false;
}

/**
 * @brief Static checks of the unknown-flag pass.
 */
void testUnknownFlags() {
    PHOENIX::System::selectActiveSystem( "gpscalar" );
    check( rejects( { "--bogus", "3" } ), "unknown flag is rejected" );
    check( rejects( { "--tend", "5" } ), "--tend is rejected" );
    check( !rejects( { "--time", "5", "-start", "-headless", "-bake", "-norender", "-h", "-hv", "-mk" } ), "known flags pass" );
    check( !rejects( { "--system", "gptetm", "gamma_c", "0.1", "--envelope", "pump_plus", "1", "add", "pos", "-30", "0" } ),
           "negative numbers and system parameters are values, not flags" );
    check( !rejects( { "--test-backend-migration", "--test-runstring-roundtrip", "--tmax", "5", "--outputPath", "x" } ),
           "hidden flags and aliases pass" );

    std::vector<std::string> tokens = { "--tend", "5" };
    std::vector<char*> argv = asArgv( tokens );
    try {
        PHOENIX::cli::rejectUnknownFlags( (int)argv.size(), argv.data() );
    } catch ( const PHOENIX::UsageError& e ) {
        check( std::string( e.what() ).find( "--time" ) != std::string::npos, "--tend suggests --time" );
    }
    check( PHOENIX::cli::closestMatch( "sovler", { "solver", "output" } ) == "solver", "closestMatch finds a transposition" );
}

/**
 * @brief Static quality checks of the descriptor table.
 */
void testDescriptorQuality() {
    const char* banned[] = { "historical", "used to claim", "Since this release", "timeline_recorder" };
    for ( const auto& d : PHOENIX::ParameterRegistry::generalParameters() ) {
        const std::string key = d.cli_key ? d.cli_key : "";
        check( key.rfind( "--[", 0 ) != 0, "no pseudo entry " + key );
        if ( !d.cli_arg ) continue;
        check( d.tooltip != nullptr, "tooltip present for " + key );
        for ( const char* phrase : banned ) {
            check( !( d.details && std::string( d.details ).find( phrase ) != std::string::npos ), key + " details avoid '" + phrase + "'" );
            check( !( d.tooltip && std::string( d.tooltip ).find( phrase ) != std::string::npos ), key + " tooltip avoids '" + phrase + "'" );
        }
    }
}

/**
 * @brief Static part of the example check: every example line uses only known flags.
 */
void testExamplesStatic() {
    PHOENIX::System::selectActiveSystem( "gpscalar" );
    for ( const auto& d : PHOENIX::ParameterRegistry::generalParameters() ) {
        if ( !d.cli_arg || !d.examples ) continue;
        std::istringstream iss( d.examples );
        std::string line;
        while ( std::getline( iss, line ) ) {
            std::vector<std::string> tokens = exampleTokens( line );
            if ( tokens.empty() ) continue;
            check( !rejects( tokens ), std::string( d.cli_key ) + " example uses an unknown flag: " + line );
        }
    }
}

/**
 * @brief Runs every example, and the QUICK START, through the executable's parser.
 * @param[in] scratch [const std::filesystem::path&] Scratch directory for outputs.
 */
void testExamplesParse( const std::filesystem::path& scratch ) {
    const std::vector<std::string> base = { "-headless", "--test-parse-only", "--N", "32", "32", "--L", "20", "20", "--time", "100" };
    const std::vector<std::string> tail = { "--path", ( scratch / "out" ).string() };
    int ran = 0;
    const auto runOne = [&]( const std::string& label, const std::vector<std::string>& tokens ) {
        std::vector<std::string> args = base;
        args.insert( args.end(), tokens.begin(), tokens.end() );
        args.insert( args.end(), tail.begin(), tail.end() );
        const RunResult r = run( args, scratch );
        ++ran;
        check( r.code == 0, label + " (exit " + std::to_string( r.code ) + ")\n" + r.output.substr( r.output.size() > 600 ? r.output.size() - 600 : 0 ) );
    };

    for ( const auto& d : PHOENIX::ParameterRegistry::generalParameters() ) {
        if ( !d.cli_arg || !d.examples ) continue;
        std::istringstream iss( d.examples );
        std::string line;
        while ( std::getline( iss, line ) ) {
            const std::vector<std::string> tokens = exampleTokens( line );
            if ( !tokens.empty() ) runOne( std::string( d.cli_key ) + " example: " + line, tokens );
        }
    }
    runOne( "QUICK START", PHOENIX::CLIO::tokenizeRunstring( PHOENIX::kQuickStartRunstring ) );
    std::printf( "ran %d example runs\n", ran );
}

/**
 * @brief Checks the CLI/GUI parity clauses: they parse, survive the runstring round trip and reject malformed input.
 * @param[in] scratch [const std::filesystem::path&] Scratch directory for outputs.
 */
void testParityClauses( const std::filesystem::path& scratch ) {
    const std::vector<std::string> base = { "-headless", "--N", "32", "32", "--L", "20", "20", "--time", "100",
                                            "--path", ( scratch / "out" ).string() };
    const auto exitOf = [&]( const std::vector<std::string>& tokens, const char* mode ) {
        std::vector<std::string> args = base;
        args.push_back( mode );
        args.insert( args.end(), tokens.begin(), tokens.end() );
        return run( args, scratch );
    };
    const std::vector<std::vector<std::string>> accepted = {
        { "--trackPoint", "psi", "4", "4", "tagname w", "fft", "win", "hann", "autotrack", "off", "band", "0.5", "2", "spacing" },
        { "--trackPoint", "psi", "4", "4", "tagname g", "win", "gauss", "sigma", "0.3", "power", "2" },
        { "--trackCut", "psi", "x", "4", "tagname c", "track" },
        { "--trackMode", "psi", "reference", "initial", "tagname m" },
        { "--trackMode", "psi", "reference", "envelope", "psi_initial", "tagname e" },
        { "--trackMode", "psi", "reference", "file", "ref.txt", "tagname f" },
        { "--output", "at", "40ps", "--output", "at", "80ps" },
        { "--process", "stability", "at", "5%", "10%", "50%", "100%" },
        { "--process", "gui", "every", "5ps", "exactly", "points", "every", "1ps", "stats", "at", "10ps", "20ps", "exactly" },
        { "--process", "points", "every", "1ps", "at", "50%", "90ps", "5fs" },
        { "--process", "cuts", "never" },
        { "--process", "stability", "every", "5ps", "exactly" },
        { "--process", "snapshot", "at", "10ps", "50%" },
        { "--process", "output", "psi", "at", "5ps", "12.3ps", "50%" },
        { "--output", "psi", "at", "5ps", "at", "10ps", "exactly", "type", "npy" },
        { "--process", "output", "at", "never" },
        { "--process", "output", "all", "every", "5ps", "--process", "output", "not", "*" },
    };
    for ( const auto& clause : accepted ) {
        std::vector<std::string> tokens;
        for ( const std::string& c : clause ) {
            std::istringstream iss( c );
            std::string w;
            while ( iss >> w ) tokens.push_back( w );
        }
        const RunResult parsed = exitOf( tokens, "--test-parse-only" );
        check( parsed.code == 0, "parity clause parses: " + tokens[0] + " " + ( tokens.size() > 4 ? tokens[4] : std::string() ) );
        const RunResult round = exitOf( tokens, "--test-runstring-roundtrip" );
        check( round.code == 0, "parity clause survives the runstring round trip: " + tokens[0] );
    }
    check( exitOf( { "--compare", "only_one.txt" }, "--test-parse-only" ).code != 0, "--compare with one file is rejected" );
    check( exitOf( { "--compare", "a.txt", "b.txt", "delta", "bogus" }, "--test-parse-only" ).code != 0, "--compare rejects an unknown delta kind" );
    check( exitOf( { "--compare", "a.txt", "b.txt", "delta", "phase", "normalize", "out", "x" }, "--test-parse-only" ).code == 0, "--compare full clause parses" );
    const RunResult valid = exitOf( {}, "--validate" );
    check( valid.code == 0 && valid.output.find( "--N 32 32" ) != std::string::npos, "--validate prints the canonical run string and exits 0" );
    check( exitOf( { "--solver", "RK4", "subgrid", "5", "5" }, "--validate" ).code == 2, "--validate exits 2 when a launch check fails" );
    check( exitOf( { "--time", "-3" }, "--validate" ).code == 2, "--validate exits 2 on a rejected configuration" );
    check( exitOf( { "--output", "at" }, "--test-parse-only" ).code != 0, "--output at needs a time" );
    const std::vector<std::vector<std::string>> rejected = {
        { "--output", "gui", "every", "5ps" },
        { "--output", "stats", "never" },
        { "--output", "psi", "points", "every", "1ps" },
        { "--process", "stats", "at", "10it" },
        { "--process", "stats", "at", "10walltime" },
        { "--process", "stats", "at", "120%" },
        { "--process", "stats", "at", "-5ps" },
        { "--process", "stats", "at" },
        { "--process", "stats", "exactly" },
        { "--process", "bogus", "every", "5ps" },
        { "--process", "every", "5ps" },
        { "--process", "output", "psi", "at", "5ps", "every", "1ps" },
        { "--process", "output", "initial", "at", "5ps" },
    };
    for ( const auto& clause : rejected ) {
        std::string joined;
        for ( const std::string& c : clause ) joined += c + " ";
        check( exitOf( clause, "--test-parse-only" ).code != 0, "rejected: " + joined );
    }
    const RunResult hint = exitOf( { "--output", "gui", "every", "5ps" }, "--test-parse-only" );
    check( hint.output.find( "--process gui every 5ps" ) != std::string::npos, "a channel keyword in --output hints at the --process form" );
    const RunResult unit_hint = exitOf( { "--process", "stats", "at", "10it" }, "--test-parse-only" );
    check( unit_hint.output.find( "simulation times" ) != std::string::npos, "an `at` list names the units it accepts" );
    const RunResult round = exitOf( { "--process", "stats", "every", "5ps", "at", "10%", "20ps", "exactly", "--process", "output", "psi", "at", "5ps" }, "--validate" );
    check( round.output.find( "--process stats every 5ps at 10% 20ps exactly" ) != std::string::npos, "the canonical runstring spells a channel clause with --process" );
    check( round.output.find( "--process output psi at 5ps" ) != std::string::npos, "the canonical runstring spells file output with --process output" );
    check( round.output.find( "--output" ) == std::string::npos, "the canonical runstring never emits --output" );
}

/**
 * @brief Checks that all rows of every Markdown table have the same field count.
 * @param[in] label [const std::string&] Name of the export, for messages.
 * @param[in] md [const std::string&] Markdown text.
 */
void checkMarkdownTables( const std::string& label, const std::string& md ) {
    std::size_t expected = 0;
    int rows = 0;
    for ( const std::string& line : lines( md ) ) {
        if ( line.empty() || line[0] != '|' ) { expected = 0; continue; }
        const std::size_t fields = (std::size_t)std::count( line.begin(), line.end(), '|' );
        if ( expected == 0 ) expected = fields;
        ++rows;
        check( fields == expected, label + ": uniform field count in row: " + line.substr( 0, 80 ) );
    }
    check( rows > 20, label + ": has table rows" );
}

/**
 * @brief Checks the executable's help exports, flag rejection and no-match behaviour.
 * @param[in] scratch [const std::filesystem::path&] Scratch directory for captures.
 */
void testHelpExports( const std::filesystem::path& scratch ) {
    const RunResult md  = run( { "-headless", "--help", "markdown" }, scratch );
    check( md.code == 0, "--help markdown exits 0" );
    checkMarkdownTables( "markdown", md.output );
    const RunResult vmd = run( { "-headless", "--help", "verbose", "markdown" }, scratch );
    check( vmd.code == 0, "--help verbose markdown exits 0" );
    checkMarkdownTables( "verbose markdown", vmd.output );
    check( vmd.output.size() > md.output.size(), "verbose markdown adds option sections" );

    const RunResult js = run( { "-headless", "--help", "json" }, scratch );
    check( js.code == 0, "--help json exits 0" );
    try {
        const nlohmann::json j = nlohmann::json::parse( js.output );
        check( j.contains( "parameters" ) && j["parameters"].size() > 30, "json lists the parameters" );
        for ( const auto& p : j["parameters"] )
            for ( const char* key : { "details", "examples", "sub_rows", "unit", "range", "choices", "aliases", "default", "default_value" } )
                check( p.contains( key ), p.value( "key", "?" ) + " json has " + key );
    } catch ( const std::exception& e ) {
        check( false, std::string( "--help json parses: " ) + e.what() );
    }

    const RunResult bogus = run( { "-headless", "--bogus", "3" }, scratch );
    check( bogus.code == 2, "--bogus exits 2" );
    const RunResult tend = run( { "-headless", "--tend", "5" }, scratch );
    check( tend.code == 2 && tend.output.find( "--time" ) != std::string::npos, "--tend exits 2 and suggests --time" );

    const RunResult nomatch = run( { "-headless", "--help", "bogusxyz" }, scratch );
    check( nomatch.output.find( "Paderborn" ) == std::string::npos, "no-match help prints no banner" );
    check( nomatch.output.find( "compute devices" ) == std::string::npos, "no-match help prints no device list" );

    const RunResult text = run( { "-headless", "--help" }, scratch );
    check( text.code == 0 && text.output.find( "QUICK START" ) != std::string::npos, "text help has QUICK START" );
    for ( const std::string& line : lines( text.output ) )
        if ( line.rfind( "   | ", 0 ) == 0 ) { check( false, "text help line has a log prefix: " + line ); break; }
}

}

/**
 * @brief Runs every check.
 * @return [int] 0 when all passed, 1 otherwise.
 */
int main() {
    testUnknownFlags();
    PHOENIX::System::selectActiveSystem( "gpscalar" );
    testDescriptorQuality();
    testExamplesStatic();

    const std::filesystem::path exe = exePath();
    if ( std::filesystem::exists( exe ) ) {
        const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "phoenix_cli_help_test";
        std::filesystem::create_directories( scratch );
        testExamplesParse( scratch );
        testParityClauses( scratch );
        testHelpExports( scratch );
        std::filesystem::remove_all( scratch );
    } else {
        std::printf( "NOTICE: executable '%s' not found; example parse and export checks skipped\n", exe.string().c_str() );
    }

    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
