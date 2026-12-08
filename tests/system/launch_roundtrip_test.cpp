/**
 * @file launch_roundtrip_test.cpp
 * @brief Checks that the launch clauses the Setup window composes (solver keywords, per-axis boundaries,
 * `--initRandom`, output phases, fractional `--L`) survive serialise, re-parse, serialise unchanged.
 * @note Runs the built executable with `--test-runstring-roundtrip`; skipped with a notice when it is missing.
 */

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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
 * @brief Runs the round-trip hook on a runstring and captures its output.
 * @param[in] runstring [const std::string&] Space-separated arguments, passed through the shell as written.
 * @param[in] scratch [const std::filesystem::path&] Workspace directory and capture location.
 * @param[out] output [std::string&] Combined stdout and stderr.
 * @return [int] Exit status of the executable.
 */
int roundTrip( const std::string& runstring, const std::filesystem::path& scratch, std::string& output ) {
    const std::filesystem::path log = scratch / "run.log";
    const std::string cmd = "\"\"" + exePath().string() + "\" -headless --test-runstring-roundtrip --path \"" +
                            scratch.string() + "/\" " + runstring + " > \"" + log.string() + "\" 2>&1\"";
    const int code = std::system( cmd.c_str() );
    std::ifstream      in( log, std::ios::binary );
    std::ostringstream ss;
    ss << in.rdbuf();
    output = ss.str();
    return code;
}

/**
 * @brief Runs one round-trip case and checks the emitted runstring still holds the named tokens.
 * @param[in] name [const std::string&] Case name for the report.
 * @param[in] runstring [const std::string&] Runstring to serialise and re-parse.
 * @param[in] expect [const std::vector<std::string>&] Text that must appear in the serialised runstring.
 * @param[in] scratch [const std::filesystem::path&] Workspace directory.
 */
void testCase( const std::string& name, const std::string& runstring, const std::vector<std::string>& expect,
               const std::filesystem::path& scratch ) {
    std::string out;
    const int   code = roundTrip( runstring, scratch, out );
    check( code == 0 && out.find( "round trip FAIL" ) == std::string::npos, name + ": round trip is a fixed point" );
    for ( const std::string& e : expect )
        check( out.find( e ) != std::string::npos, name + ": keeps '" + e + "'" );
}

}

/**
 * @brief Runs every launch round-trip case and returns non-zero on any failed check.
 * @return [int] 0 when every check passed or the executable is missing, 1 otherwise.
 */
int main() {
    const std::filesystem::path exe = exePath();
    if ( !std::filesystem::exists( exe ) ) {
        std::printf( "NOTICE: executable '%s' not found; round-trip checks skipped\n", exe.string().c_str() );
        return 0;
    }
    const std::filesystem::path scratch = std::filesystem::temp_directory_path() / "phoenix_launch_roundtrip_test";
    std::filesystem::create_directories( scratch );

    testCase( "solver", "--solver RK4 sequential hamilton 9cell batch 32",
              { "--solver RK4 sequential batch 32 hamilton 9cell" }, scratch );
    testCase( "boundary", "--boundary absorber 0.25 dirichlet 0.5", { "--boundary absorber 0.25", "dirichlet 0.5" }, scratch );
    testCase( "neumann", "--boundary neumann 0.1 periodic", { "neumann 0.1 periodic" }, scratch );
    testCase( "initRandom", "--seed 7 --initRandom 0.1 7 perlin corr 2", { "--initRandom 0.1", "perlin corr 2" }, scratch );
    testCase( "initRandom uniform", "--initRandom 0.1 7 uniform", { "--initRandom 0.1 7 uniform" }, scratch );
    testCase( "initRandom default amplitude", "--initRandom", { "--initRandom 0.01 " }, scratch );
    {
        std::string out;
        roundTrip( "--initRandom 0.1 7", scratch, out );
        check( out.find( "uniform" ) == std::string::npos && out.find( "perlin" ) == std::string::npos,
               "initRandom default distribution: gauss is implicit and is not emitted" );
        roundTrip( "--initRandom 0.1 7 gauss", scratch, out );
        check( out.find( "--initRandom 0.1 7" ) != std::string::npos && out.find( "uniform" ) == std::string::npos,
               "initRandom gauss round-trips to the default spelling" );
    }
    testCase( "zones", "--N 128 128 --L 100 100 --zone x2 pos 0 0 width 40 40 --zone x4 pos 0 0 width 10 10",
              { "--zone x2 cells ", "--zone x4 cells " }, scratch );
    testCase( "size", "--L 10.5 20.25", { "--L 10.5 20.25" }, scratch );
    testCase( "output", "--time 100 --process output initial never --process output interval every 5ps exactly mat type txt --process output final mat",
              { "--process output initial never", "--process output interval every 5ps exactly", "--process output final" }, scratch );
    testCase( "alias", "--time 100 --output initial never --output at 5ps", { "--process output initial never", "--process output at 5ps" }, scratch );
    testCase( "channels", "--time 100 --process gui every 5ps exactly points at 10ps 50% exactly stats never",
              { "--process gui every 5ps exactly", "--process points at 10ps 50% exactly", "--process stats never" }, scratch );
    testCase( "at dumps", "--time 100 --process output psi at 5ps 12.3ps 25% exactly type npy precision 4",
              { "--process output psi at 5ps 12.3ps 25% exactly type npy precision 4" }, scratch );
    testCase( "stability", "--time 100 --process stability at 10% 20ps", { "--process stability at 10% 20ps" }, scratch );
    testCase( "snapshot", "--time 100 --process snapshot at 10ps 50% exactly", { "--process snapshot at 10ps 50% exactly" }, scratch );

    testCase( "expr leading minus", "--envelope pump 1 add expr \"-x^2\" time constant", { "expr \" -x^2\"" }, scratch );
    testCase( "expr leading minus paren", "--envelope pump 1 add expr \"-(x)\"", { "expr \" -(x)\"" }, scratch );
    testCase( "expr double minus", "--envelope pump 1 add expr \"--x\"", { "expr \" --x\"" }, scratch );
    testCase( "expr plain", "--envelope pump 4 multiply expr \"exp(-(x^2+y^2)/100)\"", { "expr \"exp(-(x^2+y^2)/100)\"" }, scratch );
    testCase( "shared slots", "--system gptetm --envelope pump_plus+pump_minus 5 add width 4 4", { "--envelope pump_plus+pump_minus 5 add" }, scratch );
    {
        std::string out;
        const int code = roundTrip( "--envelope pump 1 add expr \"-x^2\" --N 32 32", scratch, out );
        check( code == 0 && out.find( "Unknown option" ) == std::string::npos, "expr leading minus is not read as a flag next to other options" );
    }

    std::filesystem::remove_all( scratch );
    std::printf( "%d checks, %d failures\n", g_checks, g_failures );
    return g_failures == 0 ? 0 : 1;
}
