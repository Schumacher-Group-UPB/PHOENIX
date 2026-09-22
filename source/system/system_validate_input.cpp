#include <stdexcept>
#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/matrix_registry.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

// TODO: make sure this does the right things for every possible input.

// THROWS on invalid input rather than exit()ing. This runs inside the
// SystemParameters constructor, which the GUI now calls to validate a Launch
// runstring while a window is open — an exit() there would kill the process and
// every result it is still holding. The CLI catches it in main() and still ends
// with a non-zero exit code.
void PHOENIX::SystemParameters::validateInputs() {
    // Warnings
    if ( output_every < 2 * p.dt ) {
        PHOENIX::print::warn( "Output Interval = " + PHOENIX::CLIO::to_str( output_every ) + " is very small! This may lead to slower runtimes due to extensive caching." );
    }
    // Also: make sure Envelopes are constructed using try:catch blocks. if PHOENIX tries to read an envelope but fails, it should display a bright yellow message
    // Maybe split envelope read-in and evaluation into two parts? read in in init, evaluate in validateInputs?
    // Make sure everything that should be positive is positive
    // Give warnings if any variables appear to be too large or too small
    // Every failure is both PRINTED (unchanged console behaviour for the CLI) and
    // collected, so the thrown message carries all of them rather than only the
    // first — a GUI Launch report should list everything that is wrong at once.
    std::string reasons;
    const auto fail = [&]( const std::string& msg ) {
        PHOENIX::print::warn( msg );
        if ( !reasons.empty() ) reasons += " ";
        reasons += msg;
    };

    if ( p.N_c <= 0 or p.N_r <= 0 )
        fail( "N = " + PHOENIX::CLIO::to_str( p.N_c ) + ", " + PHOENIX::CLIO::to_str( p.N_r ) + " cannot be negative!" );

    if ( p.N_c % 2 != 0 or p.N_r % 2 )
        fail( "Input Dimensions have to be even!" );

    if ( t_max < 0 )
        fail( "t_max = " + PHOENIX::CLIO::to_str( t_max ) + " cannot be negative!" );
    if ( p.dt <= 0 )
        fail( "dt = " + PHOENIX::CLIO::to_str( p.dt ) + " cannot be negative or zero!" );
    if ( p.dt > t_max )
        fail( "dt = " + PHOENIX::CLIO::to_str( p.dt ) + " cannot be larger than t_max = " + PHOENIX::CLIO::to_str( t_max ) + "!" );
    if ( dt_max < 0 )
        fail( "dt_max = " + PHOENIX::CLIO::to_str( dt_max ) + " cannot be negative!" );
    if ( dt_min < 0 )
        fail( "dt_min = " + PHOENIX::CLIO::to_str( dt_min ) + " cannot be negative!" );
    if ( abs( p.dt > 1.1 * magic_timestep ) ) {
        PHOENIX::print::warn( "dt = " + PHOENIX::CLIO::to_str( p.dt ) + " is very large! Is this intended?" );
    }

    // C1 subplan 12/18: `--output` selects declared matrices by name, on-disk
    // name or glob plus the general keywords; `not <pattern>` excludes. An
    // unknown literal token is a clear error rather than a silently ignored
    // output (a glob is a valid pattern even when it matches nothing).
    {
        const System::SystemDocument& doc = System::activeDocument();
        for ( const System::OutputToken& token : System::parseOutputTokens( output_keys ) ) {
            const std::string& key = token.pattern;
            if ( System::isOutputKeyword( key ) ) continue;
            if ( System::isGlobPattern( key ) ) continue;
            bool known = doc.findMatrix( key ) >= 0;
            if ( !known ) {
                for ( const System::MatrixDecl& m : doc.matrices ) {
                    const std::string oname = m.output_name.empty() ? m.name : m.output_name;
                    if ( oname == key ) { known = true; break; }
                }
            }
            if ( !known )
                fail( "--output: unknown matrix or keyword '" + key + "'" );
        }
    }

    if ( !reasons.empty() )
        throw std::runtime_error( "Invalid input: " + reasons );
}