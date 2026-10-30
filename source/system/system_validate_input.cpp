#include <stdexcept>
#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/matrix_registry.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

// THROWS on invalid input rather than exit()ing. This runs inside the
// SystemParameters constructor, which the GUI calls to validate a Launch
// runstring while a window is open — an exit() there would kill the process and
// every result it is still holding. The CLI catches it in main() and still ends
// with a non-zero exit code.
void PHOENIX::SystemParameters::validateInputs() {
    // Every failure is both PRINTED (unchanged console behaviour for the CLI) and
    // collected, so the thrown message carries all of them rather than only the
    // first — a GUI Launch report should list everything that is wrong at once.
    std::string reasons;
    const auto fail = [&]( const std::string& msg ) {
        PHOENIX::print::error( msg );
        if ( !reasons.empty() ) reasons += " ";
        reasons += msg;
    };

    // Cadence validation. A ps cadence below twice the timestep is only a
    // performance warning (it caches nearly every step); `it`/`s` are always
    // well-defined. A non-positive value is an error. The global cadence and
    // every per-channel override are checked.
    const auto check_cadence = [&]( const Cadence& cad, const std::string& what ) {
        if ( !cad.enabled ) return;
        if ( cad.value <= 0 )
            fail( what + " every must be greater than 0." );
        else if ( cad.unit == CadenceUnit::Picoseconds && cad.value < 2 * p.dt )
            PHOENIX::print::warn( what + " = " + formatCadence( cad ) + " is very small! This may lead to slower runtimes due to extensive caching." );
        // A ps cadence lands only *around* the interval unless `exactly` is given.
        // Tell the user how to opt into landing on it precisely.
        if ( cad.unit == CadenceUnit::Picoseconds && !cad.exact ) {
            const bool is_output = ( std::string( what ) == "--output" );
            const std::string label = is_output ? "--output <WHAT>" : what;
            const std::string example = label + " every " + formatCadence( cad ) + " exactly";
            PHOENIX::print::warn( label + " every " + formatCadence( cad ) +
                                  " does not land exactly on the output interval; add the keyword 'exactly' (e.g. `"
                                  + example + "`) to hit every output time exactly." );
        }
    };
    check_cadence( output_schedule.global, "--output" );
    for ( int c = 0; c < kOutputChannelCount; ++c ) {
        const auto ch = static_cast<OutputChannel>( c );
        if ( output_schedule.isOverridden( ch ) )
            check_cadence( output_schedule.effective( ch ), std::string( "--output " ) + outputChannelName( ch ) );
    }
    if ( fft_cadence.enabled ) {
        if ( fft_cadence.value <= 0 )
            fail( "--fft every must be greater than 0." );
        else if ( fft_cadence.unit == CadenceUnit::Picoseconds && fft_cadence.value < 2 * p.dt )
            PHOENIX::print::warn( "FFT cadence = " + formatCadence( fft_cadence ) + " is very small! This may lead to slower runtimes." );
    }

    if ( p.N_c <= 0 or p.N_r <= 0 )
        fail( "N = " + PHOENIX::CLIO::to_str( p.N_c ) + ", " + PHOENIX::CLIO::to_str( p.N_r ) + " cannot be negative!" );

    if ( p.N_c % 2 != 0 or p.N_r % 2 )
        fail( "Input Dimensions have to be even!" );

    // `--benchmark kernels` is an isolated run mode: it never integrates, so a
    // timestep larger than the run window (or `--tmax 0`) is perfectly valid and
    // must not be rejected. Every other check still applies.
    if ( !benchmark.kernels.enabled ) {
        if ( t_max < 0 )
            fail( "t_max = " + PHOENIX::CLIO::to_str( t_max ) + " cannot be negative!" );
        if ( p.dt > t_max )
            fail( "dt = " + PHOENIX::CLIO::to_str( p.dt ) + " cannot be larger than t_max = " + PHOENIX::CLIO::to_str( t_max ) + "!" );
    }
    if ( p.dt <= 0 )
        fail( "dt = " + PHOENIX::CLIO::to_str( p.dt ) + " cannot be negative or zero!" );
    if ( dt_max < 0 )
        fail( "dt_max = " + PHOENIX::CLIO::to_str( dt_max ) + " cannot be negative!" );
    if ( dt_min < 0 )
        fail( "dt_min = " + PHOENIX::CLIO::to_str( dt_min ) + " cannot be negative!" );
    if ( abs( p.dt > 1.1 * magic_timestep ) ) {
        PHOENIX::print::warn( "dt = " + PHOENIX::CLIO::to_str( p.dt ) + " is very large! Is this intended?" );
    }

    // `--output` selects declared matrices by name, on-disk name or glob plus
    // the general keywords; `not <pattern>` excludes. An unknown literal token
    // is a clear error rather than a silently ignored output (a glob is a valid
    // pattern even when it matches nothing). Every phase rule is validated: the
    // legacy selection plus the initial/final/interval/matrices lists.
    {
        const System::SystemDocument& doc = System::activeDocument();
        const std::vector<const std::vector<std::string>*> lists = {
            &output_keys, &initialOutputKeys(), &finalOutputKeys(), &intervalOutputKeys(), &historyOutputKeys() };
        for ( const std::vector<std::string>* list : lists ) {
            for ( const System::OutputToken& token : System::parseOutputTokens( *list ) ) {
                const std::string& key = token.pattern;
                if ( System::isOutputKeyword( key ) ) continue;
                if ( System::isGlobPattern( key ) ) continue;
                bool known = doc.findMatrix( key ) >= 0;
                if ( !known ) {
                    for ( const System::MatrixDecl& m : doc.matrices ) {
                        if ( m.fileName() == key ) { known = true; break; }
                    }
                }
                if ( !known )
                    fail( "--output: unknown matrix or keyword '" + key + "'" );
            }
        }
        // A batch name becomes one path component under matrices/.
        if ( !output_plan.batch.empty() &&
             ( output_plan.batch == "." || output_plan.batch == ".." ||
               output_plan.batch.find( '/' ) != std::string::npos ||
               output_plan.batch.find( '\\' ) != std::string::npos ) )
            fail( "--output matrices batch '" + output_plan.batch + "' must be a single path component" );
    }

    // `compute cached` on an envelope that moves is an INCOMPATIBLE setting
    // combination: motion dominates the compute type. Normalise the raw field to
    // `device` here, the single choke point reached by the CLI, a runstring
    // rebuild and a project import (all construct SystemParameters), and warn
    // once per offending slot. The GUI edit path normalises its own write-back.
    for ( const System::EnvelopeSlot& slot : envelope_registry.slots() ) {
        if ( slot.envelope )
            slot.envelope->normalizeComputeMode( slot.name, /*warn=*/true );
    }

    if ( !reasons.empty() )
        throw std::runtime_error( "Invalid input: " + reasons );
}