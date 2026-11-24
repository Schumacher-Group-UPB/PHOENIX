/**
 * @file system_validate_input.cpp
 * @brief Validates the parsed run inputs and normalises incompatible settings.
 */

#include <stdexcept>
#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/matrix_registry.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

void PHOENIX::SystemParameters::validateInputs() {
    std::string reasons;
    const auto fail = [&]( const std::string& msg ) {
        if ( !reasons.empty() ) reasons += " ";
        reasons += msg;
    };

    const auto check_cadence = [&]( const Cadence& cad, const std::string& what ) {
        if ( !cad.enabled ) return;
        if ( cad.value <= 0 )
            fail( what + " every must be greater than 0." );
        else if ( cad.unit == CadenceUnit::Picoseconds && cad.value < 2 * p.dt )
            PHOENIX::print::warn( what + " = " + formatCadence( cad ) + " is very small! This may lead to slower runtimes due to extensive caching." );
        if ( cad.unit == CadenceUnit::Picoseconds && !cad.exact ) {
            const bool is_output = ( std::string( what ) == "--output" );
            const std::string label = what;
            const std::string example = label + ( is_output ? " all" : "" ) + " every " + formatCadence( cad ) + " exactly";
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

    if ( !benchmark.kernels.enabled ) {
        if ( t_max < 0 )
            fail( "t_max = " + PHOENIX::CLIO::to_str( t_max ) + " cannot be negative!" );
        if ( p.dt > t_max )
            fail( "The end time t_max = " + PHOENIX::CLIO::to_str( t_max ) + " is smaller than the timestep dt = " + PHOENIX::CLIO::to_str( p.dt )
                  + ". Give a longer `--time <END>` or a smaller step with `--time <END> step <DT>` (or a finer grid)." );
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

    for ( const Type::real at : output_at_times )
        if ( at > t_max )
            PHOENIX::print::warn( "--output at " + PHOENIX::CLIO::to_str( at ) + " is beyond the end time " +
                                  PHOENIX::CLIO::to_str( t_max ) + " ps; that dump will not be written." );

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
        if ( !output_plan.batch.empty() &&
             ( output_plan.batch == "." || output_plan.batch == ".." ||
               output_plan.batch.find( '/' ) != std::string::npos ||
               output_plan.batch.find( '\\' ) != std::string::npos ) )
            fail( "--output matrices batch '" + output_plan.batch + "' must be a single path component" );
    }

    {
        const System::SystemDocument& doc = System::activeDocument();
        const auto checkTracked = [&]( const char* flag, const std::string& matrix ) {
            if ( doc.findMatrix( matrix ) >= 0 ) return;
            std::string valid;
            for ( const System::MatrixDecl& m : doc.matrices ) {
                const bool scratch = m.role == System::MatrixRole::Auxiliary || m.name.ends_with( "_amp" ) || m.name.ends_with( "_amp_next" );
                if ( !scratch ) valid += ( valid.empty() ? "" : ", " ) + m.name;
            }
            fail( std::string( flag ) + ": unknown matrix '" + matrix + "' for system '" + doc.name + "' (valid: " + valid + ")" );
        };
        for ( const auto& t : analysis_point_tracks )    checkTracked( "--trackPoint", t.matrix );
        for ( const auto& t : analysis_point_tracks ) {
            if ( t.col < 0 || t.col >= p.N_c || t.row < 0 || t.row >= p.N_r )
                fail( "--trackPoint " + t.matrix + ": pixel (" + PHOENIX::CLIO::to_str( t.col ) + ", " + PHOENIX::CLIO::to_str( t.row ) +
                      ") is outside the grid; valid columns are 0.." + PHOENIX::CLIO::to_str( p.N_c - 1 ) +
                      ", rows 0.." + PHOENIX::CLIO::to_str( p.N_r - 1 ) + " (grid indices, not micrometres)." );
        }
        for ( const auto& t : analysis_cut_tracks ) {
            const int extent = ( t.slice_axis == 0 ) ? p.N_c : p.N_r;
            if ( t.slice_index < 0 || t.slice_index >= extent )
                fail( "--trackCut " + t.matrix + " " + ( t.slice_axis == 0 ? "x " : "y " ) + PHOENIX::CLIO::to_str( t.slice_index ) +
                      ": index is outside the grid; valid " + ( t.slice_axis == 0 ? "columns are 0.." : "rows are 0.." ) +
                      PHOENIX::CLIO::to_str( extent - 1 ) + " (grid index, not micrometres)." );
        }
        for ( const auto& t : analysis_cut_tracks )      checkTracked( "--trackCut", t.matrix );
        for ( const auto& t : analysis_matrix_stats )    checkTracked( "--matrixStats", t.matrix );
        for ( const auto& t : analysis_topology_tracks ) checkTracked( "--trackTopology", t.matrix );
        for ( const auto& t : analysis_mode_tracks )     checkTracked( "--trackMode", t.matrix );
    }

    for ( const System::EnvelopeSlot& slot : envelope_registry.slots() ) {
        if ( slot.envelope )
            slot.envelope->normalizeComputeMode( slot.name, true );
    }

    if ( !reasons.empty() )
        throw std::runtime_error( "Invalid input: " + reasons );
}
