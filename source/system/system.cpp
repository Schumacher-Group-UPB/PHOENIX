/**
 * @file system.cpp
 * @brief Startup sequencing, grid layout and state reset for SystemParameters.
 */

#include <memory>
#include <algorithm>
#include <cmath>
#include <ranges>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "system/system_parameters.hpp"
#include "system/definition/matrix_registry.hpp"
#include "system/filehandler.hpp"
#include "system/device_query.hpp"
#include "solver/subgrid_geometry.hpp"
#include "backend/backend.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "system/envelope.hpp"
#include "system/envelope_runstring.hpp"
#include "system/cli_clause_helpers.hpp"
#include "system/cli_clause_helpers.hpp"
#include "omp.h"

PHOENIX::SystemParameters::SystemParameters() {
    backend = BackendRegistry::defaultBackend().name;

    p.L_x = 100.; ///< mum
    p.L_y = 100.; ///< mum

    p.N_c = 400;
    p.N_r = 400;
    p.subgrids_columns = 0;
    p.subgrids_rows = 0;
    t_max = 1000;
    iteration = 0;
    p.t = 1000;
    p.dt = 0.0;
    output_schedule.global = { 0.5, CadenceUnit::Seconds, true };
    dt_max = 3;
    dt_min = 0.0001;
    tolerance = 1E-4;
    do_overwrite_dt = true;

    fft_cadence = { 1.0, CadenceUnit::Iterations, false };

    block_size = 256;
    omp_max_threads = omp_get_max_threads();

    iterator = "RK4";

    output_keys = { "mat", "scalar" };
    output_disabled = false;

    randomly_initialize_system = false;
    random_system_amplitude = kDefaultInitRandomAmplitude;
}

bool PHOENIX::SystemParameters::scalarOutputSelected() const {
    if ( output_disabled ) return false;
    if ( !output_schedule.effective( OutputChannel::Stats ).enabled ) return false;
    return System::selectionSelects( output_keys, { "scalar", "max", "all" } );
}

/**
 * @brief Suggests the (columns, rows) subgrid count for a grid.
 * `total/side + 1` rather than a rounded divide, so a side of 750 reproduces the
 * earlier 750-cell heuristic exactly. A non-dividing divisor then walks up to the
 * next exact divisor, stopping at @p max_per_axis, and falls back to 1, because a
 * non-dividing layout would be silently truncated by deriveSubgridGeometry. The cap
 * bounds only that upward walk: an initial estimate above it that already divides
 * the extent is kept.
 * @param[in] total_rows [size_t] Grid height in cells.
 * @param[in] total_cols [size_t] Grid width in cells.
 * @param[in] target_cells [size_t] Desired cells per subgrid; 0 selects 750 x 750.
 * @param[in] max_per_axis [size_t] Upper bound of the divisor search along either axis; 0 selects 5.
 * @return [std::tuple<size_t, size_t>] Subgrid counts as (columns, rows); each divides the grid extent exactly, or is 1.
 */
std::tuple<size_t, size_t> find_auto_subgridsize( size_t total_rows, size_t total_cols,
                                                  size_t target_cells, size_t max_per_axis ) {
    if ( target_cells == 0 ) target_cells = 750u * 750u;
    if ( max_per_axis == 0 ) max_per_axis = 5;
    const size_t side = std::max<size_t>( 1, size_t( std::sqrt( double( target_cells ) ) ) );

    size_t row_divisor = std::max<size_t>( 1, total_rows / side + 1 );
    size_t col_divisor = std::max<size_t>( 1, total_cols / side + 1 );

    while ( total_rows % row_divisor != 0 && row_divisor < max_per_axis ) row_divisor++;
    while ( total_cols % col_divisor != 0 && col_divisor < max_per_axis ) col_divisor++;
    if ( total_rows % row_divisor != 0 ) row_divisor = 1;
    if ( total_cols % col_divisor != 0 ) col_divisor = 1;

    return { col_divisor, row_divisor };
}

void PHOENIX::SystemParameters::calculateAuto() {
    p.dx = p.L_x / ( p.N_c - 1 );
    p.dy = p.L_y / ( p.N_r - 1 );
    p.dV = p.dx * p.dy;
    p.one_over_dx2 = Type::real( 1.0 ) / ( p.dx * p.dx );
    p.one_over_dy2 = Type::real( 1.0 ) / ( p.dy * p.dy );
    p.m2_over_dx2_p_dy2 = Type::real( -2.0 ) * ( p.one_over_dx2 + p.one_over_dy2 );
    p.N2 = p.N_c * p.N_r;

    const BackendCapabilities* backend_caps = BackendRegistry::find( backend );
    const size_t subgrid_target_cells = backend_caps ? backend_caps->subgrid_target_cells : ( 750u * 750u );
    const size_t subgrid_max_per_axis = backend_caps ? backend_caps->subgrid_max_per_axis : 5;
    auto [suggested_subgrids_columns, suggested_subgrids_rows] =
        find_auto_subgridsize( p.N_r, p.N_c, subgrid_target_cells, subgrid_max_per_axis );
    if ( p.subgrids_rows == 0 ) {
        p.subgrids_rows = suggested_subgrids_rows;
    }
    if ( p.subgrids_columns == 0 ) {
        p.subgrids_columns = suggested_subgrids_columns;
    }

    if ( iterator == "SSFM" && ( p.subgrids_columns != 1 || p.subgrids_rows != 1 ) ) {
        PHOENIX::print::warn( "SSFM is a global spectral method and does not support subgridding; forcing a 1x1 subgrid layout." );
        p.subgrids_columns = 1;
        p.subgrids_rows = 1;
    }

    if ( !zones.empty() && !subgrids_explicit ) {
        p.subgrids_columns = 1;
        p.subgrids_rows = 1;
    }

    if ( execution_mode == ExecutionMode::Fused || execution_mode == ExecutionMode::Auto ) {
        if ( subgrids_explicit ) {
            if ( p.subgrids_columns != 1 || p.subgrids_rows != 1 )
                PHOENIX::print::warn( "Fused/auto execution tiles the matrix internally; an explicit " +
                                      std::to_string( p.subgrids_columns ) + "x" + std::to_string( p.subgrids_rows ) +
                                      " subgrid layout is redundant halo work and is unlikely to improve performance." );
        } else {
            p.subgrids_columns = 1;
            p.subgrids_rows = 1;
        }
    }

    const std::string subgrid_err = subgridLayoutError( p );
    if ( !subgrid_err.empty() )
        throw std::runtime_error( "Invalid subgrid layout: " + subgrid_err );

    PHOENIX::print::debug( "Auto layout: N2=" + std::to_string( p.N2 )
                         + "  subgrids=" + std::to_string( p.subgrids_columns ) + "x" + std::to_string( p.subgrids_rows )
                         + "  dx=" + PHOENIX::CLIO::to_str( p.dx ) + "  dy=" + PHOENIX::CLIO::to_str( p.dy ) );

}

void PHOENIX::SystemParameters::resolveTimestep() {
    const auto it = system_values.find( "dt_default" );
    const Type::real* declared = it != system_values.end() ? std::get_if<Type::real>( &it->second ) : nullptr;
    magic_timestep = declared ? *declared : 0.5 * p.dx * p.dy;
    if ( do_overwrite_dt ) {
        PHOENIX::print::info( "Set dt to magic time step: " + std::to_string( magic_timestep ) );
        p.dt = magic_timestep;
    }
    base_dt = p.dt;
}

std::optional<PHOENIX::Type::real> PHOENIX::SystemParameters::kineticOmegaMax() const {
    const auto lookup = [this]( const char* name ) -> std::optional<Type::real> {
        const auto it = system_values.find( name );
        const Type::real* v = it != system_values.end() ? std::get_if<Type::real>( &it->second ) : nullptr;
        if ( !v || !std::isfinite( *v ) || *v == Type::real( 0 ) ) return std::nullopt;
        return *v;
    };
    const std::optional<Type::real> prefactor = lookup( "m_eff_scaled" );
    const std::optional<Type::real> inv_h_bar = lookup( "one_over_h_bar_s" );
    if ( !prefactor || !inv_h_bar || p.dx <= 0 || p.dy <= 0 ) return std::nullopt;
    const Type::real stencil_factor = hamilton_stencil == "9cell4th" ? Type::real( 4.0 / 3.0 ) : Type::real( 1 );
    return std::abs( *prefactor ) * std::abs( *inv_h_bar ) * 4 * ( 1 / ( p.dx * p.dx ) + 1 / ( p.dy * p.dy ) ) * stencil_factor;
}

PHOENIX::SystemParameters::SystemParameters( int argc, char** argv ) : SystemParameters() {
    PHOENIX::parseCliPolicy( argc, argv, cli );
    PHOENIX::print::configure( cli );

    resolveActiveSystem( argc, argv );

    buildUnitSystem();

    const int help_idx  = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-h", "--help" }, argc, argv );
    const int vhelp_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-hv", "--helpVerbose" }, argc, argv );
    const int mk_idx    = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-mk", "--markdown" }, argc, argv );
    if ( help_idx != -1 || vhelp_idx != -1 || mk_idx != -1 ) {
        HelpOptions options;
        options.verbose  = vhelp_idx != -1;
        options.markdown = mk_idx != -1;

        const int base = help_idx != -1 ? help_idx : ( vhelp_idx != -1 ? vhelp_idx : mk_idx );
        const int end  = PHOENIX::CLIO::keywordBlockEnd( argc, argv, base + 1 );
        for ( int i = base + 1; i < end; ++i ) {
            const std::string token = argv[i];
            std::size_t start = 0;
            for ( std::size_t c = 0; c <= token.size(); ++c ) {
                if ( c == token.size() || token[c] == ',' ) {
                    if ( c > start ) {
                        const std::string part = token.substr( start, c - start );
                        if ( part == "verbose" )       options.verbose = true;
                        else if ( part == "markdown" ) options.markdown = true;
                        else if ( part == "json" )     options.json = true;
                        else                           options.filters.push_back( part );
                    }
                    start = c + 1;
                }
            }
        }
        if ( options.markdown && options.json ) {
            PHOENIX::print::error( "--help: choose either `markdown` or `json`, not both.", PHOENIX::print::Style::ColorText );
            exit( 2 );
        }

        {
            CliConfig quiet_cli = cli;
            quiet_cli.loglevel = CliConfig::LogLevel::Error;
            quiet_cli.progress = CliConfig::Progress::Off;
            PHOENIX::print::configure( quiet_cli );
        }
        calculateAuto();
        evaluateDerivedFormulas();
        resolveTimestep();
        {
            CliConfig help_cli = cli;
            help_cli.loglevel = CliConfig::LogLevel::Trace;
            if ( options.json || options.markdown ) help_cli.progress = CliConfig::Progress::Off;
            PHOENIX::print::configure( help_cli );
        }
        printHelp( options );
        exit( 0 );
    }

    if ( PHOENIX::CLIO::findInArgv( "--list-devices", argc, argv ) != -1 ) {
        std::cout.flush();
        exit( PHOENIX::DeviceQuery::listDevices( argc, argv ) );
    }
    if ( PHOENIX::CLIO::findInArgv( "--capabilities-json", argc, argv ) != -1 ) {
        std::cout.flush();
        exit( PHOENIX::DeviceQuery::capabilitiesJson( argc, argv ) );
    }

    cli::rejectUnknownFlags( argc, argv );

    print::info( "---------------------------- Inputting System Parameters --------------------------", print::Style::Bold );

    init( argc, argv );

    calculateAuto();

    evaluateDerivedFormulas();
    derived_formulas_ready_ = true;

    resolveTimestep();

    evaluateSystemGuards();

    buildDtScheduleFromEnvelopes();

    validateInputs();

    filehandler.init( argc, argv );
    filehandler.resolveDefaultFiletype( do_output_history_matrix || output_cadence_explicit );

    initial_kernel_parameters = kernel_parameters;
    initial_system_values_ = system_values;

    for ( const System::EnvelopeSlot& s : envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        initial_envelopes_[s.name] = EnvelopeText::clause( *s.envelope, { s.name } );
    }
}

void PHOENIX::SystemParameters::rebuildEnvelope( const std::string& key, const std::string& runstring ) {
    Envelope* target = envelope_registry.envelope( key );
    if ( !target ) return;

    if ( runstring.empty() ) { *target = Envelope{}; return; }

    std::istringstream stream( runstring );
    std::string text;
    std::string line;
    while ( std::getline( stream, line ) ) {
        const std::size_t first = line.find_first_not_of( " \t\r" );
        if ( first != std::string::npos && line.compare( first, 2, "--" ) == 0 && line.compare( first, 11, "--envelope " ) != 0 )
            line = "--envelope " + line.substr( first + 2 );
        text += line + "\n";
    }

    Envelope::setUnitSystem( unitsReady() ? &units() : nullptr );
    std::vector<std::string> slots;
    Envelope parsed;
    std::string error;
    if ( !EnvelopeText::parseClause( text, slots, parsed, error ) ) {
        if ( slots.empty() && error.rfind( "the text holds no", 0 ) == 0 ) { *target = Envelope{}; return; }
        throw std::runtime_error( "Envelope '" + key + "': " + error + "." );
    }
    *target = std::move( parsed );
}

void PHOENIX::SystemParameters::resetSimulationState( int flags ) {
    const Type::uint32 saved_halo_size         = kernel_parameters.halo_size;
    const Type::uint32 saved_subgrid_N_c       = kernel_parameters.subgrid_N_c;
    const Type::uint32 saved_subgrid_N_r       = kernel_parameters.subgrid_N_r;
    const Type::uint32 saved_subgrid_N2        = kernel_parameters.subgrid_N2;
    const Type::uint32 saved_subgrid_N2_halo   = kernel_parameters.subgrid_N2_with_halo;
    const Type::uint32 saved_subgrid_row_off   = kernel_parameters.subgrid_row_offset;

    if ( flags & ResetParams ) {
        kernel_parameters = initial_kernel_parameters;
        system_values = initial_system_values_;
        evaluateDerivedFormulas();
    }

    if ( flags & ResetEnvelopes ) {
        for ( const auto& [key, run] : initial_envelopes_ )
            rebuildEnvelope( key, run );
    }

    timeline.resetReplay();

    kernel_parameters.halo_size           = saved_halo_size;
    kernel_parameters.subgrid_N_c         = saved_subgrid_N_c;
    kernel_parameters.subgrid_N_r         = saved_subgrid_N_r;
    kernel_parameters.subgrid_N2          = saved_subgrid_N2;
    kernel_parameters.subgrid_N2_with_halo = saved_subgrid_N2_halo;
    kernel_parameters.subgrid_row_offset  = saved_subgrid_row_off;
}
