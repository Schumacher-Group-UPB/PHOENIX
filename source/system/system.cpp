#include <memory>
#include <algorithm>
#include <cmath>
#include <ranges>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
#include "system/system_parameters.hpp"
#include "system/filehandler.hpp"
#include "solver/subgrid_geometry.hpp"
#include "backend/backend.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "system/envelope.hpp"
#include "omp.h"

/**
 * @brief Default Constructor for the System Class
 * Defaul-initializes system parameters, which are
 * overwritten by the user cmd input.
 *
 */
PHOENIX::SystemParameters::SystemParameters() {
    // The compiled-in backend set is the only valid selection set, and its
    // first entry is the default. Hardcoding "cuda" here would break a
    // Vulkan-only build (no CUDA backend compiled in) that omits --backend.
    backend = BackendRegistry::defaultBackend().name;

    // SI Rescaling Units
    p.m_e = 9.10938356E-31;
    p.h_bar = 1.0545718E-34;
    p.e_e = 1.60217662E-19;
    // h_bar_scaled will be calculated in the calculateAuto() function
    p.h_bar_s = -1; // = hbar*e*1E12 == 6.582119514E-4;

    // System Variables
    p.m_eff = -1; // = 1E-4 * m_e / e * 1E12  = 0.00056856;
    p.m_eff_scaled = 0;
    p.gamma_c = 0.15;            // ps^-1
    p.gamma_r = 1.5 * p.gamma_c; // ps^-1
    p.g_c = 3.E-6;               // meV mum^2
    p.g_r = 2. * p.g_c;          // meV mum^2
    p.R = 0.01;                  // ps^-1 mum^2
    p.L_x = 100.;                // mum
    p.L_y = 100.;                // mum
    p.g_pm = -p.g_c / 5;         // meV mum^2
    p.delta_LT = 0.025E-3;       // meV

    // Numerics
    p.N_c = 400;
    p.N_r = 400;
    p.subgrids_columns = 0;
    p.subgrids_rows = 0;
    t_max = 1000;
    iteration = 0;
    // RK Solver Variables
    p.t = 1000;
    output_every = 1;
    dt_max = 3;
    dt_min = 0.0001; // also dt_delta
    tolerance = 1E-1;
    do_overwrite_dt = true;

    // FFT Mask every x ps
    fft_every = 1; // ps

    // Kernel Block Size
    block_size = 256;
    omp_max_threads = omp_get_max_threads();

    // Default Solver is RK4
    iterator = "rk4";

    // Output of Variables
    output_keys = { "mat", "scalar" };

    // By Default, no stochstic noise is added
    p.stochastic_amplitude = 0.0;

    randomly_initialize_system = false;
    random_system_amplitude = 1.0;
}

std::tuple<size_t, size_t> find_auto_subgridsize( size_t total_rows, size_t total_cols,
                                                  size_t target_cells, size_t max_per_axis ) {
    // Prefer subgrids of roughly `target_cells` interior cells, i.e. a side of
    // sqrt(target_cells). Both backends supply their own target/cap through
    // BackendRegistry (BackendCapabilities::subgrid_target_cells / _max_per_axis)
    // so CUDA and Vulkan can differ.
    if ( target_cells == 0 ) target_cells = 750u * 750u;
    if ( max_per_axis == 0 ) max_per_axis = 5;
    const size_t side = std::max<size_t>( 1, size_t( std::sqrt( double( target_cells ) ) ) );

    // `total/side + 1` (not a rounded divide): reproduces the historical
    // 750-based heuristic exactly when side == 750, so an auto layout does not
    // change under this refactor.
    size_t row_divisor = std::max<size_t>( 1, total_rows / side + 1 );
    size_t col_divisor = std::max<size_t>( 1, total_cols / side + 1 );

    // Walk up to the next exact divisor within the cap. If none exists, fall
    // back to 1 (no split on that axis) so the grid always divides — the old
    // loop could return a non-dividing value, which deriveSubgridGeometry then
    // silently truncated.
    while ( total_rows % row_divisor != 0 && row_divisor < max_per_axis ) row_divisor++;
    while ( total_cols % col_divisor != 0 && col_divisor < max_per_axis ) col_divisor++;
    if ( total_rows % row_divisor != 0 ) row_divisor = 1;
    if ( total_cols % col_divisor != 0 ) col_divisor = 1;

    return { col_divisor, row_divisor };
}

void PHOENIX::SystemParameters::calculateAuto() {
    // If hbar_s is < 0, calculate it
    if ( p.h_bar_s < 0 ) {
        p.h_bar_s = p.h_bar / p.e_e * 1E12;
    }
    // If m_eff is < 0, calculate it
    if ( p.m_eff < 0 ) {
        p.m_eff = p.m_e / p.e_e * 1E8;
    }

    // SI scaling factor for the magic timestep. If the user choses a custom
    // effective mass, the magic timestep will be scaled accordingly.
    const auto dt_scaling_factor = p.m_e / p.e_e * 1E8 / p.m_eff;
    // Spatial steps
    p.dx = p.L_x / ( p.N_c - 1 );
    p.dy = p.L_y / ( p.N_r - 1 );
    p.dV = p.dx * p.dy; // Volume element
    // Inverse squared spatial steps
    p.one_over_dx2 = Type::real( 1.0 ) / ( p.dx * p.dx );
    p.one_over_dy2 = Type::real( 1.0 ) / ( p.dy * p.dy );
    p.m2_over_dx2_p_dy2 = Type::real( -2.0 ) * ( p.one_over_dx2 + p.one_over_dy2 );
    // Number of grid points
    p.N2 = p.N_c * p.N_r;

    // Auto layout uses the ACTIVE backend's own sizing parameters. Resolved from
    // the registry (backend/backend.hpp) so CUDA and Vulkan each state theirs.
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

    // SSFM is a global spectral method: its kernels index the WHOLE grid and the
    // device FFT is a single 2-D transform over `N_c x N_r`, so a subgrid layout
    // cannot work — the kernels would read the first subgrid's buffer as if it
    // were the full grid and the FFT would transform the wrong data (a visible
    // 2x2 seam). Force 1x1 for SSFM whether the layout came from `--subgrids` or
    // from the auto-suggested layout for a large grid. The FFT scratch buffers
    // are full-grid anyway, so this costs no extra memory.
    if ( iterator == "SSFM" && ( p.subgrids_columns != 1 || p.subgrids_rows != 1 ) ) {
        PHOENIX::print::info( "SSFM is a global spectral method and does not support subgridding; forcing a 1x1 subgrid layout." );
        p.subgrids_columns = 1;
        p.subgrids_rows = 1;
    }

    // A non-dividing explicit --subgrids used to be accepted silently and drop
    // the remainder rows/columns at deriveSubgridGeometry time. Refuse it here
    // (the GUI validator uses the same helper, so the messages match).
    const std::string subgrid_err = subgridLayoutError( p );
    if ( !subgrid_err.empty() )
        throw std::runtime_error( "Invalid subgrid layout: " + subgrid_err );

    PHOENIX::print::debug( "Auto layout: N2=" + std::to_string( p.N2 )
                         + "  subgrids=" + std::to_string( p.subgrids_columns ) + "x" + std::to_string( p.subgrids_rows )
                         + "  dx=" + PHOENIX::CLIO::to_str( p.dx ) + "  dy=" + PHOENIX::CLIO::to_str( p.dy ) );

    // Effective mass, scaled with hbar
    p.m_eff_scaled = -0.5 * p.h_bar_s * p.h_bar_s / p.m_eff;
    magic_timestep = 0.5 * p.dx * p.dy / dt_scaling_factor;
    if ( do_overwrite_dt ) {
        PHOENIX::print::info( "Set dt to magic time step: " + std::to_string( magic_timestep ) );
        p.dt = magic_timestep;
    }
    // Calculate scaled imaginary values
    p.one_over_h_bar_s = 1.0 / p.h_bar_s;
    p.minus_i_over_h_bar_s = Type::complex( 0.0, -Type::real( 1.0 ) / p.h_bar_s );
    p.i_h_bar_s = Type::complex( 0.0, p.h_bar_s );
    // Snapshot the final dt as the restore baseline for envelope ads schedule entries
    base_dt = p.dt;
}

PHOENIX::SystemParameters::SystemParameters( int argc, char** argv ) : SystemParameters() {
    // Resolve the console presentation policy first: the banner below and the
    // --help renderer both go through PHOENIX::print and must honour --cli
    // color / progress. init() deliberately does not re-parse it.
    PHOENIX::parseCliPolicy( argc, argv, cli );
    PHOENIX::print::configure( cli );

    // Select the active system definition (C1 subplan 03) before anything reads
    // the registry: --help renders the selected system's parameters, and init()
    // parses its inline values. Defaults to the built-in `gpscalar`.
    resolveActiveSystem( argc, argv );

    // Check if help is requested
    bool verbose_help = PHOENIX::CLIO::findInArgv( "--helpVerbose", argc, argv ) != -1 || PHOENIX::CLIO::findInArgv( "-hv", argc, argv ) != -1;
    if ( PHOENIX::CLIO::findInArgv( "--help", argc, argv ) != -1 || PHOENIX::CLIO::findInArgv( "-h", argc, argv ) != -1 || verbose_help ) {
        bool generate_markdown = PHOENIX::CLIO::findInArgv( "--markdown", argc, argv ) != -1 || PHOENIX::CLIO::findInArgv( "-mk", argc, argv ) != -1;
        calculateAuto();
        printHelp( verbose_help, generate_markdown );
        exit( 0 );
    }

    print::info( "---------------------------- Inputting System Parameters --------------------------", print::Style::Bold );

    // Read-In commandline arguments
    init( argc, argv );

    // Copy the resolved system parameters into the typed kernel fields before
    // the derived quantities are computed from them.
    resolveSystemParameters();

    // Calculate or scale variables (also sets base_dt)
    calculateAuto();

    // Derived system parameters may reference the solver-computed base
    // quantities (dx/dy/dV, one_over_h_bar_s, ...), so they evaluate last.
    evaluateDerivedFormulas();

    // C1 subplan 05: evaluate the `-- Guards --` boolean expressions once, now
    // that the system values, envelopes and derived formulas are all resolved.
    // The resulting map gates matrix allocation and seeds the baked kernel
    // `#define`s; the legacy `use_*` booleans are cached from it here.
    evaluateSystemGuards();

    // Translate envelope ads settings into dt_schedule entries (needs base_dt from calculateAuto)
    buildDtScheduleFromEnvelopes();

    // Validate them
    validateInputs();

    filehandler.init( argc, argv );

    // Snapshot the resolved startup parameters so "Reset to Initial" can restore them.
    initial_kernel_parameters = kernel_parameters;

    // Capture the startup envelope state (as runstrings) so "Reset to Initial"
    // can rebuild envelopes exactly as launched. Keyed by the envelope CLI key.
    const auto captureEnv = [&]( const char* key, const PHOENIX::Envelope& env ) {
        if ( env.size() > 0 ) initial_envelopes_[key] = env.toRunstring( key );
    };
    captureEnv( "pulse",            pulse );
    captureEnv( "pump",             pump );
    captureEnv( "potential",        potential );
    captureEnv( "mask",             mask );
    captureEnv( "fftMask",          fft_mask );
    captureEnv( "initialState",     initial_state );
    captureEnv( "initialReservoir", initial_reservoir );
    // C1 subplan 08: arbitrary declared slots are captured too, so "Reset to
    // Initial" restores them. Built-in names are already captured above.
    for ( const System::EnvelopeSlot& s : envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        if ( initial_envelopes_.find( s.name ) != initial_envelopes_.end() ) continue;
        initial_envelopes_[s.name] = s.envelope->toRunstring( s.name );
    }
}

void PHOENIX::SystemParameters::rebuildEnvelope( const std::string& key, const std::string& runstring ) {
    // C1 subplan 08: built-in keys map onto the fixed members; an arbitrary
    // declared slot owns its Envelope in the registry.
    Envelope* target = builtinEnvelopeSlot( key );
    if ( !target ) target = envelope_registry.envelope( key );
    if ( !target ) return;

    if ( runstring.empty() ) { *target = Envelope{}; return; }

    std::istringstream stream( runstring );
    std::vector<std::string> tokens;
    std::string tok;
    while ( stream >> tok ) tokens.push_back( tok );
    if ( tokens.empty() ) { *target = Envelope{}; return; }

    // Accept both the namespaced `--envelope <key> ...` spelling (C1 subplan 13)
    // and the internal `--<key> ...` spelling (timeline/snapshot runstrings).
    std::vector<const char*> argv;
    argv.push_back( "phoenix" ); // dummy argv[0]
    std::string translated;      // must outlive the fromCommandlineArguments call
    if ( tokens.size() >= 2 && tokens[0] == "--envelope" ) {
        translated = "--" + tokens[1];
        argv.push_back( translated.c_str() );
        for ( std::size_t i = 2; i < tokens.size(); ++i ) argv.push_back( tokens[i].c_str() );
    } else {
        for ( auto& t : tokens ) argv.push_back( t.c_str() );
    }
    *target = PHOENIX::Envelope::fromCommandlineArguments(
        (int)argv.size(), const_cast<char**>( argv.data() ), key, true );
}

void PHOENIX::SystemParameters::resetSimulationState( int flags ) {
    // The grid geometry (halo + subgrid layout) is derived by Solver::initialize()
    // AFTER initial_kernel_parameters is snapshotted, so it must be preserved
    // across the restore. Reverting it to the snapshot's zero values would make
    // every kernel read garbage (broken halo offset / subgrid stride).
    const Type::uint32 saved_halo_size         = kernel_parameters.halo_size;
    const Type::uint32 saved_subgrid_N_c       = kernel_parameters.subgrid_N_c;
    const Type::uint32 saved_subgrid_N_r       = kernel_parameters.subgrid_N_r;
    const Type::uint32 saved_subgrid_N2        = kernel_parameters.subgrid_N2;
    const Type::uint32 saved_subgrid_N2_halo   = kernel_parameters.subgrid_N2_with_halo;
    const Type::uint32 saved_subgrid_row_off   = kernel_parameters.subgrid_row_offset;

    if ( flags & ResetParams ) {
        kernel_parameters = initial_kernel_parameters;
        // Keep the generic system-parameter store in step with the restored
        // typed fields (C1 subplan 03), so the GUI shows the restored values.
        syncSystemValuesFromKernelFields();
    }

    if ( flags & ResetEnvelopes ) {
        for ( const auto& [key, run] : initial_envelopes_ )
            rebuildEnvelope( key, run );
    }

    // Always re-queue timeline events so the (reset) replay starts over.
    timeline.resetReplay();

    // Restore the solver-derived grid geometry (unchanged by the reset).
    kernel_parameters.halo_size           = saved_halo_size;
    kernel_parameters.subgrid_N_c         = saved_subgrid_N_c;
    kernel_parameters.subgrid_N_r         = saved_subgrid_N_r;
    kernel_parameters.subgrid_N2          = saved_subgrid_N2;
    kernel_parameters.subgrid_N2_with_halo = saved_subgrid_N2_halo;
    kernel_parameters.subgrid_row_offset  = saved_subgrid_row_off;
}

bool PHOENIX::SystemParameters::evaluateStochastic() {
    return p.stochastic_amplitude != 0.0;
}