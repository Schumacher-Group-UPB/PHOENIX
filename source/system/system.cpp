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
#include "omp.h"

PHOENIX::SystemParameters::SystemParameters() {
    // The compiled-in backend set is the only valid selection set, and its
    // first entry is the default. Hardcoding "cuda" here would break a
    // Vulkan-only build (no CUDA backend compiled in) that omits --backend.
    backend = BackendRegistry::defaultBackend().name;

    // Physics parameters are declared (with their defaults) by the active
    // system document and live in `system_values`; only the system-agnostic
    // grid/time state is initialised here.
    p.L_x = 100.; // mum
    p.L_y = 100.; // mum

    p.N_c = 400;
    p.N_r = 400;
    p.subgrids_columns = 0;
    p.subgrids_rows = 0;
    t_max = 1000;
    iteration = 0;
    p.t = 1000;
    p.dt = 0.0; // resolved by resolveTimestep() unless --tstep sets it
    output_schedule.global = { 0.5, CadenceUnit::Seconds, true };
    dt_max = 3;
    dt_min = 0.0001; // also dt_delta
    // The adaptive default is deliberately strict: a loose tolerance changes the
    // final state, so 1e-1 is not a safe default for production runs.
    tolerance = 1E-4;
    do_overwrite_dt = true;

    // FFT filter off by default; enable with `--fft [every <X[unit]>]`.
    fft_cadence = { 1.0, CadenceUnit::Iterations, false };

    block_size = 256;
    omp_max_threads = omp_get_max_threads();

    iterator = "rk4";

    output_keys = { "mat", "scalar" };
    output_disabled = false;

    randomly_initialize_system = false;
    random_system_amplitude = 1.0;
}

bool PHOENIX::SystemParameters::scalarOutputSelected() const {
    if ( output_disabled ) return false;
    // `--output stats never` is that channel's off switch, and the scalar series
    // is the file half of the stats channel, so it goes quiet with it (the
    // selection alone would still flush scalar.txt at the end of the run).
    if ( !output_schedule.effective( OutputChannel::Stats ).enabled ) return false;
    // `all` implies the series (it selects everything, including scalar), and
    // `max` is the legacy spelling of the reduction series. `not` wins, so
    // `all not scalar` and `not all` both switch scalar.txt off.
    return System::selectionSelects( output_keys, { "scalar", "max", "all" } );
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

    // `total/side + 1` (not a rounded divide): reproduces the 750-based
    // heuristic exactly when side == 750, so an auto layout stays identical.
    size_t row_divisor = std::max<size_t>( 1, total_rows / side + 1 );
    size_t col_divisor = std::max<size_t>( 1, total_cols / side + 1 );

    // Walk up to the next exact divisor within the cap. If none exists, fall
    // back to 1 (no split on that axis) so the grid always divides — a
    // non-dividing value would be silently truncated by deriveSubgridGeometry.
    while ( total_rows % row_divisor != 0 && row_divisor < max_per_axis ) row_divisor++;
    while ( total_cols % col_divisor != 0 && col_divisor < max_per_axis ) col_divisor++;
    if ( total_rows % row_divisor != 0 ) row_divisor = 1;
    if ( total_cols % col_divisor != 0 ) col_divisor = 1;

    return { col_divisor, row_divisor };
}

void PHOENIX::SystemParameters::calculateAuto() {
    p.dx = p.L_x / ( p.N_c - 1 );
    p.dy = p.L_y / ( p.N_r - 1 );
    p.dV = p.dx * p.dy; // Volume element
    p.one_over_dx2 = Type::real( 1.0 ) / ( p.dx * p.dx );
    p.one_over_dy2 = Type::real( 1.0 ) / ( p.dy * p.dy );
    p.m2_over_dx2_p_dy2 = Type::real( -2.0 ) * ( p.one_over_dx2 + p.one_over_dy2 );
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
    // 2x2 seam). Force 1x1 for SSFM whether the layout came from `--solver subgrid` or
    // from the auto-suggested layout for a large grid. The FFT scratch buffers
    // are full-grid anyway, so this costs no extra memory.
    if ( iterator == "SSFM" && ( p.subgrids_columns != 1 || p.subgrids_rows != 1 ) ) {
        PHOENIX::print::warn( "SSFM is a global spectral method and does not support subgridding; forcing a 1x1 subgrid layout." );
        p.subgrids_columns = 1;
        p.subgrids_rows = 1;
    }

    // Fused execution already tiles each subgrid internally, so a solver-level
    // subgrid split only stacks halo exchange on top of the tile overlap. Default
    // to a single subgrid for fused/auto; an explicit layout is still honoured,
    // with a note that it is unlikely to pay off.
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

    // A non-dividing explicit --solver subgrid would otherwise be accepted silently
    // and drop the remainder rows/columns at deriveSubgridGeometry time. Refuse
    // it here (the GUI validator uses the same helper, so the messages match).
    const std::string subgrid_err = subgridLayoutError( p );
    if ( !subgrid_err.empty() )
        throw std::runtime_error( "Invalid subgrid layout: " + subgrid_err );

    PHOENIX::print::debug( "Auto layout: N2=" + std::to_string( p.N2 )
                         + "  subgrids=" + std::to_string( p.subgrids_columns ) + "x" + std::to_string( p.subgrids_rows )
                         + "  dx=" + PHOENIX::CLIO::to_str( p.dx ) + "  dy=" + PHOENIX::CLIO::to_str( p.dy ) );

}

void PHOENIX::SystemParameters::resolveTimestep() {
    // `dt_default` is a reserved parameter name: a system that declares it
    // (the GP systems derive it from m_eff) supplies its own default timestep.
    // Otherwise the generic 0.5 * dx * dy applies.
    const auto it = system_values.find( "dt_default" );
    const Type::real* declared = it != system_values.end() ? std::get_if<Type::real>( &it->second ) : nullptr;
    magic_timestep = declared ? *declared : 0.5 * p.dx * p.dy;
    if ( do_overwrite_dt ) {
        PHOENIX::print::info( "Set dt to magic time step: " + std::to_string( magic_timestep ) );
        p.dt = magic_timestep;
    }
    // Snapshot the final dt as the restore baseline for envelope ads schedule entries
    base_dt = p.dt;
}

PHOENIX::SystemParameters::SystemParameters( int argc, char** argv ) : SystemParameters() {
    // Resolve the console presentation policy first: the banner below and the
    // --help renderer both go through PHOENIX::print and must honour --cli
    // color / progress. init() deliberately does not re-parse it.
    PHOENIX::parseCliPolicy( argc, argv, cli );
    PHOENIX::print::configure( cli );

    // Select the active system definition before anything reads the registry:
    // --help renders the selected system's parameters, and init() parses its
    // inline values. Defaults to the built-in `gpscalar`.
    resolveActiveSystem( argc, argv );

    // Build the unit table from the active system's `-- Units --` section before
    // any numeric input is parsed (init() scales suffixed values into base units).
    buildUnitSystem();

    const int help_idx  = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-h", "--help" }, argc, argv );
    const int vhelp_idx = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-hv", "--helpVerbose" }, argc, argv );
    const int mk_idx    = PHOENIX::CLIO::findInArgv( std::vector<std::string>{ "-mk", "--markdown" }, argc, argv );
    if ( help_idx != -1 || vhelp_idx != -1 || mk_idx != -1 ) {
        HelpOptions options;
        options.verbose  = vhelp_idx != -1;
        options.markdown = mk_idx != -1;

        // Optional topics and presentation tokens after the help flag, up to
        // the next dash-prefixed arg. `verbose`, `markdown` and `json` are
        // modifiers; everything else is a topic filter. Commas separate topics.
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

        // Settling the grid/timestep logs a few info lines. A machine-readable
        // JSON help document must contain JSON only, so run the calculations
        // quietly and restore the permissive help verbosity afterwards.
        {
            CliConfig quiet_cli = cli;
            quiet_cli.loglevel = CliConfig::LogLevel::Error;
            quiet_cli.progress = CliConfig::Progress::Off;
            PHOENIX::print::configure( quiet_cli );
        }
        calculateAuto();
        evaluateDerivedFormulas();
        resolveTimestep();
        // Help is a RESULT, not run logging: a muting console policy must never
        // hide the reference the user explicitly asked for. Render it under a
        // permissive verbosity (the progress policy stays as configured).
        {
            CliConfig help_cli = cli;
            help_cli.loglevel = CliConfig::LogLevel::Trace;
            if ( options.json || options.markdown ) help_cli.progress = CliConfig::Progress::Off;
            PHOENIX::print::configure( help_cli );
        }
        printHelp( options );
        exit( 0 );
    }

    // M6.1 introspection run modes: handled here, before init() and
    // filehandler.init(), so `--list-devices`/`--capabilities-json` never create
    // the workspace directory or require a runstring. They need only the
    // compile-time backend registry and the device enumerators, both of which
    // are safe with nothing constructed. Emitted as plain stdout (no ANSI, no
    // progress policy) so a machine reader gets clean text/JSON.
    if ( PHOENIX::CLIO::findInArgv( "--list-devices", argc, argv ) != -1 ) {
        // stdout writes are best-effort; flush before std::exit via return path.
        std::cout.flush();
        exit( PHOENIX::DeviceQuery::listDevices( argc, argv ) );
    }
    if ( PHOENIX::CLIO::findInArgv( "--capabilities-json", argc, argv ) != -1 ) {
        std::cout.flush();
        exit( PHOENIX::DeviceQuery::capabilitiesJson( argc, argv ) );
    }

    print::info( "---------------------------- Inputting System Parameters --------------------------", print::Style::Bold );

    init( argc, argv );

    // Grid spacing and (sub)grid layout from --N / --L / --solver.
    calculateAuto();

    // Derived system parameters may reference the grid built-ins (dx/dy/dV, ...),
    // so they evaluate after calculateAuto(). From here on every
    // setSystemValue() re-evaluates them.
    evaluateDerivedFormulas();
    derived_formulas_ready_ = true;

    // Default timestep (the system's `dt_default`, if declared) and base_dt.
    // The parser rejects a formula over `t` / `dt` / `t_max`, so the derived
    // values above do not depend on the resolved timestep.
    resolveTimestep();

    // Evaluate the `-- Guards --` boolean expressions exactly once, after the
    // system values, envelopes and derived formulas are all resolved. The
    // resulting map gates matrix allocation and seeds the baked kernel
    // `#define`s; the `use_*` booleans are cached from it here.
    evaluateSystemGuards();

    // Translate envelope ads settings into dt_schedule entries (needs base_dt from resolveTimestep)
    buildDtScheduleFromEnvelopes();

    validateInputs();

    filehandler.init( argc, argv );
    filehandler.resolveDefaultFiletype( do_output_history_matrix || output_cadence_explicit );

    // Snapshot the resolved startup parameters so "Reset to Initial" can restore them.
    initial_kernel_parameters = kernel_parameters;
    initial_system_values_ = system_values;

    // Capture the startup envelope state (as runstrings) so "Reset to Initial"
    // can rebuild envelopes exactly as launched. Keyed by the declared slot name
    // (one slot per `& envelope` matrix).
    for ( const System::EnvelopeSlot& s : envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        initial_envelopes_[s.name] = s.envelope->toRunstring( s.name );
    }
}

void PHOENIX::SystemParameters::rebuildEnvelope( const std::string& key, const std::string& runstring ) {
    // The key is a declared `& envelope` slot name.
    Envelope* target = envelope_registry.envelope( key );
    if ( !target ) return;

    if ( runstring.empty() ) { *target = Envelope{}; return; }

    std::istringstream stream( runstring );
    std::vector<std::string> tokens;
    std::string tok;
    while ( stream >> tok ) tokens.push_back( tok );
    if ( tokens.empty() ) { *target = Envelope{}; return; }

    // Accept both the namespaced `--envelope <key> ...` spelling and the
    // internal `--<key> ...` spelling (timeline/snapshot runstrings).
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
    Envelope::setUnitSystem( unitsReady() ? &units() : nullptr );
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
        // Every declared system parameter (not only a fixed GP subset), then
        // the derived values recomputed from the restored base values.
        system_values = initial_system_values_;
        evaluateDerivedFormulas();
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
