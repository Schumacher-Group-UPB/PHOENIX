#ifdef SFML_RENDER

#include "gui/core/launch_runstring.hpp"

#include <exception>
#include <sstream>

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "misc/commandline_io.hpp"
#include "solver/solver_factory.hpp"
#include "system/parameter_registry.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

namespace {

// True when a runstring line sets one of the structural parameters, so the
// staged values can replace it instead of appearing twice.
bool lineIsStructural( const std::string& line ) {
    static const char* kKeys[] = { "--N", "--L", "--solver", "--boundary" };
    const auto        end = line.find_first_of( " \t\r" );
    const std::string tok = line.substr( 0, end == std::string::npos ? line.size() : end );
    for ( const char* k : kKeys )
        if ( tok == k ) return true;
    return false;
}

} // namespace

bool isStructuralFlagKey( const std::string& key ) {
    (void)key;
    return false; // no value-less structural flags remain
}

std::string structuralLine( const std::string& key, const std::string& value ) {
    if ( value.empty() ) return {};
    return key + " " + value + "\n";
}

std::string stagedStructuralSeed( const ParameterDescriptor& d, SystemParameters& sys ) {
    const std::string key = d.cli_key ? d.cli_key : "";
    if ( key == "--L" )
        // The Setup edits the physical size as whole micrometres, so seed it as
        // integers ("40 40"), not the raw real's "%.6f" text.
        return std::to_string( (long long)sys.p.L_x ) + " " + std::to_string( (long long)sys.p.L_y );
    if ( d.default_fn ) return d.default_fn( sys );
    return {};
}

std::map<std::string, std::string> seedStagedStructural( SystemParameters& sys ) {
    std::map<std::string, std::string> out;
    for ( const auto& d : ParameterRegistry::all() )
        if ( d.structural && d.cli_key ) out[d.cli_key] = stagedStructuralSeed( d, sys );
    return out;
}

void SetupModel::seedFrom( SystemParameters& sys ) {
    staged = seedStagedStructural( sys );
    // The system staged for the next launch starts at the active one; the picker
    // only stages a switch when the user chooses a different entry.
    selected_system = sys.system_name;
    system_error.clear();
    seeded = true;
}

std::string composeLaunchRunstring( const SystemParameters& sys,
                                    const std::map<std::string, std::string>& staged ) {
    return composeLaunchRunstringFromBase( sys.toRunstring(), staged );
}

std::string composeLaunchRunstringFromBase( const std::string& base,
                                            const std::map<std::string, std::string>& staged ) {
    std::string out;

    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.structural || !d.cli_key ) continue;
        const auto it = staged.find( d.cli_key );
        if ( it == staged.end() ) continue;
        out += structuralLine( d.cli_key, it->second );
    }

    std::istringstream iss( base );
    std::string        line;
    while ( std::getline( iss, line ) )
        if ( !lineIsStructural( line ) ) out += line + "\n";

    return out;
}

std::string composeSystemSwitchRunstring( const SystemParameters& sys,
                                          const std::string& system_override,
                                          const std::map<std::string, std::string>& staged ) {
    // Lines whose first token names a system-specific resource cannot survive a
    // switch to a different system: the new document may not declare them. The
    // general settings (grid, time, iterator, backend, path, ...) are kept.
    static const char* kSystemSpecific[] = { "--system", "--envelope", "--output",
                                             "--trackPoint", "--trackCut", "--matrixStats",
                                             "--trackTopology", "--trackMode" };

    std::string base = "--system " + system_override + "\n";
    std::istringstream iss( sys.toRunstring() );
    std::string        line;
    while ( std::getline( iss, line ) ) {
        const auto        end = line.find_first_of( " \t\r" );
        const std::string tok = line.substr( 0, end == std::string::npos ? line.size() : end );
        bool              drop = false;
        for ( const char* k : kSystemSpecific ) {
            if ( tok == k ) {
                drop = true;
                // `--output type/precision/global` are run-wide, not
                // system-specific selections; keep them across a system switch.
                if ( tok == std::string( "--output" ) ) {
                    const std::size_t p = line.find_first_not_of( " \t", end == std::string::npos ? line.size() : end );
                    if ( p != std::string::npos ) {
                        const std::size_t q = line.find_first_of( " \t\r", p );
                        const std::string second = line.substr( p, q == std::string::npos ? std::string::npos : q - p );
                        if ( second == "type" || second == "precision" || second == "global" ) drop = false;
                    }
                }
                break;
            }
        }
        if ( !drop ) base += line + "\n";
    }

    // Re-apply the Setup's staged structural edits so a switch honours what the
    // window shows.
    return composeLaunchRunstringFromBase( base, staged );
}

std::vector<std::string> tokenizeRunstring( const std::string& runstring ) {
    // The single quote-aware tokenizer shared with readConfigFromFile and
    // --project import (source/misc/commandline_io.cpp): whitespace separated,
    // double-quoted values kept intact, with a bare " " token terminating every
    // line so the keyword blocks (--jit/--autotune/--debug) stop where the line
    // does. system_initialization.cpp's isBlockSeparator() recognises that token.
    return PHOENIX::CLIO::tokenizeRunstring( runstring );
}

std::string composeImportedRunstring( const std::string& project_runstring,
                                      const std::vector<std::string>& boot_tokens ) {
    // Project config is the base; append the boot CLI tokens on a trailing line
    // so they win. The project's --path is dropped.
    std::string out = PHOENIX::stripRunstringPaths( project_runstring );
    if ( !out.empty() && out.back() != '\n' ) out += '\n';
    for ( const auto& t : boot_tokens ) {
        out += t;
        out += ' ';
    }
    return out;
}

LaunchCandidate prepareLaunch( const std::string& runstring ) {
    LaunchCandidate out;

    const auto tokens = tokenizeRunstring( runstring );
    bool       any_real_token = false;
    for ( const auto& t : tokens )
        if ( t != " " ) any_real_token = true;
    if ( !any_real_token ) {
        out.errors.push_back( "The launch runstring is empty." );
        return out;
    }

    // argv[0] is the (ignored) program name, exactly as SimulationSession's
    // token constructor and bench_harness.cpp build it.
    std::vector<std::string> args;
    args.reserve( tokens.size() + 1 );
    args.push_back( "phoenix" );
    for ( const auto& t : tokens ) args.push_back( t );

    std::vector<char*> argv;
    argv.reserve( args.size() );
    for ( auto& a : args ) argv.push_back( a.data() );

    std::unique_ptr<SystemParameters> sys;
    try {
        sys = std::make_unique<SystemParameters>( (int)argv.size(), argv.data() );
    } catch ( const std::exception& e ) {
        // The fp64 capability refusal and validateInputs() throw here instead of
        // calling exit(): from the GUI a bad Launch must not take the process
        // (and the open window) down with it.
        out.errors.push_back( std::string( "Configuration rejected: " ) + e.what() );
        return out;
    } catch ( ... ) {
        out.errors.push_back( "Configuration rejected: unknown (non-std::exception)." );
        return out;
    }

    const auto& p = sys->p;

    // N_c/N_r are unsigned, so "positive" is "non-zero" here.
    if ( p.N_c == 0 || p.N_r == 0 )
        out.errors.push_back( "--N must be positive (got " + std::to_string( p.N_c ) + " " +
                              std::to_string( p.N_r ) + ")." );

    // calculateAuto() fills a 0 (= "choose for me") with a divisor, so anything
    // still non-dividing here came from an explicit `--solver ... subgrid`.
    if ( p.subgrids_columns > 0 && p.N_c > 0 && p.N_c % p.subgrids_columns != 0 )
        out.errors.push_back( "--solver subgrid columns (" + std::to_string( p.subgrids_columns ) +
                              ") must divide N_c (" + std::to_string( p.N_c ) + ")." );
    if ( p.subgrids_rows > 0 && p.N_r > 0 && p.N_r % p.subgrids_rows != 0 )
        out.errors.push_back( "--solver subgrid rows (" + std::to_string( p.subgrids_rows ) +
                              ") must divide N_r (" + std::to_string( p.N_r ) + ")." );

    if ( !( sys->t_max > 0 ) && !sys->benchmark.kernels.enabled )
        out.errors.push_back( "--time END must be greater than 0." );
    if ( !( p.dt > 0 ) )
        out.errors.push_back( "--time step (\xCE\x94t) must be greater than 0." );
    if ( sys->output_schedule.global.enabled && !( sys->output_schedule.global.value > 0 ) )
        out.errors.push_back( "--output cadence must be greater than 0." );
    for ( int c = 0; c < PHOENIX::kOutputChannelCount; ++c ) {
        const auto ch = static_cast<PHOENIX::OutputChannel>( c );
        if ( !sys->output_schedule.isOverridden( ch ) ) continue;
        const auto& cad = sys->output_schedule.effective( ch );
        if ( cad.enabled && !( cad.value > 0 ) )
            out.errors.push_back( std::string( "--output " ) + PHOENIX::outputChannelName( ch ) +
                                  " every must be greater than 0." );
    }
    if ( sys->fft_cadence.enabled && !( sys->fft_cadence.value > 0 ) )
        out.errors.push_back( "--fft every must be greater than 0." );

    {
        const auto solvers = SolverFactory::available_solvers();
        if ( solvers.find( sys->iterator ) == solvers.end() ) {
            std::string known;
            for ( const auto& s : solvers ) {
                if ( !known.empty() ) known += ", ";
                known += s.first;
            }
            out.errors.push_back( "Unknown --solver scheme '" + sys->iterator + "' (available: " + known + ")." );
        }
    }

    {
        const auto* backend = BackendRegistry::find( sys->backend );
        if ( !backend ) {
            out.errors.push_back( "Backend '" + sys->backend + "' is not compiled into this binary (available: " +
                                  BackendRegistry::availableNames() + ")." );
        } else {
            if ( sys->precision == DSL::PrecisionCeiling::FP64 && !backend->supports_fp64 )
                out.errors.push_back( "Backend '" + sys->backend + "' cannot run at --precision fp64." );
            if ( sys->precision == DSL::PrecisionCeiling::FP32 && !backend->supports_fp32 )
                out.errors.push_back( "Backend '" + sys->backend + "' cannot run at --precision fp32." );

            const int n_devices = Compute::Device::count( sys->backend );
            if ( n_devices <= 0 )
                out.errors.push_back( "No " + sys->backend + " devices are visible." );
            else if ( sys->cuda_device < 0 || sys->cuda_device >= n_devices )
                out.errors.push_back( "--gpu " + std::to_string( sys->cuda_device ) + " is out of range (" +
                                      std::to_string( n_devices ) + " " + sys->backend + " device(s) visible)." );
        }
    }

    // Non-fatal notes. (Odd grid sizes need no entry here: validateInputs()
    // rejects them inside the constructor above, so they arrive as an error.)
    {
        const auto solvers = SolverFactory::available_solvers();
        const auto it      = solvers.find( sys->iterator );
        if ( sys->use_adaptive_timestep && it != solvers.end() && !it->second.is_adaptive )
            out.warnings.push_back( "--solver adaptive is on but '" + sys->iterator +
                                    "' uses a fixed timestep; \xCE\x94t will not adapt." );
    }

    if ( !out.errors.empty() )
        return out; // sys is destroyed here: a failed Launch constructs nothing

    out.system = std::move( sys );
    return out;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
