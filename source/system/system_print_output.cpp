#include <ctime>
#include <iomanip> // std::setprecision, std::setw, std::setfill
#include <algorithm>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include "system/system_parameters.hpp"
#include "system/parameter_registry.hpp"
#include "solver/device_matrix_base.hpp"
#include "misc/commandline_io.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/timeit.hpp"
#include "solver/iterator_info.hpp"
#include "backend/backend.hpp"
// No backend headers and no <cuda_runtime.h>: every device fact printed here now
// comes from the active backend through the Compute::Device seam, so this file
// no longer has to be recompiled — or even to compile at all — per backend.
#include "compute/device.hpp"
#include "omp.h"

#ifndef PHOENIX_VERSION
    #define PHOENIX_VERSION "unknown"
#endif

// Automatically determine console width depending on windows or linux
#ifdef _WIN32
    #include <windows.h>
static size_t getConsoleWidth() {
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    GetConsoleScreenBufferInfo( GetStdHandle( STD_OUTPUT_HANDLE ), &csbi );
    return csbi.srWindow.Right - csbi.srWindow.Left + 1;
}
#else
    #include <sys/ioctl.h>
static size_t getConsoleWidth() {
    struct winsize w;
    ioctl( 0, TIOCGWINSZ, &w );
    return w.ws_col;
}
#endif
static size_t console_width = std::min<size_t>( std::max<size_t>( getConsoleWidth(), 100 ), 500 );

// File-Local Configuration
static char major_seperator = '=';
static char minor_seperator = '-';
static char seperator = '.';

/*
Prints PHOENIX. Font is CyberLarge
 _____    _     _    _____    _______   __   _   _____   _     _  
|_____]   |_____|   |     |   |______   | \  |     |      \___/   
|       . |     | . |_____| . |______ . |  \_| . __|__ . _/   \_ .

*/
void print_name() {
    std::cout << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << "\n\n"; // Horizontal Separator
    std::cout << EscapeSequence::ORANGE << EscapeSequence::BOLD;                      // Make Text Bold

    // Print Phoenix LOGO
    std::cout << PHOENIX::CLIO::centerString( " _____    _     _    _____    _______   __   _   _____   _     _  ", console_width ) << "\n";
    std::cout << PHOENIX::CLIO::centerString( "|_____]   |_____|   |     |   |______   | \\  |     |      \\___/   ", console_width ) << "\n";
    std::cout << PHOENIX::CLIO::centerString( "|       . |     | . |_____| . |______ . |  \\_| . __|__ . _/   \\_ .", console_width ) << "\n\n";

    std::stringstream ss;

    // Program Description
    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BOLD << EscapeSequence::BLUE << "P" << EscapeSequence::GRAY << "aderborn " << EscapeSequence::BLUE << "H" << EscapeSequence::GRAY << "ighly " << EscapeSequence::BLUE << "O" << EscapeSequence::GRAY << "ptimized and " << EscapeSequence::BLUE << "E" << EscapeSequence::GRAY << "nergy efficient solver for two-dimensional" << EscapeSequence::RESET;
    std::cout << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width, "Paderborn Highly Optimized and Energy efficient solver for two-dimensional" ) << std::endl;
    ss.str( "" );
    ss.clear();

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BLUE << "N" << EscapeSequence::GRAY << "onlinear Schroedinger equations with " << EscapeSequence::BLUE << "I" << EscapeSequence::GRAY << "ntegrated e" << EscapeSequence::BLUE << "X" << EscapeSequence::GRAY << "tensions" << EscapeSequence::RESET;
    std::cout << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width, "Nonlinear Schroedinger equations with Integrated Xtensions" ) << std::endl;
    ss.str( "" );
    ss.clear();

    // Version Information
    ss << "Version: " << EscapeSequence::BOLD << EscapeSequence::BLUE << PHOENIX_VERSION << EscapeSequence::RESET;
    std::cout << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width, "Version: " + std::string( PHOENIX_VERSION ) ) << std::endl;
    //std::cout << PHOENIX::CLIO::centerString( "https://github.com/Schumacher-Group-UPB/PHOENIX", console_width ) << std::endl;

    // Citation Information
    std::cout << "\n" << PHOENIX::CLIO::fillLine( console_width, minor_seperator ) << "\n"; // Horizontal Separator
    ss.str( "" );
    ss.clear();

    // Citation Message
    ss << "If you use this program, please cite the repository using: " << EscapeSequence::RESET;
    std::cout << EscapeSequence::BOLD << EscapeSequence::GRAY << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width ) << std::endl;
    ss.str( "" );
    ss.clear();

    ss << "Bauch, D., Schade, R., Wingenbach, J., and Schumacher, S.";
    std::cout << EscapeSequence::ORANGE << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width ) << EscapeSequence::RESET << std::endl;
    ss.str( "" );
    ss.clear();
    ss << "PHOENIX: A High-Performance Solver for the Gross-Pitaevskii Equation [Computer software].";
    std::cout << EscapeSequence::ORANGE << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width ) << EscapeSequence::RESET << std::endl;
    ss.str( "" );
    ss.clear();
    ss << "https://github.com/Schumacher-Group-UPB/PHOENIX";
    std::cout << EscapeSequence::ORANGE << PHOENIX::CLIO::centerStringRaw( ss.str(), console_width ) << EscapeSequence::RESET << std::endl;
}

// ---------------------------------------------------------------------------
// --help / --helpVerbose / --markdown
// ---------------------------------------------------------------------------
// One renderer over one table. Every CLI flag is a ParameterRegistry entry; the
// registry parses (applyParametersFromArgv), drives the GUI editor, backs config
// load and timeline replay, and documents. Adding a flag means adding one entry
// there and nothing here.
//
// This replaced a hand-written `arguments` map that documented ~35 flags and a
// second loop that dumped the registry: neither list was complete, so a reader
// had to union them and an author had to remember both. (The file's own TODO
// asked for this: "arginfo weg, map von map".)

namespace {

// "--gammaC, --gamma_C, --gammac" — canonical key first, then the aliases, which
// the registry stores space-separated without their dashes.
std::string flagNames( const PHOENIX::ParameterDescriptor& d ) {
    std::string out = d.cli_key ? d.cli_key : "";
    if ( !d.aliases || !*d.aliases ) return out;
    const std::string prefix = d.is_flag || ( d.cli_key && d.cli_key[0] == '-' && d.cli_key[1] != '-' ) ? "-" : "--";
    std::istringstream iss( d.aliases );
    std::string alias;
    while ( iss >> alias )
        out += ", " + prefix + alias;
    return out;
}

// The "Inputs" column: an explicit signature when the flag takes something other
// than one scalar, else the plain type label.
std::string inputSignature( const PHOENIX::ParameterDescriptor& d ) {
    if ( d.arg_signature && *d.arg_signature ) return d.arg_signature;
    return PHOENIX::paramTypeName( d.type );
}

// "Default is <value><unit>", from default_fn, else the live getter, else the
// static default_text. Empty when the flag has no meaningful default.
std::string defaultText( const PHOENIX::ParameterDescriptor& d, PHOENIX::SystemParameters& sys ) {
    std::string value;
    if ( d.default_fn ) {
        value = d.default_fn( sys );
    } else if ( d.get ) {
        const PHOENIX::ParamValue v = d.get( sys );
        if ( const auto* r = std::get_if<PHOENIX::Type::real>( &v ) ) {
            std::ostringstream oss;
            oss << std::scientific << std::setprecision( 6 ) << *r;
            value = oss.str();
        } else if ( const auto* b = std::get_if<bool>( &v ) ) {
            value = *b ? "true" : "false";
        } else {
            value = PHOENIX::paramValueToString( v );
        }
    } else if ( d.default_text ) {
        value = d.default_text;
    }
    if ( value.empty() ) return "";
    return "Default is '" + value + "'" + ( d.unit ? d.unit : "" );
}

// Annotations that only matter to someone editing at runtime.
std::string flagNotes( const PHOENIX::ParameterDescriptor& d ) {
    std::string s;
    if ( d.requires_restart ) s += " (restart required)";
    if ( d.multi_value ) s += " (multi-value)";
    if ( d.gpu_only ) s += " (GPU builds only)";
    if ( d.cpu_only ) s += " (CPU builds only)";
    return s;
}

// Split on '\n' without pulling in <ranges> gymnastics at every call site.
std::vector<std::string> splitLines( const std::string& s ) {
    std::vector<std::string> out;
    std::string line;
    std::istringstream iss( s );
    while ( std::getline( iss, line ) ) out.push_back( line );
    return out;
}

// The compiled-in backends and the devices each of them can see, one block per
// backend, in that backend's accent colour (CUDA green, Vulkan red — declared
// once in BackendRegistry, not switched on here).
//
// Shared by --help and the startup capability report: "which devices can this
// binary actually use" is the same question in both places, and answering it
// twice is how the two drift apart. `device_hint` is the run's --gpu index, so
// the [selected] marker names the device the run would really pick — which for
// Vulkan is not always the requested index (see VK::selectDevice).
void printBackendDevices( int device_hint ) {
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        const std::string& accent = *b.accent_color;
        const int n_devices = PHOENIX::Compute::Device::count( b.name );

        std::cout << accent << EscapeSequence::BOLD << b.display_name << EscapeSequence::RESET;
        if ( n_devices <= 0 ) {
            std::cout << " devices: none available" << std::endl;
            continue;
        }
        std::cout << " devices:" << std::endl;

        const int selected = PHOENIX::Compute::Device::selected( b.name, device_hint );
        for ( int i = 0; i < n_devices; i++ ) {
            const auto info = PHOENIX::Compute::Device::info( b.name, i );
            std::cout << "  " << accent << i << " - " << info.name << EscapeSequence::RESET
                      << " (" << info.description << ")"
                      << ( i == selected ? "  [selected]" : "" ) << std::endl;
        }
    }
}

} // namespace

void PHOENIX::SystemParameters::printHelp( bool verbose, bool markdown ) {
    const size_t L1 = std::min<size_t>( 0.3 * console_width - 1, 50 );
    const size_t L2 = std::min<size_t>( 0.3 * console_width - 1, 50 );
    const size_t L3 = console_width - 15 - L2 - L1;

    // Every CLI-reachable entry, deduplicated by key (--rkvdt is registered twice,
    // once per value) and kept in registry order within each category.
    std::vector<const ParameterDescriptor*> entries;
    {
        std::set<std::string> seen;
        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.cli_arg || !d.cli_key ) continue;
            if ( !seen.insert( d.cli_key ).second ) continue;
            entries.push_back( &d );
        }
    }
    const ParamCategory kOrder[] = { ParamCategory::Files,     ParamCategory::Time,     ParamCategory::Numerics,
                                     ParamCategory::Physics,   ParamCategory::SIScaling, ParamCategory::Solver,
                                     ParamCategory::Output,    ParamCategory::Envelope, ParamCategory::Modes,
                                     ParamCategory::Misc };

    if ( markdown ) {
        std::cout << "# PHOENIX command line reference\n\n";
        std::cout << "Generated from `ParameterRegistry` (include/system/parameter_registry.hpp).\n\n";
        for ( ParamCategory cat : kOrder ) {
            bool header = false;
            for ( const auto* d : entries ) {
                if ( d->category != cat ) continue;
                if ( !header ) {
                    std::cout << "\n## " << categoryTitle( cat ) << "\n\n";
                    std::cout << "| Option | Inputs | Description | Default |\n|---|---|---|---|\n";
                    header = true;
                }
                std::string desc = d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" );
                desc += flagNotes( *d );
                // Pipes would break the table; the descriptions have none today,
                // but escape defensively rather than emit a corrupt table later.
                for ( auto& c : desc )
                    if ( c == '|' ) c = '/';
                std::string def = defaultText( *d, *this );
                std::cout << "| `" << flagNames( *d ) << "` | `" << inputSignature( *d ) << "` | " << desc << " | "
                          << ( def.empty() ? "" : def ) << " |\n";
            }
        }
        std::cout << std::endl;
        return;
    }

    print_name();
    std::cout << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << "\n";

    std::cout << "Device kernels run with " << EscapeSequence::UNDERLINE << EscapeSequence::YELLOW
              << DSL::precisionCeilingName( precision ) << EscapeSequence::RESET << " precision.\n";
    if ( !verbose )
        std::cout << "Pass " << EscapeSequence::BOLD << "--helpVerbose" << EscapeSequence::RESET << " (or -hv) for the long descriptions, "
                  << EscapeSequence::BOLD << "--markdown" << EscapeSequence::RESET << " (or -mk) for a Markdown table.\n";

    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << EscapeSequence::RESET << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "Option", "Inputs", "Description\n", L1, L2, L3 ) << std::endl;
    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::fillLine( console_width, minor_seperator ) << EscapeSequence::RESET << std::endl;

    for ( ParamCategory cat : kOrder ) {
        bool header = false;
        bool first_in_section = true;
        for ( const auto* d : entries ) {
            if ( d->category != cat ) continue;
            if ( !header ) {
                std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::unifyLength( categoryTitle( cat ), "", "", L1, L2, L3 )
                          << EscapeSequence::RESET << std::endl;
                header = true;
            }
            if ( !first_in_section )
                std::cout << PHOENIX::CLIO::fillLine( console_width, seperator ) << std::endl;
            first_in_section = false;

            // Row 1: names | inputs | description (+ notes, + default).
            const std::string body = verbose && d->details ? d->details
                                                           : ( d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" ) );
            const std::vector<std::string> desc_lines = splitLines( body );
            const std::string def = defaultText( *d, *this );

            bool first_line = true;
            for ( const std::string& line : desc_lines ) {
                if ( first_line ) {
                    std::string head = line;
                    head += flagNotes( *d );
                    if ( !def.empty() ) head += ( head.empty() || head.back() == '.' ? " " : ". " ) + def;
                    std::cout << PHOENIX::CLIO::unifyLength( flagNames( *d ), inputSignature( *d ), head, L1, L2, L3 ) << std::endl;
                    first_line = false;
                } else {
                    std::cout << PHOENIX::CLIO::unifyLength( "", "", line, L1, L2, L3 ) << std::endl;
                }
            }

            // The iterator list is generated, not stored — it depends on which
            // solvers registered themselves.
            if ( d->cli_key && std::string( d->cli_key ) == "--iterator" ) {
                std::cout << PHOENIX::CLIO::unifyLength( "", "", "Available:", L1, L2, L3 ) << std::endl;
                for ( auto& [key, info] : PHOENIX::IteratorInfoRegistry::registry() )
                    std::cout << PHOENIX::CLIO::unifyLength( "", "", key + ": " + std::string( info.description ) +
                                                                        ( info.is_adaptive ? ( " (" + EscapeSequence::ORANGE + "adaptive" + EscapeSequence::RESET + ")" )
                                                                                           : ( " (" + EscapeSequence::YELLOW + "fixed" + EscapeSequence::RESET + ")" ) ),
                                                            L1, L2, L3 )
                              << std::endl;
            }

            // Keyword sub-rows for the flags that take a trailing keyword block.
            if ( d->sub_rows ) {
                for ( const std::string& row : splitLines( d->sub_rows ) ) {
                    const auto tab = row.find( '\t' );
                    if ( tab == std::string::npos ) continue;
                    std::cout << PHOENIX::CLIO::unifyLength( "", row.substr( 0, tab ), row.substr( tab + 1 ), L1, L2, L3 ) << std::endl;
                }
            }

            if ( d->examples ) {
                for ( const std::string& ex : splitLines( d->examples ) )
                    std::cout << EscapeSequence::GRAY << PHOENIX::CLIO::unifyLength( "", "", "Example: " + ex, L1, L2, L3 )
                              << EscapeSequence::RESET << std::endl;
            }
        }
        if ( header )
            std::cout << PHOENIX::CLIO::fillLine( console_width, minor_seperator ) << std::endl;
    }

    // What this binary can actually run on. The parameter table documents
    // --backend and --gpu as "a name" and "an index"; without this the reader has
    // no way to learn which names and indices are valid on THIS machine, which is
    // exactly what they came to --help for.
    if ( !markdown ) {
        std::cout << PHOENIX::CLIO::fillLine( console_width, minor_seperator ) << std::endl;
        std::cout << EscapeSequence::BOLD << "Available compute devices" << EscapeSequence::RESET
                  << "  (select with --backend <name> --gpu <index>)" << std::endl;
        printBackendDevices( cuda_device );
    }

    std::cout << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << std::endl;
}

void PHOENIX::SystemParameters::printCapabilities() {
    const size_t L1 = std::min<size_t>( 0.3 * console_width - 1, 50 );
    const size_t L2 = std::min<size_t>( 0.3 * console_width - 1, 50 );
    const size_t L3 = console_width - 15 - L2 - L1;

    std::cout << PHOENIX::CLIO::fillLine( console_width, minor_seperator ) << std::endl;
    std::cout << "Backend Capabilities:" << std::endl;
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        const bool active = ( backend == b.name );
        std::cout << PHOENIX::CLIO::unifyLength( b.name, PHOENIX::BackendRegistry::precisionString( b ),
                                                 std::string( b.display_name ) + ( active ? " (active)" : "" ),
                                                 L1, L2, L3 ) << std::endl;
    }

    printBackendDevices( cuda_device );

    // Per backend, because the answer differs: cuRAND is a CUDA library with no
    // Vulkan equivalent, so offering it under Vulkan would be a dead end.
    for ( const auto& b : PHOENIX::BackendRegistry::all() )
        std::cout << b.display_name << " RNG engines: "
                  << PHOENIX::BackendRegistry::rngEngineNames( b.name ) << std::endl;
    std::cout << PHOENIX::CLIO::fillLine( console_width, minor_seperator ) << std::endl;
}

void PHOENIX::SystemParameters::printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total ) {
    print_name();
    const int l = 35;

    // Print Header
    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << EscapeSequence::RESET << std::endl;
    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::centerString( " Parameters ", console_width, '-' ) << EscapeSequence::RESET << std::endl;

    // Grid Configuration
    std::cout << PHOENIX::CLIO::unifyLength( "Grid Configuration", "---", "---", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "N", std::to_string( p.N_c ) + ", " + std::to_string( p.N_r ), "", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "N^2", std::to_string( p.N_c * p.N_r ), "", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "Subgrids", std::to_string( p.subgrids_columns ) + ", " + std::to_string( p.subgrids_rows ), "", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "Total Subgrids", std::to_string( p.subgrids_columns * p.subgrids_rows ), "", l, l, l, " " ) << std::endl;

    // Subgrid Overhead
    const double subgrid_overhead = ( ( p.subgrid_N_r + 2.0 * p.halo_size ) * ( p.subgrid_N_c + 2 * p.halo_size ) * ( p.subgrids_columns * p.subgrids_rows ) / ( p.N_r * p.N_c ) - 1.0 ) * 100.0;
    std::cout << PHOENIX::CLIO::unifyLength( "Subgrid Overhead", std::to_string( subgrid_overhead ), "%", l, l, l, " " ) << std::endl;

    // Grid Dimensions
    std::cout << PHOENIX::CLIO::unifyLength( "Lx", PHOENIX::CLIO::to_str( p.L_x ), "mum", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "Ly", PHOENIX::CLIO::to_str( p.L_y ), "mum", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "dx", PHOENIX::CLIO::to_str( p.dx ), "mum", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "dy", PHOENIX::CLIO::to_str( p.dx ), "mum", l, l, l, " " ) << std::endl;

    // System Configuration
    std::cout << PHOENIX::CLIO::unifyLength( "System Configuration", "---", "---", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "tmax", PHOENIX::CLIO::to_str( t_max ), "ps", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "dt", PHOENIX::CLIO::to_str( p.dt ), "ps", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "gamma_c", PHOENIX::CLIO::to_str( p.gamma_c ), "ps^-1", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "gamma_r", PHOENIX::CLIO::to_str( p.gamma_r ), "ps^-1", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "g_c", PHOENIX::CLIO::to_str( p.g_c ), "eV mum^2", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "g_r", PHOENIX::CLIO::to_str( p.g_r ), "eV mum^2", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "g_pm", PHOENIX::CLIO::to_str( p.g_pm ), "eV mum^2", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "R", PHOENIX::CLIO::to_str( p.R ), "ps^-1 mum^-2", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "delta_LT", PHOENIX::CLIO::to_str( p.delta_LT ), "eV", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "m_eff", PHOENIX::CLIO::to_str( p.m_eff ), "", l, l, l, " " ) << std::endl;
    std::cout << PHOENIX::CLIO::unifyLength( "h_bar_s", PHOENIX::CLIO::to_str( p.h_bar_s ), "", l, l, l, " " ) << std::endl;

    // Boundary Conditions
    std::cout << "Boundary Condition: " << ( p.periodic_boundary_x ? "Periodic" : "Zero" ) << "(x):" << ( p.periodic_boundary_y ? "Periodic" : "Zero" ) << "(y)" << std::endl;

    // Envelopes
    std::cout << PHOENIX::CLIO::centerString( " Envelope Functions ", console_width, '-' ) << std::endl;
    if ( pulse.size() > 0 )
        std::cout << "Pulse Envelopes:\n" << pulse.toString();
    if ( pump.size() > 0 )
        std::cout << "Pump Envelopes:\n" << pump.toString();
    if ( potential.size() > 0 )
        std::cout << "Potential Envelopes:\n" << potential.toString();
    if ( fft_mask.size() > 0 )
        std::cout << "FFT Mask Envelopes:\n" << fft_mask.toString();
    if ( initial_state.size() > 0 )
        std::cout << "Initial State Envelopes:\n" << initial_state.toString();

    // Runtime Statistics
    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::centerString( " Runtime Statistics ", console_width, '-' ) << EscapeSequence::RESET << std::endl;
    double total = PHOENIX::TimeIt::totalRuntime();
    std::cout << "Total Runtime: " << total << " s --> " << ( total / p.t * 1E3 ) << " ms/ps --> " << ( p.t / total ) << " ps/s --> " << ( total / iteration ) * 1e6 << " mus/it" << std::endl;

    // Additional Information
    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::centerString( " Infos ", console_width, '-' ) << EscapeSequence::RESET << std::endl;
    auto available_iterators = PHOENIX::IteratorInfoRegistry::registry();
    std::cout << "Calculations done using the '" << iterator << " - " << available_iterators.at( iterator ).description << "' solver" << std::endl;
    if ( use_adaptive_timestep ) {
        std::cout << " = Tolerance used: " << tolerance << std::endl;
        std::cout << " = dt_max used: " << dt_max << std::endl;
        std::cout << " = dt_min used: " << dt_min << std::endl;
    } else {
        std::cout << " = Fixed timestep used: " << p.dt << std::endl;
    }

    std::cout << "Calculated until t = " << p.t << "ps" << std::endl;
    if ( fft_mask.size() > 0 )
        std::cout << "Applying FFT every " << fft_every << " ps" << std::endl;
    std::cout << "Output variables and plots every " << output_every << " ps" << std::endl;
    std::cout << "Total allocated space for Device Matrices: " << DeviceMatrixBase::global_total_device_mb_max << " MB." << std::endl;
    std::cout << "Total allocated space for Host Matrices: " << DeviceMatrixBase::global_total_host_mb_max << " MB." << std::endl;
    std::cout << "Random Seed: " << random_seed << std::endl;
    std::cout << "RNG Engine: " << rng_engine << std::endl;

    // Precision and Device Info
    std::cout << "Device kernels run with " << EscapeSequence::UNDERLINE << EscapeSequence::BLUE
              << DSL::precisionCeilingName( precision ) << EscapeSequence::RESET << " precision.\n";

    // The active backend describes its own device. Nothing here knows what a
    // "device" is beyond a name and some label/value pairs, which is why the
    // Vulkan run reports Vulkan facts (API version, workgroup limits) rather
    // than being forced into CUDA's shape.
    const auto* caps = PHOENIX::BackendRegistry::find( backend );
    const auto& accent = *( caps ? caps->accent_color : &EscapeSequence::GREEN );
    const int device_index = PHOENIX::Compute::Device::selected( backend, cuda_device );
    const auto device_info = PHOENIX::Compute::Device::info( backend, device_index );

    std::cout << "Device Used: " << accent << EscapeSequence::BOLD << device_info.name
              << EscapeSequence::RESET << std::endl;
    for ( const auto& [label, value] : device_info.details )
        std::cout << "  " << label << ": " << value << std::endl;

    // Footer
    std::cout << EscapeSequence::BOLD << PHOENIX::CLIO::fillLine( console_width, '=' ) << EscapeSequence::RESET << std::endl;
}

double _PHOENIX_last_output_time = 0.;

void PHOENIX::SystemParameters::printCMD( double complete_duration, double complete_iterations ) {
    // TODO: non-cmd mode where progress is output in an easily parseable format

    // Limit output frequency to once every 0.25 seconds
    if ( std::time( nullptr ) - _PHOENIX_last_output_time < 0.25 ) {
        return;
    }

    // Hide the cursor during output
    std::cout << EscapeSequence::HIDE_CURSOR;
    std::cout << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << std::endl;

    // Print current simulation time and timestep
    std::cout << "    T = " << int( p.t ) << "ps - dt = " << std::setprecision( 2 ) << p.dt << "ps\n";

    // Display progress bar for p.t/t_max
    std::cout << "    Progress: " << PHOENIX::CLIO::createProgressBar( p.t, t_max, console_width - 30 ) << "\n";

    // Determine if the system uses stochastic evaluation
    bool evaluate_stochastic = evaluateStochastic();
    std::cout << "    Current System: " << ( use_twin_mode ? "TE/TM" : "Scalar" ) << " - " << ( evaluate_stochastic ? "With Stochastic" : "No Stochastic" ) << "\n";

    // Display runtime and estimated time remaining
    std::cout << "    Runtime: " << int( complete_duration ) << "s, remaining: " << int( complete_duration * ( t_max - p.t ) / p.t ) << "s\n";

    // Display time metrics
    std::cout << "    Time per ps: " << complete_duration / p.t << "s/ps-  " << std::setprecision( 3 ) << p.t / complete_duration << "ps/s-  " << complete_iterations / complete_duration << "it/s\n";

    // Print bottom separator line
    std::cout << PHOENIX::CLIO::fillLine( console_width, major_seperator ) << std::endl;

    // Move cursor up to overwrite the previous output
    std::cout << EscapeSequence::LINE_UP << EscapeSequence::LINE_UP << EscapeSequence::LINE_UP << EscapeSequence::LINE_UP << EscapeSequence::LINE_UP << EscapeSequence::LINE_UP << EscapeSequence::LINE_UP;

    // Update the last output time
    _PHOENIX_last_output_time = std::time( nullptr );
}

void PHOENIX::SystemParameters::finishCMD() {
    std::cout << "\n\n\n\n\n\n\n" << EscapeSequence::SHOW_CURSOR;
}
