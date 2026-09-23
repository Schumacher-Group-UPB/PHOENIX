#include <ctime>
#include <iomanip>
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
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/timeit.hpp"
#include "solver/iterator_info.hpp"
#include "system/definition/active_system.hpp"
#include "backend/backend.hpp"
// No backend headers and no <cuda_runtime.h>: every device fact printed here
// comes from the active backend through the Compute::Device seam, so this file
// does not have to be recompiled — or even to compile at all — per backend.
#include "compute/device.hpp"
#include "omp.h"

#ifndef PHOENIX_VERSION
    #define PHOENIX_VERSION "unknown"
#endif

static char major_seperator = '=';
static char minor_seperator = '-';
static char seperator = '.';

// Layout width for the presentation blocks: the terminal width minus the gutter
// print::print() prepends to every line, so a full-width separator stays on one
// line once the gutter is added. A function, not a static, so a late --cli width
// still applies.
static size_t content_width() {
    const size_t full   = ( size_t )PHOENIX::print::width();
    const size_t gutter = PHOENIX::print::prefixWidth();
    return full > gutter ? full - gutter : 40;
}

void print_name() {
    std::ostringstream os;

    os << PHOENIX::print::fillLine( content_width(), major_seperator ) << "\n";
    os << "\n";

    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( " _____    _     _    _____    _______   __   _   _____   _     _  ", content_width() ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( "|_____]   |_____|   |     |   |______   | \\  |     |      \\___/   ", content_width() ) << "\n";
    os << EscapeSequence::ORANGE << EscapeSequence::BOLD << PHOENIX::print::centerString( "|       . |     | . |_____| . |______ . |  \\_| . __|__ . _/   \\_ .", content_width() ) << "\n";
    os << "\n";

    std::stringstream ss;

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BOLD << EscapeSequence::BLUE << "P" << EscapeSequence::GRAY << "aderborn " << EscapeSequence::BLUE << "H" << EscapeSequence::GRAY << "ighly " << EscapeSequence::BLUE << "O" << EscapeSequence::GRAY << "ptimized and " << EscapeSequence::BLUE << "E" << EscapeSequence::GRAY << "nergy efficient solver for two-dimensional" << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), content_width(), "Paderborn Highly Optimized and Energy efficient solver for two-dimensional" ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << EscapeSequence::RESET << EscapeSequence::UNDERLINE << EscapeSequence::BLUE << "N" << EscapeSequence::GRAY << "onlinear Schroedinger equations with " << EscapeSequence::BLUE << "I" << EscapeSequence::GRAY << "ntegrated e" << EscapeSequence::BLUE << "X" << EscapeSequence::GRAY << "tensions" << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), content_width(), "Nonlinear Schroedinger equations with Integrated Xtensions" ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "Version: " << EscapeSequence::BOLD << EscapeSequence::BLUE << PHOENIX_VERSION << EscapeSequence::RESET;
    os << PHOENIX::print::centerStringRaw( ss.str(), content_width(), "Version: " + std::string( PHOENIX_VERSION ) ) << "\n";

    os << "\n" << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "If you use this program, please cite the repository using: " << EscapeSequence::RESET;
    os << EscapeSequence::BOLD << EscapeSequence::GRAY << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << "\n";
    ss.str( "" );
    ss.clear();

    ss << "Bauch, D., Schade, R., Wingenbach, J., and Schumacher, S.";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << EscapeSequence::RESET << "\n";
    ss.str( "" );
    ss.clear();
    ss << "PHOENIX: A High-Performance Solver for the Gross-Pitaevskii Equation [Computer software].";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << EscapeSequence::RESET << "\n";
    ss.str( "" );
    ss.clear();
    ss << "https://github.com/Schumacher-Group-UPB/PHOENIX";
    os << EscapeSequence::ORANGE << PHOENIX::print::centerStringRaw( ss.str(), content_width() ) << EscapeSequence::RESET << "\n";

    PHOENIX::print::print( os.str() );
}

// One renderer over one table. Every CLI flag is a ParameterRegistry entry; the
// registry parses (applyParametersFromArgv), drives the GUI editor, backs config
// load and timeline replay, and documents. Adding a flag means adding one entry
// there and nothing here.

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
std::string backendDevicesText( int device_hint ) {
    std::ostringstream os;
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        const std::string& accent = *b.accent_color;
        const int n_devices = PHOENIX::Compute::Device::count( b.name );

        os << accent << EscapeSequence::BOLD << b.display_name << EscapeSequence::RESET;
        if ( n_devices <= 0 ) {
            os << " devices: none available\n";
            continue;
        }
        os << " devices:\n";

        const int selected = PHOENIX::Compute::Device::selected( b.name, device_hint );
        for ( int i = 0; i < n_devices; i++ ) {
            const auto info = PHOENIX::Compute::Device::info( b.name, i );
            os << "  " << accent << i << " - " << info.name << EscapeSequence::RESET
               << " (" << info.description << ")"
               << ( i == selected ? "  [selected]" : "" ) << "\n";
        }
    }
    return os.str();
}

} // namespace

void PHOENIX::SystemParameters::printHelp( bool verbose, bool markdown ) {
    const size_t L1 = std::min<size_t>( 0.3 * content_width() - 1, 50 );
    const size_t L2 = std::min<size_t>( 0.3 * content_width() - 1, 50 );
    const size_t L3 = content_width() - 15 - L2 - L1;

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
    const ParamCategory kOrder[] = { ParamCategory::System,    ParamCategory::Files,     ParamCategory::Time,
                                     ParamCategory::Numerics,  ParamCategory::Physics,   ParamCategory::SIScaling,
                                     ParamCategory::Solver,    ParamCategory::Output,    ParamCategory::Envelope,
                                     ParamCategory::Modes,     ParamCategory::Misc };

    // The system section header names the selected definition; the generic
    // category title would only say "System parameters".
    const auto sectionTitle = []( ParamCategory c ) -> std::string {
        if ( c == ParamCategory::System )
            return "System: " + System::activeDocument().name;
        return categoryTitle( c );
    };

    if ( markdown ) {
        std::ostringstream os;
        os << "# PHOENIX command line reference\n\n";
        os << "Generated from `ParameterRegistry` (include/system/parameter_registry.hpp).\n\n";
        for ( ParamCategory cat : kOrder ) {
            bool header = false;
            for ( const auto* d : entries ) {
                if ( d->category != cat ) continue;
                if ( !header ) {
                    os << "\n## " << sectionTitle( cat ) << "\n\n";
                    os << "| Option | Inputs | Description | Default |\n|---|---|---|---|\n";
                    header = true;
                }
                std::string desc = d->tooltip ? d->tooltip : ( d->display_name ? d->display_name : "" );
                desc += flagNotes( *d );
                // Pipes would break the table; the descriptions have none today,
                // but escape defensively rather than emit a corrupt table later.
                for ( auto& c : desc )
                    if ( c == '|' ) c = '/';
                std::string def = defaultText( *d, *this );
                os << "| `" << flagNames( *d ) << "` | `" << inputSignature( *d ) << "` | " << desc << " | "
                   << ( def.empty() ? "" : def ) << " |\n";
            }
        }
        os << "\n";
        PHOENIX::print::raw( os.str() );
        return;
    }

    print_name();

    std::ostringstream os;
    os << PHOENIX::print::fillLine( content_width(), major_seperator ) << "\n";

    os << "Device kernels run with " << EscapeSequence::UNDERLINE << EscapeSequence::YELLOW
       << DSL::precisionCeilingName( precision ) << EscapeSequence::RESET << " precision.\n";
    if ( !verbose )
        os << "Pass " << EscapeSequence::BOLD << "--helpVerbose" << EscapeSequence::RESET << " (or -hv) for the long descriptions, "
           << EscapeSequence::BOLD << "--markdown" << EscapeSequence::RESET << " (or -mk) for a Markdown table.\n";

    os << EscapeSequence::BOLD << PHOENIX::print::fillLine( content_width(), major_seperator ) << EscapeSequence::RESET << "\n";
    os << PHOENIX::print::unifyLength( "Option", "Inputs", "Description\n", L1, L2, L3 ) << "\n";
    os << EscapeSequence::BOLD << PHOENIX::print::fillLine( content_width(), minor_seperator ) << EscapeSequence::RESET << "\n";

    for ( ParamCategory cat : kOrder ) {
        bool header = false;
        bool first_in_section = true;
        for ( const auto* d : entries ) {
            if ( d->category != cat ) continue;
            if ( !header ) {
                os << EscapeSequence::BOLD << PHOENIX::print::unifyLength( sectionTitle( cat ), "", "", L1, L2, L3 )
                   << EscapeSequence::RESET << "\n";
                header = true;
            }
            if ( !first_in_section )
                os << PHOENIX::print::fillLine( content_width(), seperator ) << "\n";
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
                    os << PHOENIX::print::unifyLength( flagNames( *d ), inputSignature( *d ), head, L1, L2, L3 ) << "\n";
                    first_line = false;
                } else {
                    os << PHOENIX::print::unifyLength( "", "", line, L1, L2, L3 ) << "\n";
                }
            }

            // The iterator list is generated, not stored — it depends on which
            // solvers registered themselves. SSFM is hidden when the active
            // system declares no SSFM kernel blocks. Shown under --solver.
            if ( d->cli_key && std::string( d->cli_key ) == "--solver" ) {
                os << PHOENIX::print::unifyLength( "", "", "Available:", L1, L2, L3 ) << "\n";
                const bool ssfm_ok = PHOENIX::System::activeDocument().hasSsfm();
                for ( auto& [key, info] : PHOENIX::IteratorInfoRegistry::registry() ) {
                    if ( key == "SSFM" && !ssfm_ok ) continue;
                    os << PHOENIX::print::unifyLength( "", "", key + ": " + std::string( info.description ) +
                                                                        ( info.is_adaptive ? ( " (" + EscapeSequence::ORANGE + "adaptive" + EscapeSequence::RESET + ")" )
                                                                                           : ( " (" + EscapeSequence::YELLOW + "fixed" + EscapeSequence::RESET + ")" ) ),
                                                       L1, L2, L3 )
                       << "\n";
                }
            }

            // `--envelope` is generic; the slot names it accepts are the declared
            // `& envelope` matrices of the active system document.
            if ( d->cli_key && std::string( d->cli_key ) == "--envelope" ) {
                const auto& doc = PHOENIX::System::activeDocument();
                const std::vector<int> envs = doc.envelopeMatrices();
                if ( !envs.empty() ) {
                    os << PHOENIX::print::unifyLength( "", "", "Declared slots:", L1, L2, L3 ) << "\n";
                    for ( const int mi : envs )
                        os << PHOENIX::print::unifyLength( "", doc.matrices[(std::size_t)mi].name, "spatial + temporal", L1, L2, L3 ) << "\n";
                }
            }

            // Keyword sub-rows for the flags that take a trailing keyword block.
            if ( d->sub_rows ) {
                for ( const std::string& row : splitLines( d->sub_rows ) ) {
                    const auto tab = row.find( '\t' );
                    if ( tab == std::string::npos ) continue;
                    os << PHOENIX::print::unifyLength( "", row.substr( 0, tab ), row.substr( tab + 1 ), L1, L2, L3 ) << "\n";
                }
            }

            if ( d->examples ) {
                for ( const std::string& ex : splitLines( d->examples ) )
                    os << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "", "", "Example: " + ex, L1, L2, L3 )
                       << EscapeSequence::RESET << "\n";
            }
        }
        if ( header )
            os << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    }

    // What this binary can actually run on. The parameter table documents
    // --backend and --gpu as "a name" and "an index"; without this the reader has
    // no way to learn which names and indices are valid on THIS machine, which is
    // exactly what they came to --help for.
    if ( !markdown ) {
        os << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
        os << EscapeSequence::BOLD << "Available compute devices" << EscapeSequence::RESET
           << "  (select with --backend <name> --gpu <index>)\n";
        os << backendDevicesText( cuda_device );
    }

    os << PHOENIX::print::fillLine( content_width(), major_seperator ) << "\n";
    PHOENIX::print::print( os.str() );
}

void PHOENIX::SystemParameters::printCapabilities() {
    const size_t L1 = std::min<size_t>( 0.3 * content_width() - 1, 50 );
    const size_t L2 = std::min<size_t>( 0.3 * content_width() - 1, 50 );
    const size_t L3 = content_width() - 15 - L2 - L1;

    std::ostringstream os;
    os << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    os << "Backend Capabilities:\n";
    for ( const auto& b : PHOENIX::BackendRegistry::all() ) {
        const bool active = ( backend == b.name );
        os << PHOENIX::print::unifyLength( b.name, PHOENIX::BackendRegistry::precisionString( b ),
                                           std::string( b.display_name ) + ( active ? " (active)" : "" ),
                                           L1, L2, L3 )
           << "\n";
    }

    os << backendDevicesText( cuda_device );

    // Per backend, because the answer differs: cuRAND is a CUDA library with no
    // Vulkan equivalent, so offering it under Vulkan would be a dead end.
    for ( const auto& b : PHOENIX::BackendRegistry::all() )
        os << b.display_name << " RNG engines: " << PHOENIX::BackendRegistry::rngEngineNames( b.name ) << "\n";
    os << PHOENIX::print::fillLine( content_width(), minor_seperator ) << "\n";
    PHOENIX::print::print( os.str() );
}

void PHOENIX::SystemParameters::printSummary( std::map<std::string, std::vector<double>> timeit_times, std::map<std::string, double> timeit_times_total ) {
    print_name();
    const int l = 35;

    std::ostringstream os;

    os << EscapeSequence::BOLD << PHOENIX::print::fillLine( content_width(), major_seperator ) << EscapeSequence::RESET << "\n";
    os << EscapeSequence::BOLD << PHOENIX::print::centerString( " Parameters ", content_width(), '-' ) << EscapeSequence::RESET << "\n";

    os << PHOENIX::print::unifyLength( "Grid Configuration", "---", "---", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "N", std::to_string( p.N_c ) + ", " + std::to_string( p.N_r ), "", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "N^2", std::to_string( p.N_c * p.N_r ), "", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "Subgrids", std::to_string( p.subgrids_columns ) + ", " + std::to_string( p.subgrids_rows ), "", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "Total Subgrids", std::to_string( p.subgrids_columns * p.subgrids_rows ), "", l, l, l, " " ) << "\n";

    const double subgrid_overhead = ( ( p.subgrid_N_r + 2.0 * p.halo_size ) * ( p.subgrid_N_c + 2 * p.halo_size ) * ( p.subgrids_columns * p.subgrids_rows ) / ( p.N_r * p.N_c ) - 1.0 ) * 100.0;
    os << PHOENIX::print::unifyLength( "Subgrid Overhead", std::to_string( subgrid_overhead ), "%", l, l, l, " " ) << "\n";

    os << PHOENIX::print::unifyLength( "Lx", PHOENIX::CLIO::to_str( p.L_x ), "mum", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "Ly", PHOENIX::CLIO::to_str( p.L_y ), "mum", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "dx", PHOENIX::CLIO::to_str( p.dx ), "mum", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "dy", PHOENIX::CLIO::to_str( p.dx ), "mum", l, l, l, " " ) << "\n";

    os << PHOENIX::print::unifyLength( "System Configuration", "---", "---", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "tmax", PHOENIX::CLIO::to_str( t_max ), "ps", l, l, l, " " ) << "\n";
    os << PHOENIX::print::unifyLength( "dt", PHOENIX::CLIO::to_str( p.dt ), "ps", l, l, l, " " ) << "\n";
    // The declared system parameters, in declaration order: the summary must
    // describe the ACTIVE system, not the GP fields. Derived parameters are
    // solver-recomputed, so they are reported like base ones.
    for ( const PHOENIX::System::ParameterDecl& d : PHOENIX::System::activeDocument().params ) {
        if ( !hasSystemValue( d.name ) ) continue;
        const ParamValue v = systemValue( d.name );
        std::string text;
        if ( const auto* r = std::get_if<Type::real>( &v ) ) text = PHOENIX::CLIO::to_str( *r );
        else if ( const auto* i = std::get_if<int>( &v ) ) text = std::to_string( *i );
        else if ( const auto* b = std::get_if<bool>( &v ) ) text = *b ? "true" : "false";
        else if ( const auto* s = std::get_if<std::string>( &v ) ) text = *s;
        os << PHOENIX::print::unifyLength( d.name, text, d.unit, l, l, l, " " ) << "\n";
    }

    os << "Boundary Condition: " << ( p.periodic_boundary_x ? "Periodic" : "Zero" ) << "(x):" << ( p.periodic_boundary_y ? "Periodic" : "Zero" ) << "(y)\n";

    // Envelopes (one per declared `& envelope` matrix).
    os << PHOENIX::print::centerString( " Envelope Functions ", content_width(), '-' ) << "\n";
    for ( const System::EnvelopeSlot& s : envelope_registry.slots() ) {
        if ( !s.envelope || s.envelope->size() == 0 ) continue;
        os << s.name << " Envelopes:\n" << s.envelope->toString();
    }

    os << EscapeSequence::BOLD << PHOENIX::print::centerString( " Runtime Statistics ", content_width(), '-' ) << EscapeSequence::RESET << "\n";
    // The run's wall clock excludes the first output step (first-use JIT
    // compilation + warm-up), which is reported separately as preparation. The
    // steady rate is therefore derived from the steady window only.
    const double total      = PHOENIX::TimeIt::wallElapsed();
    const double prep       = PHOENIX::TimeIt::preparationSeconds();
    const double steady_sim = p.t - PHOENIX::TimeIt::wallStartSim();
    const double steady_iter = double( iteration ) - double( PHOENIX::TimeIt::wallStartIter() );
    os << "Preparation: " << prep << " s\n";
    os << "Total Runtime: " << total << " s";
    if ( total > 0.0 && steady_sim > 0.0 )
        os << " --> " << ( total / steady_sim * 1E3 ) << " ms/ps --> " << ( steady_sim / total ) << " ps/s";
    if ( total > 0.0 && steady_iter > 0.0 )
        os << " --> " << ( total / steady_iter ) * 1e6 << " mus/it";
    os << "\n";

    os << EscapeSequence::BOLD << PHOENIX::print::centerString( " Infos ", content_width(), '-' ) << EscapeSequence::RESET << "\n";
    auto available_iterators = PHOENIX::IteratorInfoRegistry::registry();
    os << "Calculations done using the '" << iterator << " - " << available_iterators.at( iterator ).description << "' solver\n";
    if ( use_adaptive_timestep ) {
        os << " = Tolerance used: " << tolerance << "\n";
        os << " = dt_max used: " << dt_max << "\n";
        os << " = dt_min used: " << dt_min << "\n";
    } else {
        os << " = Fixed timestep used: " << p.dt << "\n";
    }

    os << "Calculated until t = " << p.t << "ps\n";
    if ( use_fft_mask )
        os << "Applying FFT every " << fft_every << " ps\n";
    os << "Output variables and plots every " << output_every << " ps\n";
    os << "Total allocated space for Device Matrices: " << DeviceMatrixBase::global_total_device_mb_max << " MB.\n";
    os << "Total allocated space for Host Matrices: " << DeviceMatrixBase::global_total_host_mb_max << " MB.\n";
    os << "Random Seed: " << random_seed << "\n";
    os << "RNG Engine: " << rng_engine << "\n";

    os << "Device kernels run with " << EscapeSequence::UNDERLINE << EscapeSequence::BLUE
       << DSL::precisionCeilingName( precision ) << EscapeSequence::RESET << " precision.\n";

    // The active backend describes its own device. Nothing here knows what a
    // "device" is beyond a name and some label/value pairs, which is why the
    // Vulkan run reports Vulkan facts (API version, workgroup limits) rather
    // than being forced into CUDA's shape.
    const auto* caps = PHOENIX::BackendRegistry::find( backend );
    const auto& accent = *( caps ? caps->accent_color : &EscapeSequence::GREEN );
    const int device_index = PHOENIX::Compute::Device::selected( backend, cuda_device );
    const auto device_info = PHOENIX::Compute::Device::info( backend, device_index );

    os << "Device Used: " << accent << EscapeSequence::BOLD << device_info.name
       << EscapeSequence::RESET << "\n";
    for ( const auto& [label, value] : device_info.details )
        os << "  " << label << ": " << value << "\n";

    os << EscapeSequence::BOLD << PHOENIX::print::fillLine( content_width(), '=' ) << EscapeSequence::RESET << "\n";
    PHOENIX::print::print( os.str() );
}

void PHOENIX::SystemParameters::printCMD( double complete_duration, double complete_iterations, double t_start ) {
    // The print module owns the terminal: it decides (from --cli and whether
    // stdout is a TTY) between the live 5-line block, 10% milestone text,
    // JSON/plain records or nothing, and throttles the redraw itself. This
    // call site only supplies the numbers.
    //
    // `complete_duration`/`complete_iterations` describe the steady-state window
    // only: the first output step (first-use JIT compile + warm-up) is measured
    // separately as preparation and excluded, so the rate does not ramp.
    print::Stats stats;
    stats.t            = p.t;
    stats.t_max        = t_max;
    stats.runtime_s    = complete_duration;
    stats.iterations   = complete_iterations;
    stats.dt           = p.dt;
    // Sim time actually covered by the steady window, so the ETA uses the
    // steady rate rather than one measured from t = 0.
    const double steady_sim_elapsed = p.t - t_start;
    stats.remaining_s  = steady_sim_elapsed > 0.0 ? complete_duration * ( t_max - p.t ) / steady_sim_elapsed : 0.0;
    stats.it_per_s     = complete_duration > 0.0 ? complete_iterations / complete_duration : 0.0;
    stats.ms_per_iter  = complete_iterations > 0.0 ? complete_duration / complete_iterations * 1e3 : 0.0;
    stats.memory_mb    = (double)DeviceMatrixBase::global_total_device_mb_max;
    stats.iterator     = iterator;
    stats.system       = std::string( use_twin_mode ? "TE/TM" : "Scalar" )
                       + ( evaluateStochastic() ? " +stoch" : "" );
    stats.precision    = DSL::precisionCeilingName( precision );
    stats.backend      = backend;
    stats.grid         = std::to_string( p.N_c ) + "x" + std::to_string( p.N_r );
    print::progress( stats );
}

void PHOENIX::SystemParameters::finishCMD() {
    // Erase the live block (if any), restore the cursor and flush every log
    // line that was buffered while the block owned the terminal.
    print::endcli();
}
