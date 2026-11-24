/**
 * @file parse_analysis.cpp
 * @brief Clause parsers for the analysis tracks (`--trackPoint`, `--trackCut`, `--matrixStats`,
 * `--trackTopology`, `--trackMode`) and the observables declared by the active system.
 */

#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#include "analysis/vocabulary.hpp"
#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

using PHOENIX::cli::isBlockSeparator;

namespace {

/**
 * @brief Warns when a matrix declares an FFT filter mask but `--fft` was not given.
 * @param[in,out] sys [PHOENIX::SystemParameters&] Parameters whose envelope slots and FFT schedule are inspected.
 */
void warnOrphanFftMask( PHOENIX::SystemParameters& sys ) {
    auto envNonempty = [&]( const std::string& n ) {
        const PHOENIX::Envelope* e = sys.envelopeSlot( n );
        return e && e->size() > 0;
    };
    bool fft_mask_configured = false;
    for ( const PHOENIX::System::MatrixDecl& m : PHOENIX::System::activeDocument().matrices )
        if ( m.fft_mask && envNonempty( *m.fft_mask ) ) { fft_mask_configured = true; break; }
    if ( fft_mask_configured && !sys.fftScheduled() )
        PHOENIX::print::warn( "An FFT filter mask is configured but `--fft` was not given; the FFT filter is disabled. Add e.g. `--fft every 10 it`." );
}

/**
 * @brief Copies the observables declared by the active system into the analysis engine's list.
 * @param[in,out] sys [PHOENIX::SystemParameters&] Receives `analysis_observables` and sets `analysis_requested`.
 */
void loadDeclaredObservables( PHOENIX::SystemParameters& sys ) {
    sys.analysis_observables.clear();
    for ( const PHOENIX::System::ObservableDecl& o : PHOENIX::System::activeDocument().observables ) {
        PHOENIX::Analysis::ObservableSpec s;
        s.name       = o.name;
        s.reducer    = o.reducer;
        s.expression = o.expression;
        s.key        = o.key;
        s.every      = o.every;
        sys.analysis_observables.push_back( std::move( s ) );
    }
    if ( !sys.analysis_observables.empty() ) {
        sys.analysis_requested = true;
        PHOENIX::print::info( "Observables: " + std::to_string( sys.analysis_observables.size() )
                              + " declared by system '" + PHOENIX::System::activeDocument().name + "'" );
    }
}

/**
 * @brief Maps a `win` keyword value to its WindowFnType.
 * @param[in] name [const std::string&] `gauss`, `hann`, `blackman` or `flat`.
 * @param[out] type [int&] Receives the WindowFnType on success.
 * @return [bool] false for an unknown name, leaving @p type untouched.
 */
bool parseWindowFnName( const std::string& name, int& type ) {
    if ( name == "gaussian" ) { type = PHOENIX::Analysis::WindowFnGaussian; return true; }
    for ( std::size_t k = 0; k < PHOENIX::Analysis::kWindowFnNames.size(); ++k )
        if ( name == PHOENIX::Analysis::kWindowFnNames[k] ) { type = (int)k; return true; }
    return false;
}

/**
 * @brief Appends every `--trackPoint` clause of argv to @p tracks.
 * Warns and skips a clause that names no matrix.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] tracks [std::vector<PHOENIX::Analysis::PointTrackSpec>&] Receives one spec per accepted clause.
 * @return [bool] true when at least one spec was appended.
 */
bool appendPointTracks( int argc, char** argv, std::vector<PHOENIX::Analysis::PointTrackSpec>& tracks ) {
    bool added = false;
    int search = 0;
    for ( ;; ) {
        const int flag_idx = PHOENIX::CLIO::findInArgv(
            std::vector<std::string>{ "trackPoint", "track-point" },
            argc, argv, search, "--" );
        if ( flag_idx == -1 ) break;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        PHOENIX::Analysis::PointTrackSpec spec;
        int i = flag_idx + 1;
        auto is_kw = []( const char* t ) {
            const std::string s( t ? t : "" );
            return s == "tagname" || s == "fft" || s == "window" || s == "comp" ||
                   s == "peak" || s == "maxtracks" || s == "tol" || s == "gap" || s == "out" ||
                   s == "win" || s == "sigma" || s == "power" || s == "autotrack" ||
                   s == "band" || s == "spacing";
        };
        if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
        int pos_count = 0;
        while ( i < block_end && !is_kw( argv[i] ) &&
                !isBlockSeparator( argv[i] ) && std::isdigit( (unsigned char)argv[i][0] ) ) {
            if ( pos_count == 0 )      spec.col = std::atoi( argv[i] );
            else if ( pos_count == 1 ) spec.row = std::atoi( argv[i] );
            i++;
            pos_count++;
        }
        for ( ; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "window", spec.hist_window, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "peak", spec.peak_threshold, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "maxtracks", spec.max_tracks, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tol", spec.track_tolerance, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "gap", spec.max_gap, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackPoint" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "fft", spec.enable_fft ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "spacing", spec.spacing ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "power", spec.window_power, "trackPoint" ) ) continue;
            {
                PHOENIX::Type::real sigma = 0;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "sigma", sigma, "trackPoint" ) ) {
                    spec.window_sigma = (float)sigma;
                    continue;
                }
            }
            {
                std::string value;
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "win", value, "trackPoint" ) ) {
                    if ( parseWindowFnName( value, spec.window_fn ) )
                        spec.apply_smoothing = true;
                    else
                        PHOENIX::print::warn( "--trackPoint win: unknown window '" + value + "' (use gauss, hann, blackman or flat)" );
                    continue;
                }
                if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "autotrack", value, "trackPoint" ) ) {
                    spec.auto_track = ( value == "on" || value == "1" || value == "true" || value == "yes" );
                    continue;
                }
            }
            if ( std::string( argv[i] ) == "band" && i + 2 < block_end ) {
                spec.band    = true;
                spec.band_lo = std::atof( argv[i + 1] );
                spec.band_hi = std::atof( argv[i + 2] );
                if ( spec.band_lo > spec.band_hi ) std::swap( spec.band_lo, spec.band_hi );
                i += 3;
                continue;
            }
            if ( i == before ) { i++; }
        }
        if ( spec.matrix.empty() ) {
            PHOENIX::print::warn( "--trackPoint requires a matrix name" );
        } else {
            if ( spec.tag.empty() )
                spec.tag = "point" + std::to_string( tracks.size() + 1 );
            tracks.push_back( std::move( spec ) );
            added = true;
        }
        search = flag_idx + 1;
    }
    return added;
}

/**
 * @brief Appends every `--trackCut` clause of argv to @p tracks.
 * Warns and skips a clause that names no matrix.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] tracks [std::vector<PHOENIX::Analysis::CutTrackSpec>&] Receives one spec per accepted clause.
 * @return [bool] true when at least one spec was appended.
 */
bool appendCutTracks( int argc, char** argv, std::vector<PHOENIX::Analysis::CutTrackSpec>& tracks ) {
    bool added = false;
    int search = 0;
    for ( ;; ) {
        const int flag_idx = PHOENIX::CLIO::findInArgv(
            std::vector<std::string>{ "trackCut", "track-cut", "kymograph" },
            argc, argv, search, "--" );
        if ( flag_idx == -1 ) break;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        PHOENIX::Analysis::CutTrackSpec spec;
        int i = flag_idx + 1;
        auto is_kw = []( const char* t ) {
            const std::string s( t ? t : "" );
            return s == "tagname" || s == "sfft" || s == "tfft" || s == "window" ||
                   s == "comp" || s == "track" || s == "out";
        };
        if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
        if ( i < block_end && !is_kw( argv[i] ) && !isBlockSeparator( argv[i] ) ) {
            const std::string ax = argv[i++];
            if      ( ax == "x" || ax == "X" || ax == "0" || ax == "col" ) spec.slice_axis = 0;
            else if ( ax == "y" || ax == "Y" || ax == "1" || ax == "row" ) spec.slice_axis = 1;
        }
        if ( i < block_end && !is_kw( argv[i] ) && !isBlockSeparator( argv[i] ) &&
             std::isdigit( (unsigned char)argv[i][0] ) )
            spec.slice_index = std::atoi( argv[i++] );
        for ( ; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackCut" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "window", spec.hist_window, "trackCut" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackCut" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackCut" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "sfft", spec.enable_sfft ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tfft", spec.enable_tfft ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "track", spec.track_argmax ) ) continue;
            if ( i == before ) { i++; }
        }
        if ( spec.matrix.empty() ) {
            PHOENIX::print::warn( "--trackCut requires a matrix name" );
        } else {
            if ( spec.tag.empty() )
                spec.tag = "cut" + std::to_string( tracks.size() + 1 );
            tracks.push_back( std::move( spec ) );
            added = true;
        }
        search = flag_idx + 1;
    }
    return added;
}

/**
 * @brief Appends every `--matrixStats` clause of argv to @p tracks.
 * Warns and skips a clause that names no matrix.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] tracks [std::vector<PHOENIX::Analysis::MatrixStatsSpec>&] Receives one spec per accepted clause.
 * @return [bool] true when at least one spec was appended.
 */
bool appendMatrixStats( int argc, char** argv, std::vector<PHOENIX::Analysis::MatrixStatsSpec>& tracks ) {
    bool added = false;
    int search = 0;
    for ( ;; ) {
        const int flag_idx = PHOENIX::CLIO::findInArgv(
            std::vector<std::string>{ "matrixStats", "matrix-stats", "stats" },
            argc, argv, search, "--" );
        if ( flag_idx == -1 ) break;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        PHOENIX::Analysis::MatrixStatsSpec spec;
        int i = flag_idx + 1;
        auto is_kw = []( const char* t ) {
            const std::string s( t ? t : "" );
            return s == "tagname" || s == "every" || s == "out";
        };
        if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
        for ( ; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "matrixStats" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", spec.every, "matrixStats" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "matrixStats" ) ) continue;
            if ( i == before ) { i++; }
        }
        if ( spec.matrix.empty() ) {
            PHOENIX::print::warn( "--matrixStats requires a matrix name" );
        } else {
            if ( spec.tag.empty() )
                spec.tag = "stats" + std::to_string( tracks.size() + 1 );
            tracks.push_back( std::move( spec ) );
            added = true;
        }
        search = flag_idx + 1;
    }
    return added;
}

/**
 * @brief Appends every `--trackTopology` clause of argv to @p tracks.
 * Warns and skips a clause that lacks a matrix name.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] tracks [std::vector<PHOENIX::Analysis::TopologyTrackSpec>&] Receives one spec per accepted clause.
 * @return [bool] true when at least one spec was appended.
 */
bool appendTopologyTracks( int argc, char** argv, std::vector<PHOENIX::Analysis::TopologyTrackSpec>& tracks ) {
    bool added = false;
    int search = 0;
    for ( ;; ) {
        const int flag_idx = PHOENIX::CLIO::findInArgv(
            std::vector<std::string>{ "trackTopology", "track-topology" }, argc, argv, search, "--" );
        if ( flag_idx == -1 ) break;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        PHOENIX::Analysis::TopologyTrackSpec spec;
        int i = flag_idx + 1;
        auto is_kw = []( const char* t ) {
            const std::string s( t ? t : "" );
            return s == "tagname" || s == "center" || s == "radius" || s == "min_radius" ||
                   s == "threshold" || s == "dip" || s == "localmin" || s == "min_size" ||
                   s == "comp" || s == "every" || s == "out";
        };
        if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
        for ( ; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "radius", spec.radius, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "min_radius", spec.min_radius, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "threshold", spec.threshold, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "dip", spec.min_dip, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "min_size", spec.min_size, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackTopology" ) ) continue;
            if ( std::string( argv[i] ) == "localmin" && i + 1 < block_end ) {
                const std::string v = argv[i + 1];
                spec.core_local_min = ( v == "on" || v == "1" || v == "true" || v == "yes" );
                i += 2;
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", spec.every, "trackTopology" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackTopology" ) ) continue;
            if ( std::string( argv[i] ) == "center" && i + 2 < block_end ) {
                spec.center_x = std::atof( argv[i + 1] );
                spec.center_y = std::atof( argv[i + 2] );
                i += 3;
                continue;
            }
            if ( i == before ) { i++; }
        }
        if ( spec.matrix.empty() ) {
            PHOENIX::print::warn( "--trackTopology requires a matrix name" );
        } else {
            if ( spec.tag.empty() )
                spec.tag = "topology" + std::to_string( tracks.size() + 1 );
            tracks.push_back( std::move( spec ) );
            added = true;
        }
        search = flag_idx + 1;
    }
    return added;
}

/**
 * @brief Appends every `--trackMode` clause of argv to @p tracks.
 * Warns and skips a clause that lacks a matrix name or a reference file.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @param[in,out] tracks [std::vector<PHOENIX::Analysis::ModeTrackSpec>&] Receives one spec per accepted clause.
 * @return [bool] true when at least one spec was appended.
 */
bool appendModeTracks( int argc, char** argv, std::vector<PHOENIX::Analysis::ModeTrackSpec>& tracks ) {
    bool added = false;
    int search = 0;
    for ( ;; ) {
        const int flag_idx = PHOENIX::CLIO::findInArgv(
            std::vector<std::string>{ "trackMode", "track-mode" }, argc, argv, search, "--" );
        if ( flag_idx == -1 ) break;
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        PHOENIX::Analysis::ModeTrackSpec spec;
        int i = flag_idx + 1;
        auto is_kw = []( const char* t ) {
            const std::string s( t ? t : "" );
            return s == "reference" || s == "tagname" || s == "comp" || s == "every" || s == "out";
        };
        if ( i < block_end && !is_kw( argv[i] ) ) spec.matrix = argv[i++];
        for ( ; i < block_end; ) {
            const int before = i;
            if ( isBlockSeparator( argv[i] ) ) { i++; continue; }
            if ( std::string( argv[i] ) == "reference" && i + 1 < block_end ) {
                const std::string kind = argv[i + 1];
                if ( kind == "initial" ) {
                    spec.reference_source = "initial";
                    i += 2;
                } else if ( ( kind == "file" || kind == "envelope" ) && i + 2 < block_end ) {
                    spec.reference_source = kind;
                    spec.reference_file   = argv[i + 2];
                    i += 3;
                } else {
                    spec.reference_source = "file";
                    spec.reference_file   = kind;
                    i += 2;
                }
                continue;
            }
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "tagname", spec.tag, "trackMode" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "comp", spec.comp, "trackMode" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "every", spec.every, "trackMode" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "out", spec.out_suffix, "trackMode" ) ) continue;
            if ( i == before ) { i++; }
        }
        if ( spec.matrix.empty() || ( spec.reference_source != "initial" && spec.reference_file.empty() ) ) {
            PHOENIX::print::warn( "--trackMode requires <matrix> reference <file>|file <f>|initial|envelope <slot>" );
        } else {
            if ( spec.tag.empty() )
                spec.tag = "mode" + std::to_string( tracks.size() + 1 );
            tracks.push_back( std::move( spec ) );
            added = true;
        }
        search = flag_idx + 1;
    }
    return added;
}

}

void PHOENIX::SystemParameters::parseAnalysisClauses( int argc, char** argv, bool output_cadence_given ) {
    warnOrphanFftMask( *this );
    loadDeclaredObservables( *this );
    if ( appendPointTracks( argc, argv, analysis_point_tracks ) ) analysis_requested = true;
    if ( appendCutTracks( argc, argv, analysis_cut_tracks ) ) analysis_requested = true;
    if ( appendMatrixStats( argc, argv, analysis_matrix_stats ) ) analysis_requested = true;
    if ( appendTopologyTracks( argc, argv, analysis_topology_tracks ) ) analysis_requested = true;
    if ( appendModeTracks( argc, argv, analysis_mode_tracks ) ) analysis_requested = true;

    if ( analysis_requested && !output_cadence_given ) {
        if ( !analysis_matrix_stats.empty() || !analysis_observables.empty()
             || !analysis_topology_tracks.empty() || !analysis_mode_tracks.empty() )
            ensureAnalysisChannel( OutputChannel::Stats );
        if ( !analysis_point_tracks.empty() ) ensureAnalysisChannel( OutputChannel::Points );
        if ( !analysis_cut_tracks.empty() )   ensureAnalysisChannel( OutputChannel::Cuts );
    }
}

void PHOENIX::SystemParameters::ensureAnalysisChannel( OutputChannel ch ) {
    const Cadence& g = output_schedule.global;
    const bool wall_default = g.enabled && g.unit == CadenceUnit::Seconds && g.value == Type::real( 0.5 );
    if ( !wall_default || output_schedule.isOverridden( ch ) ) return;
    const double span = std::max<double>( (double)t_max, 1e-3 );
    output_schedule.set( ch, Cadence{ (Type::real)( span / 200.0 ), CadenceUnit::Picoseconds, true, true } );
}
