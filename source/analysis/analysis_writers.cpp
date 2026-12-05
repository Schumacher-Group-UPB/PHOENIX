/**
 * @file analysis_writers.cpp
 * @brief CSV export of the accumulated analysis series, written by `AnalysisEngine::finish()`.
 */

#include "analysis/analysis_engine.hpp"
#include "analysis/grid_coords.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "analysis/csv.hpp"
#include "analysis/vocabulary.hpp"
#include "misc/matrix_io.hpp"
#include "misc/print.hpp"

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Formats one number with a printf conversion.
 * @param[in] v [double] Value to format.
 * @param[in] f [const char*] printf format with a single floating-point conversion, for example `%.6g`.
 * @return [std::string] The formatted text.
 */
std::string fmt( double v, const char* f ) {
    char b[48];
    std::snprintf( b, sizeof( b ), f, v );
    return std::string( b );
}


/**
 * @brief File-name stem of one tracker's CSVs.
 * @param[in] matrix [const std::string&] Matrix name.
 * @param[in] tag [const std::string&] `tagname` label.
 * @param[in] out [const std::string&] The `out` suffix of the spec.
 * @param[in] default_out [const char*] The spec's default suffix, which adds nothing to the name.
 * @return [std::string] `<matrix>_<tag>`, or `<matrix>_<tag>_<out>` when @p out differs from the default and is not empty.
 */
std::string fileStem( const std::string& matrix, const std::string& tag, const std::string& out, const char* default_out ) {
    std::string stem = matrix + "_" + tag;
    if ( !out.empty() && out != default_out ) stem += "_" + sanitiseFileComponent( out );
    return stem;
}

}

size_t AnalysisEngine::writePoint( const PointState& p, const std::string& dir ) const {
    size_t n = 0;
    for ( PointFile kind : { PointFile::Series, PointFile::Spectrum, PointFile::Peaks,
                             PointFile::Scatter, PointFile::Tracks, PointFile::DriftSpectra,
                             PointFile::Band, PointFile::Spacing } )
        if ( !writePointKind( p, kind, dir ).empty() ) ++n;
    return n;
}

std::string AnalysisEngine::writePointKind( const PointState& p, PointFile kind, const std::string& dir ) const {
    const auto& s    = p.series;
    const auto& spec = p.spec;
    const std::string stem = fileStem( spec.matrix, spec.tag, spec.out_suffix, "point" );

    std::string suffix;
    std::vector<std::string> header;
    std::vector<std::vector<std::string>> rows;

    switch ( kind ) {
        case PointFile::Series:
            suffix = "_series.csv";
            header = { "time_ps", "abs", "re", "im", "arg" };
            for ( size_t i = 0; i < s.times.size(); ++i )
                rows.push_back( { fmt( s.times[i], "%g" ), fmt( s.values_abs[i], "%.6g" ),
                                  fmt( s.values_re[i], "%.6g" ), fmt( s.values_im[i], "%.6g" ),
                                  fmt( s.values_arg[i], "%.6g" ) } );
            break;
        case PointFile::Spectrum: {
            suffix = "_spectrum.csv";
            header = { "freq_1ps", "mag", "phase" };
            const auto& bins = p.spectrum.bins;
            for ( size_t k = 0; k < p.spectrum.freq.size() && k < bins.size(); ++k )
                rows.push_back( { fmt( p.spectrum.freq[k], "%.6g" ),
                                  fmt( std::abs( bins[k] ) / (double)p.spectrum.win_n, "%.6g" ),
                                  fmt( std::arg( bins[k] ), "%.6g" ) } );
            break;
        }
        case PointFile::Peaks:
            suffix = "_peaks.csv";
            header = { "track", "t", "freq_1ps", "amplitude", "fwhm_1ps", "q", "rel_power" };
            for ( const auto& tr : p.tracker.tracks )
                for ( size_t k = 0; k < tr.t.size(); ++k )
                    rows.push_back( { tr.label, fmt( tr.t[k], "%g" ), fmt( tr.freq[k], "%.6g" ),
                                      fmt( tr.amp[k], "%.6g" ), fmt( tr.fwhm[k], "%.6g" ),
                                      fmt( tr.q[k], "%.6g" ), fmt( tr.rel_power[k], "%.6g" ) } );
            break;
        case PointFile::Scatter: {
            suffix = "_scatter.csv";
            header = { "t", "freq_1ps", "amplitude", "fwhm_1ps", "q", "rel_power" };
            const auto& sc = p.tracker.scatter;
            for ( size_t k = 0; k < sc.t.size(); ++k )
                rows.push_back( { fmt( sc.t[k], "%g" ), fmt( sc.freq[k], "%.6g" ), fmt( sc.amp[k], "%.6g" ),
                                  fmt( sc.fwhm[k], "%.6g" ), fmt( sc.q[k], "%.6g" ),
                                  fmt( sc.rel_power[k], "%.6g" ) } );
            break;
        }
        case PointFile::Tracks:
            suffix = "_tracks.csv";
            header = { "track", "samples", "dropped", "chirp_1ps2", "growth_1ps", "onset_ps",
                       "mean_fwhm_1ps", "rel_power" };
            for ( const auto& tr : p.tracker.tracks ) {
                if ( tr.t.empty() ) continue;
                const TrackSummary sum = summarizeTrack( tr, p.cfg.onset_frac );
                rows.push_back( { tr.label, std::to_string( sum.samples ), tr.dropped ? "1" : "0",
                                  fmt( sum.chirp, "%.6g" ), fmt( sum.growth, "%.6g" ),
                                  fmt( sum.onset, "%.6g" ), fmt( sum.mean_fwhm, "%.6g" ),
                                  fmt( sum.last_rel_power, "%.6g" ) } );
            }
            break;
        case PointFile::DriftSpectra:
            suffix = "_peakfft.csv";
            header = { "track", "freq_1ps", "mag" };
            {
                const auto drift = trackDriftSpectra( p.tracker, p.cfg );
                for ( const auto& tr : p.tracker.tracks ) {
                    const auto it = drift.find( tr.id );
                    if ( it == drift.end() ) continue;
                    for ( const auto& [f, m] : it->second )
                        rows.push_back( { tr.label, fmt( f, "%.6g" ), fmt( m, "%.6g" ) } );
                }
            }
            break;
        case PointFile::Band:
            suffix = "_band.csv";
            header = { "time_ps", "band_power", "total_power", "fraction", "centroid_1ps", "mag_mid", "phase_mid" };
            for ( size_t i = 0; i < p.band.t.size(); ++i )
                rows.push_back( { fmt( p.band.t[i], "%g" ), fmt( p.band.band_pow[i], "%.6g" ),
                                  fmt( p.band.total_pow[i], "%.6g" ), fmt( p.band.frac[i], "%.6g" ),
                                  fmt( p.band.centroid[i], "%.6g" ), fmt( p.band.mag[i], "%.6g" ),
                                  fmt( p.band.phase[i], "%.6g" ) } );
            break;
        case PointFile::Spacing:
            suffix = "_spacing.csv";
            header = { "track_a", "track_b", "t", "spacing_1ps" };
            if ( spec.spacing ) {
                const auto& trs = p.tracker.tracks;
                for ( size_t a = 0; a < trs.size(); ++a )
                    for ( size_t b = a + 1; b < trs.size(); ++b ) {
                        std::vector<float> t, df;
                        trackSpacing( trs[a], trs[b], t, df );
                        for ( size_t k = 0; k < t.size(); ++k )
                            rows.push_back( { trs[a].label, trs[b].label, fmt( t[k], "%g" ), fmt( df[k], "%.6g" ) } );
                    }
            }
            break;
    }
    if ( rows.empty() ) return {};
    const std::string fname = uniqueExportPath( dir, stem + suffix );
    return writeCsvFile( fname, header, rows ) ? fname : std::string();
}

size_t AnalysisEngine::writeCut( const CutState& c, const std::string& dir ) const {
    size_t n = 0;
    const auto& s    = c.series;
    const auto& spec = c.spec;

    if ( !s.times.empty() ) {
        bool do_abs2 = false;
        const auto* frames = cutComponent( s, c.comp, &do_abs2 );
        std::vector<std::string> header{ "time_ps" };
        const double phys = ( spec.slice_axis == 0 ) ? Ly_ : Lx_;
        const GridAxis axis = GridAxis::of( phys, s.slice_len );
        for ( int k = 0; k < s.slice_len; ++k ) header.push_back( fmt( axis.at( k ), "%.6g" ) );
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        const std::vector<float> empty_frame; ///< fallback if a component deque lags times
        for ( size_t r = 0; r < s.times.size(); ++r ) {
            std::vector<std::string> row{ fmt( s.times[r], "%g" ) };
            const auto& fr = ( r < frames->size() ) ? ( *frames )[r] : empty_frame;
            for ( int k = 0; k < s.slice_len; ++k ) {
                float v = ( k < (int)fr.size() ) ? fr[(std::size_t)k] : 0.f;
                if ( do_abs2 ) v *= v;
                row.push_back( fmt( (double)v, "%.6g" ) );
            }
            rows.push_back( std::move( row ) );
        }
        const std::string fname = uniqueExportPath( dir, fileStem( spec.matrix, spec.tag, spec.out_suffix, "cut" ) + "_kymograph.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    if ( spec.track_argmax && !s.times.empty() ) {
        int off = 0, nf = 0, nc = 0;
        const std::vector<float> flat = cutDisplay( s, spec.hist_window, c.comp, &nf, &nc, &off );
        ArgmaxTrack at;
        argmaxTrack( flat, nf, nc, s.times, off, ( spec.slice_axis == 0 ) ? Ly_ : Lx_, at );
        std::vector<std::vector<std::string>> rows;
        for ( size_t r = 0; r < at.x.size(); ++r )
            rows.push_back( { fmt( at.y[r], "%g" ), fmt( at.x[r], "%.6g" ) } );
        const std::string fname = uniqueExportPath( dir, fileStem( spec.matrix, spec.tag, spec.out_suffix, "cut" ) + "_argmax.csv" );
        if ( !rows.empty() && writeCsvFile( fname, { "time_ps", "position_um" }, rows ) ) ++n;
    }

    if ( !c.sfft.empty() ) {
        std::vector<std::string> header{ "frame", "k_1um", "mag", "phase" };
        std::vector<std::vector<std::string>> rows;
        for ( int r = 0; r < c.sfft.n_frames; ++r ) {
            for ( int k = 0; k < c.sfft.half_s; ++k ) {
                const auto& z = c.sfft.cmplx[(size_t)r * (size_t)c.sfft.half_s + k];
                rows.push_back( { std::to_string( r ), fmt( ( k == 0 ) ? 0.0 : c.sfft.k_max * (double)k / (double)( c.sfft.half_s - 1 ), "%.6g" ),
                                  fmt( std::abs( z ), "%.6g" ), fmt( std::arg( z ), "%.6g" ) } );
            }
        }
        const std::string fname = uniqueExportPath( dir, fileStem( spec.matrix, spec.tag, spec.out_suffix, "cut" ) + "_kfft.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    if ( !c.tfft.empty() ) {
        std::vector<std::string> header{ "freq_1ps", "x", "mag", "phase" };
        std::vector<std::vector<std::string>> rows;
        for ( int k = 0; k < c.tfft.half_t; ++k ) {
            for ( int cidx = 0; cidx < c.tfft.n_cols; ++cidx ) {
                const auto& z = c.tfft.cmplx[(size_t)k * (size_t)c.tfft.n_cols + (size_t)cidx];
                rows.push_back( { fmt( c.tfft.f_max * (double)k / (double)std::max( 1, c.tfft.half_t - 1 ), "%.6g" ),
                                  std::to_string( cidx ), fmt( std::abs( z ), "%.6g" ), fmt( std::arg( z ), "%.6g" ) } );
            }
        }
        const std::string fname = uniqueExportPath( dir, fileStem( spec.matrix, spec.tag, spec.out_suffix, "cut" ) + "_tfft.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeStats( const StatsState& s, const std::string& dir ) const {
    if ( s.series.times.empty() ) return 0;
    std::vector<std::string> header{ "time_ps", "max_abs", "max_abs2", "min_re", "max_re",
                                     "min_im", "max_im", "mean_abs" };
    std::vector<std::vector<std::string>> rows;
    rows.reserve( s.series.times.size() );
    for ( size_t i = 0; i < s.series.times.size(); ++i ) {
        rows.push_back( { fmt( s.series.times[i], "%g" ), fmt( s.series.max_abs[i], "%.6g" ),
                          fmt( s.series.max_abs2[i], "%.6g" ), fmt( s.series.min_re[i], "%.6g" ),
                          fmt( s.series.max_re[i], "%.6g" ), fmt( s.series.min_im[i], "%.6g" ),
                          fmt( s.series.max_im[i], "%.6g" ), fmt( s.series.mean_abs[i], "%.6g" ) } );
    }
    const std::string fname = uniqueExportPath( dir, fileStem( s.spec.matrix, s.spec.tag, s.spec.out_suffix, "stats" ) + "_stats.csv" );
    return writeCsvFile( fname, header, rows ) ? 1 : 0;
}

void AnalysisEngine::writeObservableField( const std::string& name, double t,
                                           const AnalysisBatch::ObservableResult& r ) const {
    if ( field_dir_.empty() ) return;
    std::error_code ec;
    std::filesystem::create_directories( field_dir_, ec );
    PHOENIX::Output::MatrixData m;
    m.rows = (std::size_t)r.n_r;
    m.cols = (std::size_t)r.n_c;
    m.rdata.assign( r.field.begin(), r.field.end() );
    std::string err;
    const std::string fname = uniqueExportPath( field_dir_, "observable_" + name + "_field_" + fmt( (double)(float)t, "%g" ) + "ps.txt" );
    if ( !PHOENIX::Output::writeMatrixFile( fname, PHOENIX::Output::MatrixFormat::Txt, m, -1, "", err ) )
        PHOENIX::print::warn( "observable '" + name + "': " + err );
}

size_t AnalysisEngine::writeObservables( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& o : observables_ ) {
        if ( o.spec.key != "analysis" || o.times.empty() ) continue;
        std::vector<std::string> header{ "time_ps", o.spec.name };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( o.times.size() );
        for ( size_t i = 0; i < o.times.size(); ++i )
            rows.push_back( { fmt( o.times[i], "%g" ), fmt( o.values[i], "%.10g" ) } );
        const std::string fname = uniqueExportPath( dir, "observable_" + o.spec.name + ".csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeTopology( const TopologyState& s, const std::string& dir ) const {
    size_t n = 0;
    if ( s.times.empty() ) return n;
    {
        std::vector<std::string> header{ "time_ps", "total_charge", "vortex_count", "winding" };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        for ( size_t i = 0; i < s.times.size(); ++i )
            rows.push_back( { fmt( s.times[i], "%g" ),
                              fmt( s.total_charge[i], "%.10g" ),
                              fmt( s.vortex_count[i], "%.10g" ),
                              fmt( s.winding[i], "%.10g" ) } );
        const std::string fname = uniqueExportPath( dir, fileStem( s.spec.matrix, s.spec.tag, s.spec.out_suffix, "topology" ) + "_topology.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    {
        std::vector<std::string> header{ "time_ps", "track", "x", "y", "charge" };
        std::vector<std::vector<std::string>> rows;
        for ( size_t i = 0; i < s.times.size(); ++i ) {
            const std::vector<int>* ids = ( i < s.vortex_track_ids.size() ) ? &s.vortex_track_ids[i] : nullptr;
            for ( size_t k = 0; k < s.vortices[i].size(); ++k ) {
                const Vortex& v = s.vortices[i][k];
                rows.push_back( { fmt( s.times[i], "%g" ),
                                  ( ids && k < ids->size() ) ? std::to_string( ( *ids )[k] ) : std::string(),
                                  fmt( v.x, "%.10g" ), fmt( v.y, "%.10g" ),
                                  std::to_string( v.charge ) } );
            }
        }
        if ( !rows.empty() ) {
            const std::string fname = uniqueExportPath( dir, fileStem( s.spec.matrix, s.spec.tag, s.spec.out_suffix, "topology" ) + "_vortices.csv" );
            if ( writeCsvFile( fname, header, rows ) ) ++n;
        }
    }
    return n;
}

size_t AnalysisEngine::writeTopologies( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& s : topologies_ )
        if ( !s.runtime_only ) n += writeTopology( s, dir );
    return n;
}

size_t AnalysisEngine::writeTopologyFiles( int index, const std::string& dir ) const {
    if ( index < 0 || index >= (int)topologies_.size() ) return 0;
    return writeTopology( topologies_[(std::size_t)index], dir );
}

size_t AnalysisEngine::writeModes( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& md : modes_ ) {
        if ( md.runtime_only || md.times.empty() ) continue;
        std::vector<std::string> header{ "time_ps", "overlap_re", "overlap_im", "abs", "phase", "population" };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( md.times.size() );
        for ( size_t i = 0; i < md.times.size(); ++i )
            rows.push_back( { fmt( md.times[i], "%g" ), fmt( md.o_re[i], "%.10g" ), fmt( md.o_im[i], "%.10g" ),
                              fmt( md.o_abs[i], "%.10g" ), fmt( md.o_phase[i], "%.10g" ), fmt( md.o_pop[i], "%.10g" ) } );
        const std::string fname = uniqueExportPath( dir, fileStem( md.spec.matrix, md.spec.tag, md.spec.out_suffix, "mode" ) + "_mode.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

}
