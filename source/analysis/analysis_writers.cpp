/**
 * @file analysis_writers.cpp
 * @brief CSV export of the accumulated analysis series, written by `AnalysisEngine::finish()`.
 */

#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "analysis/csv.hpp"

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

}

size_t AnalysisEngine::writePoint( const PointState& p, const std::string& dir ) const {
    size_t n = 0;
    const auto& s    = p.series;
    const auto& spec = p.spec;

    if ( !s.times.empty() ) {
        std::vector<std::string> header{ "time_ps", "abs", "re", "im", "arg" };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        for ( size_t i = 0; i < s.times.size(); ++i ) {
            rows.push_back( { fmt( s.times[i], "%g" ), fmt( s.values_abs[i], "%.6g" ),
                              fmt( s.values_re[i], "%.6g" ), fmt( s.values_im[i], "%.6g" ),
                              fmt( s.values_arg[i], "%.6g" ) } );
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_series.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    if ( !p.spectrum.empty() ) {
        std::vector<std::string> header{ "freq_1ps", "mag", "phase" };
        const auto& bins = p.spectrum.bins;
        const int   win  = p.spectrum.win_n;
        std::vector<std::vector<std::string>> rows;
        rows.reserve( p.spectrum.freq.size() );
        for ( size_t k = 0; k < p.spectrum.freq.size(); ++k ) {
            rows.push_back( { fmt( p.spectrum.freq[k], "%.6g" ),
                              fmt( std::abs( bins[k] ) / (double)win, "%.6g" ),
                              fmt( std::arg( bins[k] ), "%.6g" ) } );
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_spectrum.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    std::vector<std::string> pk_header{ "track", "t", "freq_1ps", "amplitude", "fwhm_1ps", "q", "rel_power" };
    std::vector<std::vector<std::string>> pk_rows;
    for ( const auto& tr : p.tracker.tracks ) {
        if ( tr.t.empty() ) continue;
        for ( size_t k = 0; k < tr.t.size(); ++k )
            pk_rows.push_back( { tr.label, fmt( tr.t[k], "%g" ), fmt( tr.freq[k], "%.6g" ),
                                 fmt( tr.amp[k], "%.6g" ), fmt( tr.fwhm[k], "%.6g" ),
                                 fmt( tr.q[k], "%.6g" ), fmt( tr.rel_power[k], "%.6g" ) } );
    }
    if ( !pk_rows.empty() ) {
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_peaks.csv" );
        if ( writeCsvFile( fname, pk_header, pk_rows ) ) ++n;
    }
    return n;
}

size_t AnalysisEngine::writeCut( const CutState& c, const std::string& dir ) const {
    size_t n = 0;
    const auto& s    = c.series;
    const auto& spec = c.spec;

    if ( !s.times.empty() ) {
        bool do_abs2 = false;
        const auto* frames = cutComponent( s, c.comp, &do_abs2 );
        std::vector<std::string> header{ "time_ps" };
        for ( int k = 0; k < s.slice_len; ++k ) header.push_back( "x_" + std::to_string( k ) );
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
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_kymograph.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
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
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_kfft.csv" );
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
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_tfft.csv" );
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
    const std::string fname = uniqueExportPath( dir, s.spec.matrix + "_" + s.spec.tag + "_stats.csv" );
    return writeCsvFile( fname, header, rows ) ? 1 : 0;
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

size_t AnalysisEngine::writeTopologies( const std::string& dir ) const {
    size_t n = 0;
    for ( const auto& s : topologies_ ) {
        if ( s.runtime_only || s.times.empty() ) continue;

        {
            std::vector<std::string> header{ "time_ps", "total_charge", "vortex_count", "winding" };
            std::vector<std::vector<std::string>> rows;
            rows.reserve( s.times.size() );
            for ( size_t i = 0; i < s.times.size(); ++i )
                rows.push_back( { fmt( s.times[i], "%g" ),
                                  fmt( s.total_charge[i], "%.10g" ),
                                  fmt( s.vortex_count[i], "%.10g" ),
                                  fmt( s.winding[i], "%.10g" ) } );
            const std::string fname = uniqueExportPath( dir, s.spec.matrix + "_" + s.spec.tag + "_topology.csv" );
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
                const std::string fname = uniqueExportPath( dir, s.spec.matrix + "_" + s.spec.tag + "_vortices.csv" );
                if ( writeCsvFile( fname, header, rows ) ) ++n;
            }
        }
    }
    return n;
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
        const std::string fname = uniqueExportPath( dir, md.spec.matrix + "_" + md.spec.tag + "_mode.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }
    return n;
}

}
