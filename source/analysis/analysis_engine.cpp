#include "analysis/analysis_engine.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>

#include "analysis/csv.hpp"

namespace PHOENIX::Analysis {

CutComp AnalysisEngine::parseComp( const std::string& s, CutComp fallback ) {
    if ( s == "abs2" || s == "abs^2" || s == "|z|^2" ) return CutComp::Abs2;
    if ( s == "re" || s == "real" )  return CutComp::Re;
    if ( s == "im" || s == "imag" )  return CutComp::Im;
    if ( s == "arg" || s == "phase" ) return CutComp::Arg;
    if ( s == "abs" || s == "|z|" || s.empty() ) return CutComp::Abs;
    return fallback;
}

bool AnalysisEngine::configure( std::vector<PointTrackSpec> points,
                                std::vector<CutTrackSpec> cuts,
                                std::vector<MatrixStatsSpec> stats,
                                MatrixSource* src ) {
    src_ = src;
    points_.clear();
    cuts_.clear();
    stats_.clear();
    if ( !src ) return false;
    Lx_ = src->physLenX();
    Ly_ = src->physLenY();

    for ( auto& spec : points ) {
        PointState p;
        p.spec = spec;
        p.series.matrix     = spec.matrix;
        p.series.col        = spec.col;
        p.series.row        = spec.row;
        p.series.max_hist   = std::max( 10, spec.hist_window );
        p.series.is_complex = true; // corrected on first resolve
        p.series.ts_mask    = SER_ABS;
        p.series.fft_mask   = SER_ABS;
        // Primary FFT component mask from the `comp` keyword.
        const std::string c = spec.comp.empty() ? "abs" : spec.comp;
        if      ( c == "abs2" ) p.series.fft_mask = SER_ABS2;
        else if ( c == "re"   ) p.series.fft_mask = SER_RE;
        else if ( c == "im"   ) p.series.fft_mask = SER_IM;
        else if ( c == "arg"  ) p.series.fft_mask = SER_ARG;
        else if ( c == "z"    ) p.series.fft_mask = SER_Z;
        else                    p.series.fft_mask = SER_ABS;
        p.cfg.threshold_rel    = spec.peak_threshold;
        p.cfg.max_peaks        = spec.max_peaks;
        p.cfg.max_tracks       = spec.max_tracks;
        p.cfg.track_tolerance  = spec.track_tolerance;
        p.cfg.max_gap          = spec.max_gap;
        p.cfg.dump_scatter     = true;
        p.cfg.auto_track_new   = true; // follow every detected peak, so peaks.csv is produced
        points_.push_back( std::move( p ) );
    }
    for ( auto& spec : cuts ) {
        CutState c;
        c.spec        = spec;
        c.series.matrix      = spec.matrix;
        c.series.slice_axis  = spec.slice_axis;
        c.series.slice_index = spec.slice_index;
        c.series.max_hist    = std::max( 10, spec.hist_window );
        c.comp               = parseComp( spec.comp, CutComp::Abs );
        cuts_.push_back( std::move( c ) );
    }
    for ( auto& spec : stats ) {
        StatsState s;
        s.spec        = spec;
        s.series.matrix = spec.matrix;
        stats_.push_back( std::move( s ) );
    }
    return true;
}

void AnalysisEngine::sample( double t_ ) {
    if ( !src_ ) return;
    const float t = (float)t_;

    // Points
    for ( auto& p : points_ ) {
        MatrixSlice m;
        if ( !src_->resolve( p.spec.matrix, m ) ) continue;
        if ( !m.ok() ) continue;
        p.series.is_complex = m.is_complex;
        if ( p.spec.col < 0 || p.spec.col >= m.n_c || p.spec.row < 0 || p.spec.row >= m.n_r ) continue;
        const size_t idx = (size_t)p.spec.row * (size_t)m.n_c + (size_t)p.spec.col;
        if ( idx >= m.n ) continue;
        if ( !p.series.times.empty() && p.series.times.back() == t ) continue;

        ScalarComponents comp;
        if ( m.is_complex ) comp = decomposeComplex( m.cdata[idx] );
        else               comp = decomposeReal( m.rdata[idx] );
        p.series.push( t, comp );

        if ( p.spec.enable_fft ) {
            PointSpectrum spec;
            if ( computePointSpectrum( p.series, p.spec.hist_window, p.cfg, spec ) )
                p.spectrum = spec;
            if ( !p.spectrum.empty() )
                p.tracker.update( p.series, p.spectrum, p.cfg );
        }
    }

    // Cuts
    for ( auto& c : cuts_ ) {
        MatrixSlice m;
        if ( !src_->resolve( c.spec.matrix, m ) ) continue;
        if ( !m.ok() ) continue;
        const int N_c = m.n_c, N_r = m.n_r;
        const int slice_len = ( c.spec.slice_axis == 0 ) ? N_r : N_c;
        c.series.slice_len = slice_len;
        if ( slice_len <= 0 ) continue;
        if ( !c.series.times.empty() && c.series.times.back() == t ) continue;
        const int si = c.spec.slice_index;
        if ( si < 0 || si >= ( c.spec.slice_axis == 0 ? N_c : N_r ) ) continue;

        std::vector<float> abs_f( (size_t)slice_len ), re_f( (size_t)slice_len ),
                           im_f( (size_t)slice_len ), arg_f( (size_t)slice_len );
        for ( int i = 0; i < slice_len; ++i ) {
            const size_t didx = ( c.spec.slice_axis == 0 )
                ? (size_t)i * (size_t)N_c + (size_t)si
                : (size_t)si * (size_t)N_c + (size_t)i;
            if ( didx >= m.n ) continue;
            ScalarComponents comp;
            if ( m.is_complex ) comp = decomposeComplex( m.cdata[didx] );
            else               comp = decomposeReal( m.rdata[didx] );
            abs_f[i] = comp.abs; re_f[i] = comp.re; im_f[i] = comp.im; arg_f[i] = comp.arg;
        }
        c.series.push( t, std::move( abs_f ), std::move( re_f ),
                       std::move( im_f ), std::move( arg_f ) );

        // Recompute the kymograph transforms over the current window each sample
        // (headless has no wall-clock cadence; recompute-on-data-change is the
        // exact analogue of the GUI's "data_changed always wins" rule).
        int off = 0, nf = 0, nc = 0;
        const std::vector<float> flat = cutDisplay( c.series, c.spec.hist_window, c.comp, &nf, &nc, &off );
        const double phys = ( c.spec.slice_axis == 0 ) ? Ly_ : Lx_;
        if ( c.spec.enable_sfft ) computeKymoSpatialFft( flat, nf, nc, phys, c.sfft );
        if ( c.spec.enable_tfft )
            computeKymoTemporalFft( flat, nf, nc, c.series.times, off, c.tfft );
    }

    // Stats
    for ( auto& s : stats_ ) {
        if ( ++s.counter < std::max( 1, s.spec.every ) ) continue;
        MatrixSlice m;
        if ( !src_->resolve( s.spec.matrix, m ) ) continue;
        if ( !m.ok() ) continue;
        MatrixStatsFrame f;
        if ( scanMatrixStats( m.cdata, m.rdata, m.n, f ) )
            s.series.push( t, f );
    }
}

size_t AnalysisEngine::finish( const std::string& out_dir ) {
    const std::string dir = out_dir + "/analysis";
    std::filesystem::create_directories( dir );
    size_t written = 0;
    for ( const auto& p : points_ ) written += writePoint( p, dir );
    for ( const auto& c : cuts_ )   written += writeCut( c, dir );
    for ( const auto& s : stats_ )  written += writeStats( s, dir );
    return written;
}

size_t AnalysisEngine::writePoint( const PointState& p, const std::string& dir ) const {
    size_t n = 0;
    const auto& s    = p.series;
    const auto& spec = p.spec;

    // ---- raw series CSV ----
    if ( !s.times.empty() ) {
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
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

    // ---- spectrum CSV ----
    if ( !p.spectrum.empty() ) {
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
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

    // ---- tracked peaks CSV ----
    std::vector<std::string> pk_header{ "track", "t", "freq_1ps", "amplitude", "fwhm_1ps", "q", "rel_power" };
    std::vector<std::vector<std::string>> pk_rows;
    for ( const auto& tr : p.tracker.tracks ) {
        if ( tr.t.empty() ) continue;
        auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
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
    auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };

    // ---- kymograph frames CSV (abs) ----
    if ( !s.times.empty() ) {
        std::vector<std::string> header{ "time_ps" };
        for ( int k = 0; k < s.slice_len; ++k ) header.push_back( "x_" + std::to_string( k ) );
        std::vector<std::vector<std::string>> rows;
        rows.reserve( s.times.size() );
        for ( size_t r = 0; r < s.times.size(); ++r ) {
            std::vector<std::string> row{ fmt( s.times[r], "%g" ) };
            const auto& fr = s.frames_abs[r];
            for ( int k = 0; k < s.slice_len; ++k )
                row.push_back( fmt( ( k < (int)fr.size() ) ? (double)fr[k] : 0.0, "%.6g" ) );
            rows.push_back( std::move( row ) );
        }
        const std::string fname = uniqueExportPath( dir, spec.matrix + "_" + spec.tag + "_kymograph.csv" );
        if ( writeCsvFile( fname, header, rows ) ) ++n;
    }

    // ---- k-space FFT CSV ----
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

    // ---- temporal FFT CSV ----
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
    auto fmt = []( double v, const char* f ) { char b[48]; std::snprintf( b, sizeof( b ), f, v ); return std::string( b ); };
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

} // namespace PHOENIX::Analysis
