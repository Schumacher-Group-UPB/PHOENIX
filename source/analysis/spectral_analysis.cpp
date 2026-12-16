/**
 * @file spectral_analysis.cpp
 * @brief Point spectra, peak tracking and band statistics over time series.
 */

#include "analysis/spectral_analysis.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

#include "compute/host/fft.hpp"

namespace PHOENIX::Analysis {

const std::vector<float>* PointSpectrum::primaryMag() const {
    if ( comps.empty() ) return nullptr;
    return &comps.front().second.second;
}

bool computePointSpectrum( const PointSeries& s, int hist_window, const SpectralConfig& cfg,
                           PointSpectrum& out ) {
    const int fft_w = std::min( hist_window, (int)s.times.size() );
    if ( fft_w < 2 ) return false;
    const int   off     = (int)s.times.size() - fft_w;
    const float mean_dt = s.meanDt();
    if ( mean_dt <= 0.f ) return false;

    PointSpectrum c;
    c.win_offset = off;
    c.win_n      = fft_w;
    c.mask_seen  = s.fft_mask;
    c.is_complex = s.is_complex;
    c.point_name = s.matrix;

    std::vector<float> wfn_buf;
    const float* wfn_ptr = nullptr;
    if ( cfg.apply_smoothing ) {
        buildWindowFn( wfn_buf, fft_w, cfg.window_fn_type, cfg.window_fn_sigma, cfg.window_fn_power );
        wfn_ptr = wfn_buf.data();
    }

    bool primary_done = false;
    for ( int b = 0; b < 6; ++b ) {
        const unsigned bit = 1u << b;
        if ( !( s.fft_mask & bit ) ) continue;

        std::vector<float> re, im;
        bool complex_input = false;
        s.componentSamples( bit, fft_w, re, im, complex_input );

        std::vector<float> ffreq;
        std::vector<std::complex<float>> bins;
        if ( complex_input )
            computeComplexSpectrumBins( re.data(), im.data(), (int)re.size(), mean_dt, ffreq, bins, wfn_ptr );
        else
            computeSpectrumBins( re.data(), (int)re.size(), mean_dt, ffreq, bins, wfn_ptr );
        if ( bins.empty() ) continue;

        std::vector<float> mag( bins.size() );
        for ( size_t k = 0; k < bins.size(); ++k ) mag[k] = std::abs( bins[k] ) / (float)fft_w;
        if ( !primary_done ) {
            c.freq = ffreq;
            c.bins = bins;
            primary_done = true;
        }
        c.comps.push_back( { bit, { std::move( ffreq ), std::move( mag ) } } );
    }
    if ( c.comps.empty() ) return false;

    out = std::move( c );
    return true;
}

unsigned componentMask( const std::string& comp ) {
    if ( comp == "abs2" ) return SER_ABS2;
    if ( comp == "re"   ) return SER_RE;
    if ( comp == "im"   ) return SER_IM;
    if ( comp == "arg"  ) return SER_ARG;
    if ( comp == "z"    ) return SER_Z;
    return SER_ABS;
}

float trackTolerance( const SpectralConfig& cfg, const PointSpectrum& spec ) {
    return ( cfg.track_tolerance > 0.f ) ? cfg.track_tolerance : 2.5f * spec.df();
}

std::vector<SpectralPeak> detectPeaks( const PointSpectrum& spec, const SpectralConfig& cfg ) {
    const std::vector<float>* mag = spec.primaryMag();
    if ( !mag ) return {};
    return analyzeSpectralPeaks( spec.freq, *mag, cfg.threshold_rel, cfg.max_peaks );
}

std::map<int, std::vector<std::pair<float, float>>> trackDriftSpectra(
    const PeakTracker& tr, const SpectralConfig& cfg ) {
    std::map<int, std::vector<std::pair<float, float>>> out;
    for ( const auto& t : tr.tracks ) {
        if ( !t.alive || t.freq.size() < 4 ) continue;
        const int n = (int)t.freq.size();
        std::vector<float> y( t.freq.begin(), t.freq.end() );
        const float mean = std::accumulate( y.begin(), y.end(), 0.f ) / (float)n;
        for ( auto& v : y ) v -= mean;
        std::vector<float> pw;
        const float* pwin = nullptr;
        if ( cfg.apply_smoothing ) {
            buildWindowFn( pw, n, cfg.window_fn_type, cfg.window_fn_sigma, cfg.window_fn_power );
            pwin = pw.data();
        }
        const float peak_dt = ( t.t.size() >= 2 )
            ? ( t.t.back() - t.t.front() ) / (float)( (int)t.t.size() - 1 ) : 0.f;
        if ( peak_dt <= 0.f ) continue;
        std::vector<float> pfreq;
        std::vector<std::complex<float>> pbins;
        computeSpectrumBins( y.data(), n, peak_dt, pfreq, pbins, pwin );
        std::vector<std::pair<float, float>> bins( pfreq.size() );
        for ( size_t k = 0; k < pfreq.size(); ++k )
            bins[k] = { pfreq[k], std::abs( pbins[k] ) / (float)n };
        out[t.id] = std::move( bins );
    }
    return out;
}

TrackSummary summarizeTrack( const PointPeakTrack& tr, float onset_frac ) {
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    TrackSummary r;
    r.samples = (int)tr.freq.size();
    r.chirp = r.growth = r.onset = kNaN;
    double fw_sum = 0.0;
    for ( float w : tr.fwhm ) fw_sum += w;
    r.mean_fwhm = (float)( fw_sum / (double)std::max<size_t>( 1, tr.fwhm.size() ) );
    if ( !tr.rel_power.empty() ) r.last_rel_power = tr.rel_power.back();
    if ( tr.freq.size() < 3 ) return r;
    const std::vector<float> t( tr.t.begin(), tr.t.end() );
    const std::vector<float> f( tr.freq.begin(), tr.freq.end() );
    const std::vector<float> a( tr.amp.begin(), tr.amp.end() );
    const LinearFit fit = fitline( t, f );
    if ( fit.valid ) r.chirp = fit.slope;
    r.growth = growthRate( t, a );
    r.onset  = firstOnset( t, a, onset_frac );
    return r;
}

std::vector<float> GrowthFit::curve( const std::vector<float>& t ) const {
    std::vector<float> y;
    if ( !valid ) return y;
    y.reserve( t.size() );
    for ( float x : t ) y.push_back( a0 * std::exp( gamma * ( x - t0 ) ) );
    return y;
}

GrowthFit growthFit( const PointPeakTrack& tr ) {
    GrowthFit g;
    if ( tr.amp.size() < 3 || tr.t.size() != tr.amp.size() ) return g;
    const std::vector<float> t( tr.t.begin(), tr.t.end() );
    const std::vector<float> a( tr.amp.begin(), tr.amp.end() );
    g.gamma = growthRate( t, a );
    g.a0    = a.front();
    g.t0    = t.front();
    g.valid = !std::isnan( g.gamma ) && g.a0 > 1e-12f;
    return g;
}

void trackSpacing( const PointPeakTrack& a, const PointPeakTrack& b,
                   std::vector<float>& t, std::vector<float>& df ) {
    t.clear();
    df.clear();
    if ( a.t.size() < 2 || b.t.empty() ) return;
    const std::vector<float> tb( b.t.begin(), b.t.end() );
    const float tol = 0.5f * std::fabs( ( a.t.back() - a.t.front() ) / (float)( a.t.size() - 1 ) );
    for ( size_t k = 0; k < a.t.size() && k < a.freq.size(); ++k ) {
        const auto itr = std::lower_bound( tb.begin(), tb.end(), a.t[k] );
        size_t j = (size_t)( itr - tb.begin() );
        if ( j >= tb.size() ) j = tb.size() - 1;
        else if ( j > 0 && std::fabs( tb[j] - a.t[k] ) > std::fabs( tb[j - 1] - a.t[k] ) ) --j;
        if ( j >= b.freq.size() || std::fabs( tb[j] - a.t[k] ) > tol ) continue;
        t.push_back( a.t[k] );
        df.push_back( std::fabs( a.freq[k] - b.freq[j] ) );
    }
}

bool PeakTracker::follows( float freq, float tol ) const {
    for ( const auto& t : tracks )
        if ( t.alive && std::fabs( t.last_freq - freq ) <= tol ) return true;
    return false;
}

bool PeakTracker::removeNear( float freq, float tol ) {
    for ( auto it = tracks.begin(); it != tracks.end(); ++it )
        if ( it->alive && std::fabs( it->last_freq - freq ) <= tol ) {
            tracks.erase( it );
            return true;
        }
    return false;
}

bool addPeakTrack( PeakTracker& tr, const SpectralPeak& peak ) {
    if ( (int)tr.tracks.size() >= 8 ) return false;
    PointPeakTrack t;
    t.id        = tr.next_id++;
    t.label     = "P" + std::to_string( t.id );
    t.last_freq = peak.freq;
    t.gap       = 0;
    t.t.push_back( 0.f );
    t.freq.push_back( peak.freq );
    t.amp.push_back( peak.amplitude );
    t.fwhm.push_back( peak.fwhm );
    t.q.push_back( peak.q );
    t.rel_power.push_back( peak.rel_power );
    tr.tracks.push_back( std::move( t ) );
    return true;
}

void PeakTracker::update( const PointSeries& s, const PointSpectrum& spec, const SpectralConfig& cfg ) {
    const float tol   = trackTolerance( cfg, spec );
    const auto  peaks = detectPeaks( spec, cfg );
    const float t     = s.times.empty() ? 0.f : s.times.back();

    if ( !tracks.empty() && !peaks.empty() ) {
        std::vector<int>   elig;
        std::vector<float> last_freq;
        std::vector<int>   gaps;
        for ( int k = 0; k < (int)tracks.size(); ++k ) {
            auto& tr = tracks[k];
            if ( tr.alive && !tr.dropped ) {
                elig.push_back( k );
                last_freq.push_back( tr.last_freq );
                gaps.push_back( tr.gap );
            }
        }
        if ( !elig.empty() ) {
            const auto assign = matchPeakTracks( peaks, last_freq, gaps, tol, cfg.max_gap );
            for ( size_t e = 0; e < elig.size(); ++e ) {
                auto& tr       = tracks[elig[e]];
                const int pk   = assign[e];
                const bool adv = tr.t.empty() || tr.t.back() != t;
                if ( pk >= 0 ) {
                    tr.last_freq = peaks[pk].freq;
                    tr.gap       = 0;
                    if ( adv ) {
                        tr.t.push_back( t );
                        tr.freq.push_back( peaks[pk].freq );
                        tr.amp.push_back( peaks[pk].amplitude );
                        tr.fwhm.push_back( peaks[pk].fwhm );
                        tr.q.push_back( peaks[pk].q );
                        tr.rel_power.push_back( peaks[pk].rel_power );
                    }
                } else if ( adv ) {
                    if ( ++tr.gap >= cfg.max_gap ) tr.dropped = true;
                }
            }
            const size_t cap = (size_t)std::max( 10, s.max_hist );
            for ( auto& tr : tracks ) {
                trimFront( tr.t, cap ); trimFront( tr.freq, cap ); trimFront( tr.amp, cap );
                trimFront( tr.fwhm, cap ); trimFront( tr.q, cap ); trimFront( tr.rel_power, cap );
            }
        }
    }

    if ( cfg.auto_track_new && !s.times.empty() ) {
        for ( const auto& p : peaks ) {
            if ( (int)tracks.size() >= std::max( 1, cfg.max_tracks ) ) break;
            if ( cfg.max_tracks <= 0 ) break;
            if ( !follows( p.freq, tol ) && addPeakTrack( *this, p ) )
                tracks.back().t.back() = t;
        }
    }

    if ( cfg.dump_scatter && !s.times.empty() && !peaks.empty() ) {
        const bool adv = scatter.t.empty() || scatter.t.back() != t;
        if ( adv ) {
            for ( const auto& pk : peaks ) {
                scatter.t.push_back( t );
                scatter.freq.push_back( pk.freq );
                scatter.amp.push_back( pk.amplitude );
                scatter.fwhm.push_back( pk.fwhm );
                scatter.q.push_back( pk.q );
                scatter.rel_power.push_back( pk.rel_power );
            }
            const size_t cap = (size_t)std::max( 10, s.max_hist );
            trimFront( scatter.t, cap ); trimFront( scatter.freq, cap ); trimFront( scatter.amp, cap );
            trimFront( scatter.fwhm, cap ); trimFront( scatter.q, cap ); trimFront( scatter.rel_power, cap );
        }
    }
}

void PeakTracker::clear() {
    tracks.clear();
    scatter.t.clear(); scatter.freq.clear(); scatter.amp.clear();
    scatter.fwhm.clear(); scatter.q.clear(); scatter.rel_power.clear();
    next_id = 1;
}

void PeakTracker::trimTo( int cap ) {
    const size_t c = (size_t)std::max( 10, cap );
    for ( auto& tr : tracks ) {
        trimFront( tr.t, c ); trimFront( tr.freq, c ); trimFront( tr.amp, c );
        trimFront( tr.fwhm, c ); trimFront( tr.q, c ); trimFront( tr.rel_power, c );
    }
    trimFront( scatter.t, c ); trimFront( scatter.freq, c ); trimFront( scatter.amp, c );
    trimFront( scatter.fwhm, c ); trimFront( scatter.q, c ); trimFront( scatter.rel_power, c );
}

bool frequencyResolution( const std::vector<PointSeries>& points, int hist_window,
                          float* df, float* fmax, int* n_samples ) {
    float mean_dt = 0.f;
    int   n_avail = 0;
    for ( const auto& tp : points ) {
        if ( tp.times.size() < 2 ) continue;
        mean_dt = ( tp.times.back() - tp.times.front() ) / (float)( (int)tp.times.size() - 1 );
        n_avail = (int)tp.times.size();
        break;
    }
    if ( mean_dt <= 0.f || n_avail < 2 ) return false;
    const int N = std::min( hist_window, n_avail );
    *df         = 1.f / ( (float)N * mean_dt );
    *fmax       = 0.5f / mean_dt;
    if ( n_samples ) *n_samples = n_avail;
    return true;
}

CursorReadout cursorReadout( const PointSpectrum& spec, float f ) {
    CursorReadout r;
    const int n = (int)spec.freq.size();
    if ( n < 2 || (int)spec.bins.size() != n ||
         f < spec.freq.front() || f > spec.freq.back() )
        return r;
    int k = 0;
    while ( k + 1 < n && spec.freq[k + 1] < f ) ++k;
    const double t = ( f - spec.freq[k] ) / ( spec.freq[k + 1] - spec.freq[k] );
    const std::complex<double> z =
        std::complex<double>( spec.bins[k] ) * ( 1.0 - t )
        + std::complex<double>( spec.bins[k + 1] ) * t;
    r.mag   = (float)( std::abs( z ) / (double)spec.win_n );
    r.phase = (float)std::arg( z );
    r.valid = true;
    return r;
}

BandStats bandStats( const PointSpectrum& spec, float band_lo, float band_hi ) {
    BandStats b;
    const int n = (int)spec.freq.size();
    for ( int k = 0; k < n; ++k ) {
        const double p = std::norm( spec.bins[k] ) / (double)( spec.win_n * spec.win_n );
        b.total_pow += p;
        if ( spec.freq[k] >= band_lo && spec.freq[k] <= band_hi )
            b.band_pow += p;
        const double m = std::abs( spec.bins[k] ) / (double)spec.win_n;
        b.centroid += spec.freq[k] * m * m;
    }
    if ( b.total_pow > 0.0 ) b.frac = b.band_pow / b.total_pow;
    if ( b.total_pow > 0.0 ) {
        double den = 0.0;
        for ( int k = 0; k < n; ++k ) {
            const double m = std::abs( spec.bins[k] ) / (double)spec.win_n;
            den += m * m;
        }
        if ( den > 0.0 ) b.centroid /= den; else b.centroid = 0.0;
    } else {
        b.centroid = 0.0;
    }
    return b;
}

float modeSpacing( const PointSpectrum& spec, const SpectralConfig& cfg ) {
    const auto peaks = detectPeaks( spec, cfg );
    if ( peaks.size() >= 2 ) return std::fabs( peaks[0].freq - peaks[1].freq );
    return 0.f;
}

}
