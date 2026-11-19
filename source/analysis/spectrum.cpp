/**
 * @file spectrum.cpp
 * @brief Window functions, one-sided FFTs and spectral peak characterisation.
 */

#include "analysis/spectrum.hpp"

#include "compute/host/fft.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Windows and zero-padded transform shared by the real and complex entry points.
 * Pads to the next power of two and keeps the one-sided raw bins; a null window
 * pointer selects Hann. Returns empty output for fewer than two samples or a
 * non-positive spacing.
 * @param[in] re_s [const float*] Real parts of the samples; null yields empty output.
 * @param[in] im_s [const float*] Imaginary parts, or null for real input.
 * @param[in] n [int] Number of samples.
 * @param[in] mean_dt_ps [float] Mean sample spacing (ps).
 * @param[in] custom_win [const float*] Per-sample window of length @p n, or null for Hann.
 * @param[out] out_freq [std::vector<float>&] Receives the N/2+1 bin frequencies (1/ps); cleared first.
 * @param[out] out_bins [std::vector<std::complex<float>>&] Receives the N/2+1 unnormalised complex bins; cleared first.
 */
void windowedFft( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                  const float* custom_win,
                  std::vector<float>& out_freq, std::vector<std::complex<float>>& out_bins ) {
    out_freq.clear();
    out_bins.clear();
    if ( n < 2 || mean_dt_ps <= 0.f || !re_s ) return;
    int N = 1;
    while ( N < n ) N <<= 1;
    std::vector<std::complex<float>> buf( N, { 0.f, 0.f } );
    for ( int i = 0; i < n; ++i ) {
        const float w = custom_win
            ? custom_win[i]
            : 0.5f * ( 1.f - std::cos( 2.f * 3.14159265358979f * i / (float)( n - 1 ) ) );
        buf[i] = im_s
            ? std::complex<float>( re_s[i] * w, im_s[i] * w )
            : std::complex<float>( re_s[i] * w, 0.f );
    }
    PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N, PHOENIX::Compute::Host::FFT::Direction::forward );
    const int half = N / 2 + 1;
    out_freq.resize( half );
    out_bins.resize( half );
    const float df = 1.0f / ( (float)N * mean_dt_ps );
    for ( int k = 0; k < half; ++k ) {
        out_freq[k] = (float)k * df;
        out_bins[k] = buf[k];
    }
}

/**
 * @brief Scales bin moduli by the sample count.
 * @param[in] bins [const std::vector<std::complex<float>>&] One-sided complex bins.
 * @param[in] n [int] Sample count of the original signal.
 * @return [std::vector<float>] |bin|/@p n for every bin.
 */
std::vector<float> magnitudes( const std::vector<std::complex<float>>& bins, int n ) {
    std::vector<float> out( bins.size() );
    for ( size_t k = 0; k < bins.size(); ++k )
        out[k] = std::abs( bins[k] ) / (float)n;
    return out;
}

}

void buildWindowFn( std::vector<float>& win, int n, int type, float sigma, int power ) {
    win.resize( n );
    const float half = 0.5f * (float)( n - 1 );
    constexpr float pi = 3.14159265358979f;
    switch ( type ) {
    case WindowFnHann:
        for ( int i = 0; i < n; ++i )
            win[i] = 0.5f * ( 1.f - std::cos( 2.f * pi * i / (float)( n - 1 ) ) );
        break;
    case WindowFnBlackman:
        for ( int i = 0; i < n; ++i ) {
            const float t = 2.f * pi * i / (float)( n - 1 );
            win[i] = 0.42f - 0.5f * std::cos( t ) + 0.08f * std::cos( 2.f * t );
        }
        break;
    case WindowFnFlat:
        for ( int i = 0; i < n; ++i ) win[i] = 1.f;
        break;
    default:
        for ( int i = 0; i < n; ++i ) {
            const float x = ( (float)i - half ) / ( sigma * half );
            win[i] = std::exp( -std::pow( x * x, (float)power ) );
        }
        break;
    }
}

void computeSpectrumBins( const float* samples, int n, float mean_dt_ps,
                          std::vector<float>& out_freq, std::vector<std::complex<float>>& out_bins,
                          const float* custom_win ) {
    windowedFft( samples, nullptr, n, mean_dt_ps, custom_win, out_freq, out_bins );
}

void computeComplexSpectrumBins( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                                 std::vector<float>& out_freq, std::vector<std::complex<float>>& out_bins,
                                 const float* custom_win ) {
    windowedFft( re_s, im_s, n, mean_dt_ps, custom_win, out_freq, out_bins );
}

void computeSpectrum( const float* samples, int n, float mean_dt_ps,
                      std::vector<float>& out_freq, std::vector<float>& out_mag,
                      const float* custom_win ) {
    std::vector<std::complex<float>> bins;
    computeSpectrumBins( samples, n, mean_dt_ps, out_freq, bins, custom_win );
    out_mag = magnitudes( bins, n );
}

void computeComplexSpectrum( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                             std::vector<float>& out_freq, std::vector<float>& out_mag,
                             const float* custom_win ) {
    std::vector<std::complex<float>> bins;
    computeComplexSpectrumBins( re_s, im_s, n, mean_dt_ps, out_freq, bins, custom_win );
    out_mag = magnitudes( bins, n );
}

std::vector<SpectralPeak> analyzeSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_rel, int max_count ) {
    if ( freq.empty() || mag.empty() ) return {};
    const float gmax = *std::max_element( mag.begin(), mag.end() );
    if ( gmax <= 0.f ) return {};
    const float thresh = gmax * std::clamp( threshold_rel, 0.f, 1.f );
    const float df     = ( freq.size() >= 2 ) ? ( freq[1] - freq[0] ) : 1.f;

    struct Candidate { int bin; float amp; };
    std::vector<Candidate> cands;
    for ( int k = 1; k + 1 < (int)mag.size(); ++k ) {
        if ( mag[k] > mag[k - 1] && mag[k] >= mag[k + 1] && mag[k] >= thresh )
            cands.push_back( { k, mag[k] } );
    }
    std::sort( cands.begin(), cands.end(),
               []( const Candidate& a, const Candidate& b ) { return a.amp > b.amp; } );
    if ( (int)cands.size() > max_count ) cands.resize( (size_t)max_count );

    double total_pow = 0.0;
    for ( float m : mag ) total_pow += (double)m * (double)m;

    std::vector<SpectralPeak> out;
    out.reserve( cands.size() );
    for ( const auto& c : cands ) {
        SpectralPeak p;
        p.bin = c.bin;
        const float y0 = mag[c.bin - 1];
        const float y1 = mag[c.bin];
        const float y2 = mag[c.bin + 1];
        float d = 0.f;
        const float denom = y0 - 2.f * y1 + y2;
        if ( std::fabs( denom ) > 1e-12f ) {
            d = std::clamp( 0.5f * ( y0 - y2 ) / denom, -0.5f, 0.5f );
        }
        p.freq      = freq[c.bin] + d * df;
        p.amplitude = std::max( 0.f, y1 - 0.25f * ( y0 - y2 ) * d );

        const float half = p.amplitude * 0.5f;
        auto crossing = [&]( int start, int step ) -> float {
            int k = start;
            while ( k >= 0 && k < (int)mag.size() ) {
                if ( mag[k] <= half ) {
                    const int kp = k - step;
                    if ( kp < 0 || kp >= (int)mag.size() ) return -1.f;
                    const float m_hi = mag[kp], m_lo = mag[k];
                    if ( m_hi <= m_lo ) return -1.f;
                    const float frac = ( m_hi - half ) / ( m_hi - m_lo );
                    return freq[kp] + frac * ( freq[k] - freq[kp] );
                }
                k += step;
            }
            return -1.f;
        };
        const float f_left  = crossing( c.bin - 1, -1 );
        const float f_right = crossing( c.bin + 1, +1 );
        if ( f_left >= 0.f && f_right >= 0.f ) {
            p.fwhm = f_right - f_left;
            p.q    = ( p.fwhm > 0.f ) ? p.freq / p.fwhm : 0.f;
        }

        double band_pow = 0.0;
        const bool have_band = ( p.fwhm > 0.f && f_left >= 0.f && f_right >= 0.f );
        for ( int k = 0; k < (int)mag.size(); ++k ) {
            if ( have_band ? ( freq[k] >= f_left && freq[k] <= f_right )
                           : ( k >= c.bin - 1 && k <= c.bin + 1 ) )
                band_pow += (double)mag[k] * (double)mag[k];
        }
        p.rel_power = ( total_pow > 0.0 ) ? (float)( band_pow / total_pow ) : 0.f;

        out.push_back( p );
    }
    std::sort( out.begin(), out.end(),
               []( const SpectralPeak& a, const SpectralPeak& b ) { return a.amplitude > b.amplitude; } );
    return out;
}

std::vector<std::pair<float, float>> findSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_frac, int max_peaks ) {
    std::vector<std::pair<float, float>> out;
    for ( const auto& p : analyzeSpectralPeaks( freq, mag, threshold_frac, max_peaks ) )
        out.push_back( { p.freq, p.amplitude } );
    return out;
}

LinearFit fitline( const std::vector<float>& x, const std::vector<float>& y ) {
    LinearFit f;
    if ( x.size() != y.size() || x.size() < 2 ) return f;
    const size_t n = x.size();
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    for ( size_t i = 0; i < n; ++i ) {
        sx  += x[i];
        sy  += y[i];
        sxx += (double)x[i] * x[i];
        sxy += (double)x[i] * y[i];
    }
    const double denom = (double)n * sxx - sx * sx;
    if ( std::fabs( denom ) < 1e-12 ) return f;
    f.slope     = (double)( (double)n * sxy - sx * sy ) / denom;
    f.intercept = ( sy - f.slope * sx ) / (double)n;

    const double ybar = sy / (double)n;
    double ss_tot = 0.0, ss_res = 0.0;
    for ( size_t i = 0; i < n; ++i ) {
        const double ye = f.slope * x[i] + f.intercept;
        const double dy = y[i] - ybar;
        const double r  = y[i] - ye;
        ss_tot += dy * dy;
        ss_res += r * r;
    }
    f.r2    = ( ss_tot > 0.0 ) ? (float)( 1.0 - ss_res / ss_tot ) : 0.f;
    f.valid = true;
    return f;
}

std::vector<int> matchPeakTracks(
    const std::vector<SpectralPeak>& peaks,
    const std::vector<float>& last_freq, const std::vector<int>& gap,
    float tolerance_ps, int max_gap ) {
    const size_t nt = last_freq.size();
    std::vector<int> assign( nt, -1 );
    if ( tolerance_ps <= 0.f || peaks.empty() || nt == 0 ) return assign;

    struct Cand { float d; int tr; int pk; };
    std::vector<Cand> pool;
    for ( size_t tr = 0; tr < nt; ++tr ) {
        if ( gap[tr] >= max_gap ) continue;
        for ( size_t pk = 0; pk < peaks.size(); ++pk ) {
            const float d = std::fabs( peaks[pk].freq - last_freq[tr] );
            if ( d <= tolerance_ps ) pool.push_back( { d, (int)tr, (int)pk } );
        }
    }
    std::sort( pool.begin(), pool.end(),
               []( const Cand& a, const Cand& b ) { return a.d < b.d; } );

    std::vector<char> peak_taken( peaks.size(), 0 );
    for ( const auto& c : pool ) {
        if ( assign[c.tr] >= 0 || peak_taken[c.pk] ) continue;
        assign[c.tr] = c.pk;
        peak_taken[c.pk] = 1;
    }
    return assign;
}

float growthRate( const std::vector<float>& t, const std::vector<float>& amp ) {
    if ( t.size() != amp.size() || t.size() < 3 )
        return std::numeric_limits<float>::quiet_NaN();
    std::vector<float> lx, ly;
    lx.reserve( t.size() );
    ly.reserve( t.size() );
    for ( size_t i = 0; i < t.size(); ++i ) {
        if ( amp[i] > 1e-12f ) { lx.push_back( t[i] ); ly.push_back( std::log( amp[i] ) ); }
    }
    if ( lx.size() < 3 ) return std::numeric_limits<float>::quiet_NaN();
    const auto f = fitline( lx, ly );
    return f.valid ? f.slope : std::numeric_limits<float>::quiet_NaN();
}

float firstOnset( const std::vector<float>& t, const std::vector<float>& amp, float frac ) {
    if ( t.size() != amp.size() || t.empty() )
        return std::numeric_limits<float>::quiet_NaN();
    float mx = 0.f;
    for ( float a : amp ) mx = std::max( mx, a );
    if ( mx <= 0.f ) return std::numeric_limits<float>::quiet_NaN();
    const float th = mx * std::clamp( frac, 0.f, 1.f );
    for ( size_t i = 0; i < t.size(); ++i )
        if ( amp[i] >= th ) return t[i];
    return std::numeric_limits<float>::quiet_NaN();
}

}
