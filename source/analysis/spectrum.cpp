#include "analysis/spectrum.hpp"

#include "compute/host/fft.hpp"

#include <algorithm>
#include <cmath>

namespace PHOENIX::Analysis {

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
    default: // WindowFnGaussian — super-Gaussian: exp(-(x²)^N)
        for ( int i = 0; i < n; ++i ) {
            const float x = ( (float)i - half ) / ( sigma * half );
            win[i] = std::exp( -std::pow( x * x, (float)power ) );
        }
        break;
    }
}

void computeSpectrum( const float* samples, int n, float mean_dt_ps,
                      std::vector<float>& out_freq, std::vector<float>& out_mag,
                      const float* custom_win ) {
    if ( n < 2 || mean_dt_ps <= 0.f ) {
        out_freq.clear();
        out_mag.clear();
        return;
    }
    int N = 1;
    while ( N < n ) N <<= 1;
    std::vector<std::complex<float>> buf( N, { 0.f, 0.f } );
    for ( int i = 0; i < n; ++i ) {
        const float w = custom_win
            ? custom_win[i]
            : 0.5f * ( 1.f - std::cos( 2.f * 3.14159265358979f * i / (float)( n - 1 ) ) );
        buf[i] = { samples[i] * w, 0.f };
    }
    PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N, PHOENIX::Compute::Host::FFT::Direction::forward );
    const int half = N / 2 + 1;
    out_freq.resize( half );
    out_mag.resize( half );
    const float df = 1.0f / ( (float)N * mean_dt_ps );
    for ( int k = 0; k < half; ++k ) {
        out_freq[k] = (float)k * df;
        out_mag[k]  = std::abs( buf[k] ) / (float)n;
    }
}

void computeComplexSpectrum( const float* re_s, const float* im_s, int n, float mean_dt_ps,
                             std::vector<float>& out_freq, std::vector<float>& out_mag,
                             const float* custom_win ) {
    if ( n < 2 || mean_dt_ps <= 0.f ) {
        out_freq.clear();
        out_mag.clear();
        return;
    }
    int N = 1;
    while ( N < n ) N <<= 1;
    std::vector<std::complex<float>> buf( N, { 0.f, 0.f } );
    for ( int i = 0; i < n; ++i ) {
        const float w = custom_win
            ? custom_win[i]
            : 0.5f * ( 1.f - std::cos( 2.f * 3.14159265358979f * i / (float)( n - 1 ) ) );
        buf[i] = { re_s[i] * w, im_s[i] * w };
    }
    PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N, PHOENIX::Compute::Host::FFT::Direction::forward );
    const int half = N / 2 + 1;
    out_freq.resize( half );
    out_mag.resize( half );
    const float df = 1.0f / ( (float)N * mean_dt_ps );
    for ( int k = 0; k < half; ++k ) {
        out_freq[k] = (float)k * df;
        out_mag[k]  = std::abs( buf[k] ) / (float)n;
    }
}

std::vector<std::pair<float, float>> findSpectralPeaks(
    const std::vector<float>& freq, const std::vector<float>& mag,
    float threshold_frac, int max_peaks ) {
    if ( freq.empty() || mag.empty() ) return {};
    const float gmax   = *std::max_element( mag.begin(), mag.end() );
    const float thresh = gmax * threshold_frac;
    std::vector<std::pair<float, float>> peaks;
    for ( int k = 1; k + 1 < (int)mag.size(); ++k ) {
        if ( mag[k] > mag[k - 1] && mag[k] >= mag[k + 1] && mag[k] >= thresh )
            peaks.push_back( { freq[k], mag[k] } );
    }
    std::sort( peaks.begin(), peaks.end(),
               []( const auto& a, const auto& b ) { return a.second > b.second; } );
    if ( (int)peaks.size() > max_peaks ) peaks.resize( (size_t)max_peaks );
    return peaks;
}

} // namespace PHOENIX::Analysis
