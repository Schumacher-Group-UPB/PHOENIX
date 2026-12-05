/**
 * @file kymograph.cpp
 * @brief Kymograph transforms: spatial and temporal spectra over cut frames.
 */

#include "analysis/kymograph.hpp"
#include "analysis/grid_coords.hpp"

#include <algorithm>
#include <cmath>

#include "compute/host/fft.hpp"

namespace PHOENIX::Analysis {

const std::deque<std::vector<float>>* cutComponent( const CutSeries& c, CutComp comp, bool* do_abs2 ) {
    *do_abs2 = ( comp == CutComp::Abs2 );
    switch ( comp ) {
        case CutComp::Re:  return &c.frames_re;
        case CutComp::Im:  return &c.frames_im;
        case CutComp::Arg: return &c.frames_arg;
        default:           return &c.frames_abs;
    }
}

std::vector<float> cutDisplay( const CutSeries& c, int hist_window, CutComp comp,
                               int* n_frames, int* n_cols, int* frame_offset ) {
    int off = 0;
    const int nf = c.windowFrames( hist_window, &off );
    bool do_abs2 = false;
    const auto* src = cutComponent( c, comp, &do_abs2 );
    const int nc = c.slice_len;
    std::vector<float> flat( (size_t)nf * (size_t)nc, 0.f );
    for ( int r = 0; r < nf; ++r ) {
        const auto& row = ( *src )[off + r];
        for ( int k = 0; k < nc; ++k ) {
            float v = ( k < (int)row.size() ) ? row[k] : 0.f;
            if ( do_abs2 ) v *= v;
            flat[(size_t)r * (size_t)nc + k] = v;
        }
    }
    if ( n_frames ) *n_frames = nf;
    if ( n_cols )   *n_cols   = nc;
    if ( frame_offset ) *frame_offset = off;
    return flat;
}

float hannCoeff( int i, int n ) {
    return 0.5f * ( 1.f - std::cos( 2.f * 3.14159265358979f * (float)i / (float)( n - 1 ) ) );
}

void computeKymoSpatialFft( const std::vector<float>& flat, int n_frames, int n_cols,
                            double phys_len, KymoSpatialFft& out ) {
    out = KymoSpatialFft{};
    if ( n_cols < 4 || phys_len <= 0.0 ) return;
    int N_sfft = 1;
    while ( N_sfft < n_cols ) N_sfft <<= 1;
    const int half_s = N_sfft / 2 + 1;
    out.half_s   = half_s;
    out.n_frames = n_frames;
    out.cmplx.assign( (size_t)n_frames * (size_t)half_s, std::complex<float>{ 0.f, 0.f } );
    for ( int r = 0; r < n_frames; ++r ) {
        std::vector<std::complex<float>> buf( N_sfft, { 0.f, 0.f } );
        for ( int c = 0; c < n_cols; ++c )
            buf[c] = { flat[(size_t)r * (size_t)n_cols + c] * hannCoeff( c, n_cols ), 0.f };
        PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N_sfft,
                                                  PHOENIX::Compute::Host::FFT::Direction::forward );
        for ( int k = 0; k < half_s; ++k )
            out.cmplx[(size_t)r * (size_t)half_s + k] = buf[k] / (float)n_cols;
    }
    out.k_max = ( 2.0 * 3.14159265358979 / phys_len ) * (double)( half_s - 1 );
}

void computeKymoTemporalFft( const std::vector<float>& flat, int n_frames, int n_cols,
                             const std::deque<float>& times, int frame_offset,
                             KymoTemporalFft& out ) {
    out = KymoTemporalFft{};
    if ( n_frames < 4 ) return;
    const float mean_dt = ( n_frames >= 2 )
        ? ( times[frame_offset + n_frames - 1] - times[frame_offset] ) / (float)( n_frames - 1 )
        : 1.f;
    if ( mean_dt <= 0.f ) return;
    int N_tfft = 1;
    while ( N_tfft < n_frames ) N_tfft <<= 1;
    const int half_t = N_tfft / 2 + 1;
    out.half_t = half_t;
    out.n_cols = n_cols;
    out.cmplx.assign( (size_t)half_t * (size_t)n_cols, std::complex<float>{ 0.f, 0.f } );
    for ( int c = 0; c < n_cols; ++c ) {
        std::vector<std::complex<float>> buf( N_tfft, { 0.f, 0.f } );
        for ( int r = 0; r < n_frames; ++r )
            buf[r] = { flat[(size_t)r * (size_t)n_cols + c] * hannCoeff( r, n_frames ), 0.f };
        PHOENIX::Compute::Host::FFT::transform_1d( buf.data(), N_tfft,
                                                  PHOENIX::Compute::Host::FFT::Direction::forward );
        for ( int k = 0; k < half_t; ++k )
            out.cmplx[(size_t)k * (size_t)n_cols + c] = buf[k] / (float)n_frames;
    }
    out.f_max = (double)( half_t - 1 ) / ( (double)N_tfft * (double)mean_dt );
}

void argmaxTrack( const std::vector<float>& flat, int n_frames, int n_cols,
                  const std::deque<float>& times, int frame_offset,
                  double phys_len, ArgmaxTrack& out ) {
    out = ArgmaxTrack{};
    if ( phys_len <= 0.0 ) return;
    out.x.resize( (size_t)n_frames );
    out.y.resize( (size_t)n_frames );
    const GridAxis axis = GridAxis::of( phys_len, n_cols );
    for ( int r = 0; r < n_frames; ++r ) {
        int   best = 0;
        float bestv = flat[(size_t)r * (size_t)n_cols];
        for ( int c = 1; c < n_cols; ++c ) {
            const float val = flat[(size_t)r * (size_t)n_cols + c];
            if ( val > bestv ) { bestv = val; best = c; }
        }
        out.x[r] = (float)axis.at( best );
        out.y[r] = times[frame_offset + r];
    }
}

}
