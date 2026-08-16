#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>
#include "cuda/typedef.cuh"

namespace PHOENIX::Gui {

// How a complex matrix value is reduced to one displayable scalar.
// Shared by the 2D image, 3D surface, hover readout and envelope preview.
enum class DisplayMode { Abs2 = 0, Abs, Real, Imag, Phase };

inline bool isPhase( DisplayMode m ) { return m == DisplayMode::Phase; }

// Reduce a complex value to the scalar selected by the display mode.
inline double complexComponent( const Type::complex& z, DisplayMode mode ) {
    switch ( mode ) {
        case DisplayMode::Abs:   return (double)CUDA::sqrt( CUDA::abs2( z ) );
        case DisplayMode::Real:  return (double)CUDA::real( z );
        case DisplayMode::Imag:  return (double)CUDA::imag( z );
        case DisplayMode::Phase: return (double)CUDA::arg( z );
        default:                 return (double)CUDA::abs2( z );
    }
}

// Optional log10 display transform (never applied to phase values).
inline double displayValue( double raw, bool log_scale, bool is_phase ) {
    if ( log_scale && !is_phase )
        return std::log10( std::max( raw, 1e-30 ) );
    return raw;
}

// FFT-shift index remapping: shifts DC from corners to centre.
// Maps display pixel (r,c) back to the source layout ((r+H/2)%H, (c+W/2)%W).
inline int fftShiftIndex( int r, int c, int W, int H, bool enabled ) {
    if ( enabled ) {
        r = ( r + H / 2 ) % H;
        c = ( c + W / 2 ) % W;
    }
    return r * W + c;
}

// Single-axis FFT-shift: shift one display index back to source layout.
// (0,0) top-left is the DC corner in the unshifted layout.
inline int fftShiftCoord( int i, int size, bool enabled ) {
    return enabled ? ( i + size / 2 ) % size : i;
}

// Colormap range determination shared by all colorized views:
// phase mode locks to [-pi, pi], a manual range is passed through the log
// transform, and otherwise the data is scanned via the accessor.
struct RangeOptions {
    bool   is_phase         = false;
    bool   use_manual_range = false;
    double manual_min       = 0.0;
    double manual_max       = 1.0;
    bool   log_scale        = false;
};

template <typename Accessor> // double( size_t i ), already display-transformed
inline std::pair<double, double> computeValueRange( size_t n, Accessor&& value, const RangeOptions& opt ) {
    if ( opt.is_phase )
        return { -std::numbers::pi, std::numbers::pi };
    if ( opt.use_manual_range ) {
        double vmin = opt.manual_min;
        double vmax = opt.manual_max;
        if ( opt.log_scale ) {
            vmin = std::log10( std::max( vmin, 1e-30 ) );
            vmax = std::log10( std::max( vmax, 1e-30 ) );
        }
        return { vmin, vmax };
    }
    double vmin =  std::numeric_limits<double>::max();
    double vmax = -std::numeric_limits<double>::max();
    for ( size_t i = 0; i < n; i++ ) {
        const double v = value( i );
        if ( v < vmin ) vmin = v;
        if ( v > vmax ) vmax = v;
    }
    if ( vmax - vmin < 1e-30 ) vmax = vmin + 1e-30;
    return { vmin, vmax };
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
