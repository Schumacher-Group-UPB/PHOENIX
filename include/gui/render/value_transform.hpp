#pragma once

#ifdef SFML_RENDER

/**
 * @file value_transform.hpp
 * @brief Complex-value reduction, display transforms and colormap-range helpers.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX::Gui {

/**
 * @brief How a complex matrix value is reduced to one displayable scalar.
 *
 * Shared by the 2D image, 3D surface, hover readout and envelope preview. Abs2 =
 * |z|^2, Abs = |z|, Real = Re(z), Imag = Im(z), Phase = arg(z).
 */
enum class DisplayMode { Abs2 = 0, Abs, Real, Imag, Phase };

/**
 * @brief Whether @p m displays the complex phase (locks the colormap to [-pi, pi]).
 * @param[in] m [DisplayMode] Display mode to test.
 * @return [bool] True for DisplayMode::Phase.
 */
inline bool isPhase( DisplayMode m ) { return m == DisplayMode::Phase; }

/**
 * @brief Reduce a complex value to the scalar selected by the display mode.
 * @param[in] z [const Type::complex&] Complex value.
 * @param[in] mode [DisplayMode] Component to extract.
 * @return [double] The selected scalar, in double precision.
 */
inline double complexComponent( const Type::complex& z, DisplayMode mode ) {
    switch ( mode ) {
        case DisplayMode::Abs:   return (double)Math::sqrt( Math::abs2( z ) );
        case DisplayMode::Real:  return (double)Math::real( z );
        case DisplayMode::Imag:  return (double)Math::imag( z );
        case DisplayMode::Phase: return (double)Math::arg( z );
        default:                 return (double)Math::abs2( z );
    }
}

/**
 * @brief Optional log10 display transform (never applied to phase values).
 * @param[in] raw [double] Raw component value.
 * @param[in] log_scale [bool] True to take log10 of the value, floored at 1e-30.
 * @param[in] is_phase [bool] True for phase data, which is passed through unchanged.
 * @return [double] Value to display.
 */
inline double displayValue( double raw, bool log_scale, bool is_phase ) {
    if ( log_scale && !is_phase )
        return std::log10( std::max( raw, 1e-30 ) );
    return raw;
}

/**
 * @brief Sign-preserving log10(1 + |v|) display transform for signed data such as Re and Im parts.
 * @param[in] v [double] Raw signed value.
 * @return [double] copysign( log10( 1 + |v| ), v ).
 */
inline double signedLogValue( double v ) {
    return std::copysign( std::log10( 1.0 + std::abs( v ) ), v );
}

/**
 * @brief Makes heatmap input safe for ImPlot, which indexes its colormap table with the normalised value.
 * A non-finite sample or colour bound (a diverged run) would turn that index into garbage and abort
 * inside ImPlot. Non-finite samples are replaced by the lower bound, a non-finite bound by the
 * matching finite extent of the data, and an empty range is widened to 1e-30.
 * Call it when the data is built (not per frame) and pass NaN bounds for an automatic range.
 * @param[in,out] data [std::vector<float>&] Row-major heatmap values; non-finite entries are overwritten.
 * @param[in,out] vmin [double&] Lower colour bound; a non-finite value is replaced by the data minimum.
 * @param[in,out] vmax [double&] Upper colour bound; a non-finite value is replaced by the data maximum.
 */
inline void sanitizeHeatmap( std::vector<float>& data, double& vmin, double& vmax ) {
    bool   all_finite = true;
    double lo = 0.0, hi = 0.0;
    bool   seen = false;
    for ( float x : data ) {
        if ( !std::isfinite( x ) ) { all_finite = false; continue; }
        lo = seen ? std::min( lo, (double)x ) : (double)x;
        hi = seen ? std::max( hi, (double)x ) : (double)x;
        seen = true;
    }
    if ( !std::isfinite( vmin ) ) vmin = lo;
    if ( !std::isfinite( vmax ) ) vmax = hi;
    if ( vmax - vmin < 1e-30 ) vmax = vmin + 1e-30;
    if ( all_finite ) return;
    for ( float& x : data )
        if ( !std::isfinite( x ) ) x = (float)vmin;
}

/**
 * @brief FFT-shift index remapping: moves DC from the corners to the centre.
 *
 * Maps display pixel (r,c) back to the source layout ((r+H/2)%H, (c+W/2)%W).
 * @param[in] r [int] Display row.
 * @param[in] c [int] Display column.
 * @param[in] W [int] Grid width in cells.
 * @param[in] H [int] Grid height in cells.
 * @param[in] enabled [bool] True to apply the shift; otherwise the index is unchanged.
 * @return [int] Linear row-major source index.
 */
inline int fftShiftIndex( int r, int c, int W, int H, bool enabled ) {
    if ( enabled ) {
        r = ( r + H / 2 ) % H;
        c = ( c + W / 2 ) % W;
    }
    return r * W + c;
}

/**
 * @brief Single-axis FFT-shift: shift one display index back to source layout.
 * (0,0) top-left is the DC corner in the unshifted layout.
 * @param[in] i [int] Display index along the axis.
 * @param[in] size [int] Axis length in cells.
 * @param[in] enabled [bool] True to apply the shift; otherwise the index is unchanged.
 * @return [int] Source index along the axis.
 */
inline int fftShiftCoord( int i, int size, bool enabled ) {
    return enabled ? ( i + size / 2 ) % size : i;
}

/**
 * @brief Colormap range determination shared by all colorized views.
 *
 * Phase mode locks to [-pi, pi], a manual range is passed through the log
 * transform, and otherwise the data is scanned via the accessor.
 */
struct RangeOptions {
    bool   is_phase         = false; ///< phase mode locks the range to [-pi, pi].
    bool   use_manual_range = false; ///< use manual_min/manual_max.
    double manual_min       = 0.0;   ///< manual range lower bound.
    double manual_max       = 1.0;   ///< manual range upper bound.
    bool   log_scale        = false; ///< apply the log10 transform to a manual range.
};

template <typename Accessor>
/**
 * @brief Computes the (vmin, vmax) colormap range over @p n values from @p value.
 * @tparam Accessor Callable type returning the display-transformed value for an index.
 * @param[in] n [size_t] Number of values.
 * @param[in] value [Accessor&&] `double(size_t i)`, already display-transformed.
 * @param[in] opt [const RangeOptions&] Phase, manual range and log-scale settings.
 * @return [std::pair<double, double>] The (vmin, vmax) range.
 */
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

}

#endif
