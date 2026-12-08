#pragma once

#ifdef SFML_RENDER

/**
 * @file pixel_blit.hpp
 * @brief The single colorization path from a host data buffer to a PixelImage.
 *
 * Shared by PanelManager and the snapshot-comparison window, so the two can never
 * drift in how a complex or real buffer becomes colours.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include "core/types.hpp"
#include "misc/colormap.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Colorization options for one blit.
 */
struct BlitOptions {
    DisplayMode display_mode      = DisplayMode::Abs2; ///< how a complex value is reduced.
    bool        log_scale         = false;             ///< apply the log10 display transform.
    bool        fft_shift         = false;             ///< remap indices so DC is centred.
    bool        use_manual_range  = false;             ///< use manual_min/manual_max.
    double      manual_min        = 0.0; ///< manual range lower bound.
    double      manual_max        = 1.0; ///< manual range upper bound.
    int         stride            = 1; ///< subsample: render every Nth element per axis
    double      extra_raw_min     = std::numeric_limits<double>::infinity();  ///< Raw (pre-log) component minimum of data drawn on top of this image (refined levels); folded into the auto range and the reported raw range. Infinity (with extra_raw_max -infinity) means none.
    double      extra_raw_max     = -std::numeric_limits<double>::infinity(); ///< Raw component maximum of the data drawn on top; see extra_raw_min.
};

/**
 * @brief The value ranges the blit used, so a caller can label a colorbar, publish
 * a history sample or set a result range.
 */
struct BlitRange {
    double vmin = 0.0, vmax = 1.0;       ///< autoscale/colormap range (display-transformed)
    double raw_min = 0.0, raw_max = 0.0; ///< pre-log component range (for history)
    bool   valid  = false;               ///< false when nothing was drawn.
};

template <typename T>
/**
 * @brief Maps every sampled cell of @p data through the display transform and @p cp into @p img and uploads it.
 *
 * The colorizing pass of pixelBlit(), also used on its own for data that shares another image's colour scale (refined levels).
 * `img` must already be sized for `opt.stride` (`ceil(W/stride)` x `ceil(H/stride)` texels); values outside [vmin, vmax] clamp to the
 * colormap ends and a degenerate range maps to the first colour. Disjoint pixels are written in parallel.
 * @tparam T Sample element type, complex or real.
 * @param[in,out] img [PixelImage&] Image receiving the colours; sized for @p opt.stride by the caller.
 * @param[in] data [const T*] Row-major source samples of img.width x img.height cells.
 * @param[in] opt [const BlitOptions&] Display mode, FFT shift, log scale and stride; the range fields are ignored.
 * @param[in,out] cp [ColorPalette&] Palette that maps normalized values to colours.
 * @param[in] vmin [double] Display-transformed value mapped to the first colour.
 * @param[in] vmax [double] Display-transformed value mapped to the last colour.
 */
void pixelColorize( PixelImage& img, const T* data, const BlitOptions& opt, ColorPalette& cp, double vmin, double vmax ) {
    const int  W = img.width, H = img.height;
    const bool is_phase = isPhase( opt.display_mode );
    const int  stride   = std::max( 1, opt.stride );
    const int  cols_s   = ( W + stride - 1 ) / stride;
    const int  rows_s   = ( H + stride - 1 ) / stride;
    const double rng   = vmax - vmin;
    const double scale = ( rng > 0.0 && std::isfinite( rng ) ) ? 1.0 / rng : 0.0;
#pragma omp parallel for schedule( static )
    for ( int ri = 0; ri < rows_s; ri++ ) {
        for ( int ci = 0; ci < cols_s; ci++ ) {
            const int    idx = fftShiftIndex( std::min( ri * stride, H - 1 ), std::min( ci * stride, W - 1 ), W, H, opt.fft_shift );
            double       raw;
            if constexpr ( std::is_same_v<T, Type::complex> )
                raw = complexComponent( data[idx], opt.display_mode );
            else
                raw = (double)data[idx];
            const double t  = ( displayValue( raw, opt.log_scale, is_phase ) - vmin ) * scale;
            const double tc = std::max( 0.0, std::min( 1.0, t ) );
            auto& col = cp.getColor( tc );
            img.setColor( ri * cols_s + ci, col.r, col.g, col.b );
        }
    }
    img.upload();
}

template <typename T>
/**
 * @brief Colorizes @p data into @p img using @p cp.
 *
 * `img.width` and `img.height` define the source grid, so @p count must be at least
 * W*H. The texture is `ceil(W/stride)` x `ceil(H/stride)` texels, one colormap
 * colour per sampled cell, and @p img is re-initialized when its sampling does not
 * match `opt.stride`.
 * One pass collects the raw, non-log component range for history and result
 * publishing, plus the display-transformed range when the colormap range is auto.
 * Phase and manual ranges come from the options instead, so their raw range needs a
 * short second loop. The range of data drawn on top (`opt.extra_raw_min/max`) is folded
 * into both the auto range and the reported raw range, so the two share one scale.
 * @tparam T Sample element type, complex or real.
 * @param[in,out] img [PixelImage&] Image receiving the colours; re-initialized when its stride differs from @p opt.
 * @param[in] data [const T*] Row-major source samples of img.width x img.height cells.
 * @param[in] count [std::size_t] Number of elements in @p data; at least img.width * img.height.
 * @param[in] opt [const BlitOptions&] Display mode, FFT shift, log scale, range and stride settings.
 * @param[in,out] cp [ColorPalette&] Palette that maps normalized values to colours.
 * @return [BlitRange] The ranges the blit used; `.valid` is false when nothing was drawn, e.g.
 *         an empty image or a short buffer.
 */
BlitRange pixelBlit( PixelImage& img, const T* data, std::size_t count,
                     const BlitOptions& opt, ColorPalette& cp ) {
    BlitRange range;
    const int W = img.width, H = img.height;
    if ( W == 0 || H == 0 ) return range;
    if ( !data || count < (std::size_t)W * (std::size_t)H ) return range;

    const bool is_phase = isPhase( opt.display_mode );
    const int  stride   = std::max( 1, opt.stride );
    const int  cols_s   = ( W + stride - 1 ) / stride;
    const int  rows_s   = ( H + stride - 1 ) / stride;

    if ( img.stride != stride || img.tex_w != cols_s || img.tex_h != rows_s )
        img.init( W, H, stride );

    auto rawVal = [&]( int i ) -> double {
        if constexpr ( std::is_same_v<T, Type::complex> )
            return complexComponent( data[i], opt.display_mode );
        else
            return (double)data[i];
    };
    auto sampleIdx = [&]( int ri, int ci ) -> int {
        return fftShiftIndex( std::min( ri * stride, H - 1 ), std::min( ci * stride, W - 1 ),
                              W, H, opt.fft_shift );
    };

    double hmax = -std::numeric_limits<double>::max();
    double hmin =  std::numeric_limits<double>::max();
    auto sampledDisplay = [&]( size_t i ) {
        const double raw = rawVal( sampleIdx( (int)( i / cols_s ), (int)( i % cols_s ) ) );
        if ( raw > hmax ) hmax = raw;
        if ( raw < hmin ) hmin = raw;
        return displayValue( raw, opt.log_scale, is_phase );
    };
    auto [vmin, vmax] = computeValueRange(
        (size_t)rows_s * (size_t)cols_s, sampledDisplay,
        { is_phase, opt.use_manual_range, opt.manual_min, opt.manual_max, opt.log_scale } );

    if ( is_phase || opt.use_manual_range ) {
        for ( int ri = 0; ri < rows_s; ri++ )
            for ( int ci = 0; ci < cols_s; ci++ ) {
                const double raw = rawVal( sampleIdx( ri, ci ) );
                if ( raw > hmax ) hmax = raw;
                if ( raw < hmin ) hmin = raw;
            }
    }

    if ( opt.extra_raw_min <= opt.extra_raw_max ) {
        hmin = std::min( hmin, opt.extra_raw_min );
        hmax = std::max( hmax, opt.extra_raw_max );
        if ( !is_phase && !opt.use_manual_range ) {
            vmin = std::min( vmin, displayValue( opt.extra_raw_min, opt.log_scale, false ) );
            vmax = std::max( vmax, displayValue( opt.extra_raw_max, opt.log_scale, false ) );
        }
    }

    range.vmin = vmin;
    range.vmax = vmax;
    range.raw_min = hmin;
    range.raw_max = hmax;
    range.valid   = true;

    pixelColorize<T>( img, data, opt, cp, vmin, vmax );
    return range;
}

}

#endif
