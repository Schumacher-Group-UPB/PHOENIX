#pragma once

#ifdef SFML_RENDER

/**
 * @file pixel_blit.hpp
 * @brief The single colorization path from a host data buffer to a PixelImage.
 *
 * Shared by PanelManager (live matrix panels) and the snapshot-comparison
 * window, so the two can never drift in how a complex/real buffer becomes
 * colours. Options mirror the MatrixPanel fields that drive the 2D blit
 * (matrix_panel_state.hpp).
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

/** @brief Colorization options for one blit. */
struct BlitOptions {
    DisplayMode display_mode      = DisplayMode::Abs2; ///< how a complex value is reduced.
    bool        log_scale         = false;             ///< apply the log10 display transform.
    bool        fft_shift         = false;             ///< remap indices so DC is centred.
    bool        use_manual_range  = false;             ///< use manual_min/manual_max.
    double      manual_min        = 0.0; ///< manual range lower bound.
    double      manual_max        = 1.0; ///< manual range upper bound.
    int         stride            = 1; ///< subsample: render every Nth element per axis
};

/**
 * @brief The value ranges the blit actually used, returned so a caller can label a
 * colorbar / publish a history sample / set a result range.
 */
struct BlitRange {
    double vmin = 0.0, vmax = 1.0;       ///< autoscale/colormap range (display-transformed)
    double raw_min = 0.0, raw_max = 0.0; ///< pre-log component range (for history)
    bool   valid  = false;               ///< false when nothing was drawn.
};

/**
 * @brief Colorize `data` (count elements, complex or real) into `img` using `cp`.
 *
 * `img.width`/`img.height` define the SOURCE grid, so `count` must be >= W*H.
 * The texture is `ceil(W/stride)` × `ceil(H/stride)` texels: one colormap
 * colour per sampled cell, nothing is written per source pixel. `img` is
 * re-allocated when its sampling does not match `opt.stride`.
 *
 * Returns the BlitRange (or .valid == false when nothing was drawn, e.g. an
 * empty image or a short buffer).
 */
template <typename T>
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

    // Sample grid must match the requested stride; resize only when it drifted
    // (a Stride edit, or the first blit after the panel was created).
    if ( img.stride != stride || img.tex_w != cols_s || img.tex_h != rows_s )
        img.init( W, H, stride );

    auto rawVal = [&]( int i ) -> double {
        if constexpr ( std::is_same_v<T, Type::complex> )
            return complexComponent( data[i], opt.display_mode );
        else
            return (double)data[i];
    };
    auto displayVal = [&]( int i ) -> double {
        return displayValue( rawVal( i ), opt.log_scale, is_phase );
    };
    // Source index of the strided sample shown at texel (ri, ci).
    auto sampleIdx = [&]( int ri, int ci ) -> int {
        return fftShiftIndex( std::min( ri * stride, H - 1 ), std::min( ci * stride, W - 1 ),
                              W, H, opt.fft_shift );
    };

    // One pass over the samples collects the RAW (non-log) component range for
    // history / result publish, and — whenever the colormap range is auto —
    // the display-transformed range as well.
    double hmax = -std::numeric_limits<double>::max();
    double hmin =  std::numeric_limits<double>::max();
    auto sampledDisplay = [&]( size_t i ) {
        const double raw = rawVal( sampleIdx( (int)( i / cols_s ), (int)( i % cols_s ) ) );
        if ( raw > hmax ) hmax = raw;
        if ( raw < hmin ) hmin = raw;
        return displayValue( raw, opt.log_scale, is_phase );
    };
    const auto [vmin, vmax] = computeValueRange(
        (size_t)rows_s * (size_t)cols_s, sampledDisplay,
        { is_phase, opt.use_manual_range, opt.manual_min, opt.manual_max, opt.log_scale } );

    // Phase / manual ranges come from the options, not the data, so the scan
    // above never ran: take the raw range in a short loop of its own.
    if ( is_phase || opt.use_manual_range ) {
        for ( int ri = 0; ri < rows_s; ri++ )
            for ( int ci = 0; ci < cols_s; ci++ ) {
                const double raw = rawVal( sampleIdx( ri, ci ) );
                if ( raw > hmax ) hmax = raw;
                if ( raw < hmin ) hmin = raw;
            }
    }

    range.vmin = vmin;
    range.vmax = vmax;
    range.raw_min = hmin;
    range.raw_max = hmax;
    range.valid   = true;

    // One colormap colour per SAMPLED cell. The texture is exactly cols_s ×
    // rows_s texels, so this is (W/s)*(H/s) writes instead of W*H block fills;
    // nearest-neighbour magnification covers the cells a texel stands for.
    const double rng   = vmax - vmin;
    const double scale = ( rng > 0.0 && std::isfinite( rng ) ) ? 1.0 / rng : 0.0;
    for ( int ri = 0; ri < rows_s; ri++ ) {
        for ( int ci = 0; ci < cols_s; ci++ ) {
            const double t  = ( displayVal( sampleIdx( ri, ci ) ) - vmin ) * scale;
            const double tc = std::max( 0.0, std::min( 1.0, t ) );
            auto& col = cp.getColor( tc );
            img.setColor( ri * cols_s + ci, col.r, col.g, col.b );
        }
    }

    img.upload();
    return range;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
