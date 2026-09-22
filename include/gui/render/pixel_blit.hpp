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
 * `img` must already be sized W×H; its width/height define the source grid.
 * `count` must be >= W*H. Returns the BlitRange (or .valid == false when nothing
 * was drawn, e.g. an empty image or a short buffer).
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

    auto rawVal = [&]( int i ) -> double {
        if constexpr ( std::is_same_v<T, Type::complex> )
            return complexComponent( data[i], opt.display_mode );
        else
            return (double)data[i];
    };
    auto displayVal = [&]( int i ) -> double {
        return displayValue( rawVal( i ), opt.log_scale, is_phase );
    };
    // Source index of the strided sample shown at display tile (ri, ci).
    auto sampleIdx = [&]( int ri, int ci ) -> int {
        return fftShiftIndex( std::min( ri * stride, H - 1 ), std::min( ci * stride, W - 1 ),
                              W, H, opt.fft_shift );
    };

    // Colormap range (strided scan, display-transformed).
    const auto [vmin, vmax] = computeValueRange(
        (size_t)rows_s * cols_s,
        [&]( size_t i ) { return displayVal( sampleIdx( (int)( i / cols_s ), (int)( i % cols_s ) ) ); },
        { is_phase, opt.use_manual_range, opt.manual_min, opt.manual_max, opt.log_scale } );

    // RAW (non-log) component range for history / result publish.
    double hmax = -std::numeric_limits<double>::max();
    double hmin =  std::numeric_limits<double>::max();
    for ( int ri = 0; ri < rows_s; ri++ ) {
        for ( int ci = 0; ci < cols_s; ci++ ) {
            const double v = rawVal( sampleIdx( ri, ci ) );
            if ( v > hmax ) hmax = v;
            if ( v < hmin ) hmin = v;
        }
    }

    range.vmin = vmin;
    range.vmax = vmax;
    range.raw_min = hmin;
    range.raw_max = hmax;
    range.valid   = true;

    // Write colormap pixels, block-filling so each sampled value covers a
    // stride×stride tile.
    const double rng   = vmax - vmin;
    const double scale = ( rng > 0.0 && std::isfinite( rng ) ) ? 1.0 / rng : 0.0;
    for ( int ri = 0; ri < rows_s; ri++ ) {
        const int row0 = ri * stride;
        const int row1 = std::min( row0 + stride, H );
        for ( int ci = 0; ci < cols_s; ci++ ) {
            const int col0 = ci * stride;
            const int col1 = std::min( col0 + stride, W );
            const double t  = ( displayVal( sampleIdx( ri, ci ) ) - vmin ) * scale;
            const double tc = std::max( 0.0, std::min( 1.0, t ) );
            auto& col = cp.getColor( tc );
            const sf::Color sfcol( col.r, col.g, col.b );
            for ( int r = row0; r < row1; r++ )
                for ( int c = col0; c < col1; c++ )
                    img.pix[r * W + c].color = sfcol;
        }
    }

    img.upload();
    return range;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
