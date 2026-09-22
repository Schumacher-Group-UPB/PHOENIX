/**
 * @file colormap.hpp
 * @brief Import of gnuplot/TXT colour palettes and interpolation to a lookup
 *        table used by the GUI.
 */

#pragma once
#include <iostream>
#include <vector>
#include <string>

#include "misc/print.hpp"

/**
 * @brief A colour ramp: a small set of input colours interpolated into a large
 * precomputed output table so lookups during rendering are O(1).
 */
class ColorPalette {
   public:
    /** @brief One RGB triple, each channel 0..255. */
    class Color {
       public:
        int r, g, b; ///< red, green, blue channels (0..255).

        /** @brief All channels default to black. */
        Color( int r = 0, int g = 0, int b = 0 ) : r( r ), g( g ), b( b ) {
        }
    };

    std::vector<Color> input_colors;  ///< Control points, as loaded.
    std::vector<Color> output_colors; ///< Interpolated lookup table (see initColors).

    /**
     * @brief Number of interpolated output colours. The getColor() lookup does not
     * interpolate itself, trading memory for speed. Replaced by the actual
     * table size in initColors().
     */
    int numberOfOutputColors = 5000;

    /** @brief Returned for NaN / cutoff-zero values; also the background colour. */
    Color black = Color( 0, 0, 0 );

    /**
     * @brief Maps @p value (0..1) to a colour in the output table.
     * @param invert  mirror the value about 1.0 before lookup.
     * @param cutoff  return `black` for an exact zero value.
     */
    Color &getColor( double value, bool invert = false, bool cutoff = false );

    /**
     * @brief Append @p container's raw RGB bytes (triples) to the input colours,
     * @p repetitions times. Errors out if the size is not a multiple of 3.
     */
    template<typename Iterable>
    void readColorPaletteFromMemory(Iterable container, int repetitions = 1) {
        if (container.size() % 3 != 0) {
            PHOENIX::print::error( "RGB data size is not a multiple of 3." );
            return;
        }
        
        for (int i = 0; i < repetitions; ++i) {
            for (int j = 0; j < (int)container.size(); j += 3) {
                int r = container[j];
                int g = container[j + 1];
                int b = container[j + 2];
                input_colors.push_back(Color(r, g, b));
            }
        }
    }
    
    /**
     * @brief Read a TXT palette; each line is either a hex colour or space-separated
     * r g b values.
     */
    void readColorPaletteFromTXT( std::string filepath, int repetitions = 1 );

    /**
     * @brief Read a gnuplot `.pal` palette, converting its hex colours to RGB and
     * appending them to input_colors.
     */
    void readColorPaletteFromGnuplotDOTPAL( std::string filepath, int repetitions = 1 );

    /** @brief Linear interpolation between @p v0 and @p v1 by fraction @p t. */
    double lerp( double v0, double v1, double t );

    /**
     * @brief Interpolate the input colours into output_colors and resize
     * numberOfOutputColors to match.
     */
    void initColors();
};