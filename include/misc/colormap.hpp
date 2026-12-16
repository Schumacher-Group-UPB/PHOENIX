/**
 * @file colormap.hpp
 * @brief Import of gnuplot and TXT colour palettes, interpolated into a GUI lookup table.
 */

#pragma once
#include <iostream>
#include <vector>
#include <string>

#include "misc/print.hpp"

/**
 * @brief A colour ramp interpolated into a precomputed table, so lookups are O(1).
 */
class ColorPalette {
   public:
    /**
     * @brief One RGB triple, each channel 0..255.
     */
    class Color {
       public:
        int r, g, b; ///< red, green, blue channels (0..255).

        /**
         * @brief All channels default to black.
         * @param[in] r [int] Red channel, 0..255.
         * @param[in] g [int] Green channel, 0..255.
         * @param[in] b [int] Blue channel, 0..255.
         */
        Color( int r = 0, int g = 0, int b = 0 ) : r( r ), g( g ), b( b ) {
        }
    };

    std::vector<Color> input_colors;  ///< Control points, as loaded.
    std::vector<Color> output_colors; ///< Interpolated lookup table (see initColors).

    int numberOfOutputColors = 5000; ///< table size; getColor() interpolates nothing itself

    Color black = Color( 0, 0, 0 ); ///< Returned for NaN / cutoff-zero values; also the background colour.

    /**
     * @brief Maps @p value (0..1) to a colour in the output table.
     * @param[in] value [double] Normalised sample position, expected in 0..1.
     * @param[in] invert [bool] mirror the value about 1.0 before lookup.
     * @param[in] cutoff [bool] return `black` for an exact zero value.
     * @return [Color &] Reference to the table entry for @p value, or to `black` for NaN or a cutoff zero.
     * @note NaN and, with @p cutoff, an exact zero both return `black`.
     */
    Color &getColor( double value, bool invert = false, bool cutoff = false );

    /**
     * @brief Appends @p container's raw RGB bytes @p repetitions times; errors if the size is not a multiple of 3.
     * @tparam Iterable Indexable container type holding interleaved r, g, b byte values.
     * @param[in] container [Iterable] Interleaved r, g, b values (0..255), taken by value; its size must be a multiple of 3.
     * @param[in] repetitions [int] Number of times the whole triple sequence is appended to `input_colors`.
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
     * @brief Reads a TXT palette of hex colours or space-separated r g b values.
     * A line starting with '#' is read as three hex byte pairs; any other line is
     * split on spaces into decimal r g b, so both formats can share one file.
     * @param[in] filepath [std::string] Path of the palette text file.
     * @param[in] repetitions [int] Number of times the file's colour sequence is appended to `input_colors`.
     */
    void readColorPaletteFromTXT( std::string filepath, int repetitions = 1 );

    /**
     * @brief Loads a gnuplot `.pal` palette from the entries after `set palette defined`.
     * Entries carrying a '#' are read as hex; otherwise the three numbers of an
     * `index r g b` triple are read as 0..1 floats and scaled to bytes. Lines shorter
     * than six characters are ignored.
     * @param[in] filepath [std::string] Path of the gnuplot `.pal` file.
     * @param[in] repetitions [int] Number of times the file's colour sequence is appended to `input_colors`.
     */
    void readColorPaletteFromGnuplotDOTPAL( std::string filepath, int repetitions = 1 );

    /**
     * @brief Linear interpolation between @p v0 and @p v1 by fraction @p t.
     * @param[in] v0 [double] Start value, returned at @p t = 0.
     * @param[in] v1 [double] End value, returned at @p t = 1.
     * @param[in] t [double] Interpolation fraction, 0..1.
     * @return [double] @p v0 + ( @p v1 - @p v0 ) * @p t.
     */
    double lerp( double v0, double v1, double t );

    /**
     * @brief Rebuilds the lookup table by interpolating between consecutive control points.
     * @note Goes round the ring once, so the last input colour blends back into the first.
     */
    void initColors();
};