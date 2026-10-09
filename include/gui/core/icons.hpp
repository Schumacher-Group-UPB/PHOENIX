#pragma once

/**
 * @file icons.hpp
 * @brief FontAwesome 6 (solid) glyphs used by the GUI.
 *
 * The FontAwesome 6 solid font (downloaded at configure time from the pinned
 * font-awesome release, see cmake/fontawesome.cmake) is embedded at configure
 * time and merged into the UI font in gui_fonts.hpp, so every macro below
 * renders as an icon wherever a string is drawn.
 *
 * Each macro is the raw UTF-8 byte sequence of the glyph's Private-Use-Area
 * codepoint (deliberately not a "\uXXXX" escape, which is not portable across
 * MSVC source charsets). The codepoint is noted so new icons can be looked up.
 *
 * To add an icon: find the FA6 name (e.g. "circle-nodes"), read its codepoint
 * from the release's CSS, and add a macro here. The whole font is embedded, so
 * no subsetting step is needed.
 */

// --- toolbar group headers ---
#define ICON_LAYER_GROUP   "\xEF\x97\xBD" ///< U+F5FD layer-group
#define ICON_DATABASE      "\xEF\x87\x80" ///< U+F1C0 database
#define ICON_CHART_SIMPLE  "\xEE\x91\xB3" ///< U+E473 chart-simple (scale)
#define ICON_EYE           "\xEF\x81\xAE" ///< U+F06E eye (view)
#define ICON_EYE_SLASH     "\xEF\x81\xB0" ///< U+F070 eye-slash (hide)
#define ICON_SLIDERS       "\xEF\x87\x9E" ///< U+F1DE sliders (interaction)
#define ICON_CROP          "\xEF\x84\xA5" ///< U+F125 crop (history region)
#define ICON_NODES         "\xEE\x93\xA2" ///< U+E4E2 circle-nodes (track)
#define ICON_PROJECT       "\xEF\x95\x82" ///< U+F542 diagram-project (topology)
#define ICON_DOWNLOAD      "\xEF\x80\x99" ///< U+F019 download (export)

// --- actions ---
#define ICON_FLOPPY        "\xEF\x83\x87" ///< U+F0C7 floppy-disk (save)
#define ICON_ROTATE_LEFT   "\xEF\x8B\xAA" ///< U+F2EA rotate-left (reset view)
#define ICON_SNOWFLAKE     "\xEF\x8B\x9C" ///< U+F2DC snowflake (freeze)
#define ICON_LINK          "\xEF\x83\x81" ///< U+F0C1 link (link view)
#define ICON_VECTOR_SQUARE "\xEF\x97\x8B" ///< U+F5CB vector-square (pick region)
#define ICON_CROSSHAIRS    "\xEF\x81\x9B" ///< U+F05B crosshairs (point)
#define ICON_CHART_LINE    "\xEF\x88\x81" ///< U+F201 chart-line (line cut)
#define ICON_IMAGE         "\xEF\x80\xBE" ///< U+F03E image (2D view)
#define ICON_TABLE_CELLS   "\xEF\x80\x8A" ///< U+F00A table-cells (matrix)
#define ICON_GEAR          "\xEF\x80\x93" ///< U+F013 gear (settings)
#define ICON_EXPAND        "\xEF\x81\xA5" ///< U+F065 expand (fullscreen)
#define ICON_SQUARE        "\xEF\x83\x88" ///< U+F0C8 square
#define ICON_LOCATION_DOT  "\xEF\x8F\x85" ///< U+F3C5 location-dot
#define ICON_XMARK         "\xEF\x80\x8D" ///< U+F00D xmark (close/collapse)
#define ICON_CHEVRON_DOWN  "\xEF\x81\xB8" ///< U+F078 chevron-down
#define ICON_PLAY          "\xEF\x81\x8B" ///< U+F04B play (resume)
#define ICON_PAUSE         "\xEF\x81\x8C" ///< U+F04C pause (park)
