#pragma once

/**
 * @file icons.hpp
 * @brief FontAwesome 6 (solid) glyphs used by the GUI, embedded at configure time.
 *
 * Each macro is the raw UTF-8 byte sequence of the glyph's Private-Use-Area
 * codepoint rather than a "\uXXXX" escape, which is not portable across MSVC
 * source charsets; the codepoint is in the trailing doc for lookup.
 *
 * The whole FA6 solid font is linked in and merged into the UI font, so a new icon
 * only needs its codepoint added here as a macro.
 */

/**
 * @brief U+F5FD layer-group
 */
#define ICON_LAYER_GROUP   "\xEF\x97\xBD"
/**
 * @brief U+F1C0 database
 */
#define ICON_DATABASE      "\xEF\x87\x80"
/**
 * @brief U+E473 chart-simple (scale)
 */
#define ICON_CHART_SIMPLE  "\xEE\x91\xB3"
/**
 * @brief U+F06E eye (view)
 */
#define ICON_EYE           "\xEF\x81\xAE"
/**
 * @brief U+F070 eye-slash (hide)
 */
#define ICON_EYE_SLASH     "\xEF\x81\xB0"
/**
 * @brief U+F1DE sliders (interaction)
 */
#define ICON_SLIDERS       "\xEF\x87\x9E"
/**
 * @brief U+F125 crop (history region)
 */
#define ICON_CROP          "\xEF\x84\xA5"
/**
 * @brief U+E4E2 circle-nodes (track)
 */
#define ICON_NODES         "\xEE\x93\xA2"
/**
 * @brief U+F542 diagram-project (topology)
 */
#define ICON_PROJECT       "\xEF\x95\x82"
/**
 * @brief U+F019 download (export)
 */
#define ICON_DOWNLOAD      "\xEF\x80\x99"

/**
 * @brief U+F0C7 floppy-disk (save)
 */
#define ICON_FLOPPY        "\xEF\x83\x87"
/**
 * @brief U+F2EA rotate-left (reset view)
 */
#define ICON_ROTATE_LEFT   "\xEF\x8B\xAA"
/**
 * @brief U+F2DC snowflake (freeze)
 */
#define ICON_SNOWFLAKE     "\xEF\x8B\x9C"
/**
 * @brief U+F0C1 link (link view)
 */
#define ICON_LINK          "\xEF\x83\x81"
/**
 * @brief U+F5CB vector-square (pick region)
 */
#define ICON_VECTOR_SQUARE "\xEF\x97\x8B"
/**
 * @brief U+F05B crosshairs (point)
 */
#define ICON_CROSSHAIRS    "\xEF\x81\x9B"
/**
 * @brief U+F201 chart-line (line cut)
 */
#define ICON_CHART_LINE    "\xEF\x88\x81"
/**
 * @brief U+F03E image (2D view)
 */
#define ICON_IMAGE         "\xEF\x80\xBE"
/**
 * @brief U+F00A table-cells (matrix)
 */
#define ICON_TABLE_CELLS   "\xEF\x80\x8A"
/**
 * @brief U+F013 gear (settings)
 */
#define ICON_GEAR          "\xEF\x80\x93"
/**
 * @brief U+F065 expand (fullscreen)
 */
#define ICON_EXPAND        "\xEF\x81\xA5"
/**
 * @brief U+F0C8 square
 */
#define ICON_SQUARE        "\xEF\x83\x88"
/**
 * @brief U+F3C5 location-dot
 */
#define ICON_LOCATION_DOT  "\xEF\x8F\x85"
/**
 * @brief U+F00D xmark (close/collapse)
 */
#define ICON_XMARK         "\xEF\x80\x8D"
/**
 * @brief U+F078 chevron-down
 */
#define ICON_CHEVRON_DOWN  "\xEF\x81\xB8"
/**
 * @brief U+F04B play (resume)
 */
#define ICON_PLAY          "\xEF\x81\x8B"
/**
 * @brief U+F04C pause (park)
 */
#define ICON_PAUSE         "\xEF\x81\x8C"
/**
 * @brief U+F05A circle-info
 */
#define ICON_CIRCLE_INFO   "\xEF\x81\x9A"
/**
 * @brief U+F071 triangle-exclamation (warning)
 */
#define ICON_TRIANGLE_EXCLAMATION "\xEF\x81\xB1"
/**
 * @brief U+F00C check
 */
#define ICON_CHECK         "\xEF\x80\x8C"
/**
 * @brief U+F111 circle (filled dot)
 */
#define ICON_CIRCLE        "\xEF\x84\x91"
/**
 * @brief U+F192 circle-dot (record)
 */
#define ICON_CIRCLE_DOT    "\xEF\x86\x92"
