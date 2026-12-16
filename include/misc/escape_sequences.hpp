#pragma once

#include <string>

/**
 * @file escape_sequences.hpp
 * @brief ANSI terminal escape sequences, empty when PHOENIX_NO_ANSI_COLORS is defined.
 */

/**
 * @brief Terminal escape codes shared by the console modules.
 * @note The sequences are `static inline std::string` so callers can take their address; with
 * PHOENIX_NO_ANSI_COLORS the colour and style codes are empty but cursor control still works.
 */
namespace EscapeSequence {

#ifdef PHOENIX_NO_ANSI_COLORS

static inline std::string GRAY = ""; ///< Empty without ANSI colours; foreground gray.
static inline std::string RED = ""; ///< Empty without ANSI colours; foreground red.
static inline std::string GREEN = ""; ///< Empty without ANSI colours; foreground green.
static inline std::string YELLOW = ""; ///< Empty without ANSI colours; foreground yellow.
static inline std::string BLUE = ""; ///< Empty without ANSI colours; foreground blue.
static inline std::string ORANGE = ""; ///< Empty without ANSI colours; foreground dark orange (24-bit RGB 128,59,3).

static inline std::string RESET = ""; ///< Empty without ANSI colours; resets all colour and style attributes.
static inline std::string BOLD = ""; ///< Empty without ANSI colours; bold text.
static inline std::string UNDERLINE = ""; ///< Empty without ANSI colours; underlined text.
static inline std::string ITALIC = ""; ///< Empty without ANSI colours; italic text.

static inline std::string CLEAR_LINE = "\033[2K"; ///< Erases the entire current terminal line.
static inline std::string LINE_UP = "\033[A"; ///< Moves the cursor up one line.

static inline std::string HIDE_CURSOR = ""; ///< Empty without ANSI colours; hides the cursor.
static inline std::string SHOW_CURSOR = ""; ///< Empty without ANSI colours; shows the cursor.

#else

static inline std::string GRAY = "\033[90m"; ///< Foreground bright black (gray).
static inline std::string RED = "\033[91m"; ///< Foreground bright red.
static inline std::string GREEN = "\033[92m"; ///< Foreground bright green.
static inline std::string YELLOW = "\033[93m"; ///< Foreground bright yellow.
static inline std::string BLUE = "\033[94m"; ///< Foreground bright blue.
static inline std::string ORANGE = "\033[38;2;128;59;3m"; ///< Foreground dark orange (24-bit RGB 128,59,3).

static inline std::string RESET = "\033[0m"; ///< Resets all colour and style attributes.
static inline std::string BOLD = "\033[1m"; ///< Bold text.
static inline std::string UNDERLINE = "\033[4m"; ///< Underlined text.
static inline std::string ITALIC = "\033[3m"; ///< Italic text.

static inline std::string CLEAR_LINE = "\033[2K"; ///< Erases the entire current terminal line.
static inline std::string LINE_UP = "\033[A"; ///< Moves the cursor up one line.

static inline std::string HIDE_CURSOR = "\033[?25l"; ///< Hides the cursor.
static inline std::string SHOW_CURSOR = "\033[?25h"; ///< Shows the cursor.

#endif
}