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

static inline std::string GRAY = ""; ///< TODO
static inline std::string RED = ""; ///< TODO
static inline std::string GREEN = ""; ///< TODO
static inline std::string YELLOW = ""; ///< TODO
static inline std::string BLUE = ""; ///< TODO
static inline std::string ORANGE = ""; ///< TODO

static inline std::string RESET = ""; ///< TODO
static inline std::string BOLD = ""; ///< TODO
static inline std::string UNDERLINE = ""; ///< TODO
static inline std::string ITALIC = ""; ///< TODO

static inline std::string CLEAR_LINE = "\033[2K"; ///< TODO
static inline std::string LINE_UP = "\033[A"; ///< TODO

static inline std::string HIDE_CURSOR = ""; ///< TODO
static inline std::string SHOW_CURSOR = ""; ///< TODO

#else

static inline std::string GRAY = "\033[90m"; ///< TODO
static inline std::string RED = "\033[91m"; ///< TODO
static inline std::string GREEN = "\033[92m"; ///< TODO
static inline std::string YELLOW = "\033[93m"; ///< TODO
static inline std::string BLUE = "\033[94m"; ///< TODO
static inline std::string ORANGE = "\033[38;2;128;59;3m"; ///< TODO

static inline std::string RESET = "\033[0m"; ///< TODO
static inline std::string BOLD = "\033[1m"; ///< TODO
static inline std::string UNDERLINE = "\033[4m"; ///< TODO
static inline std::string ITALIC = "\033[3m"; ///< TODO

static inline std::string CLEAR_LINE = "\033[2K"; ///< TODO
static inline std::string LINE_UP = "\033[A"; ///< TODO

static inline std::string HIDE_CURSOR = "\033[?25l"; ///< TODO
static inline std::string SHOW_CURSOR = "\033[?25h"; ///< TODO

#endif
}