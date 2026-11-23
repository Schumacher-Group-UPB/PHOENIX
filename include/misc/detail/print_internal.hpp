#pragma once

/**
 * @file print_internal.hpp
 * @brief Private interface shared by the translation units of the console printing module.
 *
 * Declares the process-wide print controller and the string helpers that `print.cpp`,
 * `print_progress.cpp` and `print_text.cpp` exchange. Nothing here is part of the public
 * printing API; use `misc/print.hpp` instead.
 */

#include <chrono>
#include <cstddef>
#include <deque>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include "misc/print.hpp"

namespace PHOENIX::print::detail {

/**
 * @brief One emitted line, as it will be replayed or shown in the status block.
 */
struct BufferedLine {
    std::string text;   ///< Formatted text for the flush and the logfile.
    std::string plain;  ///< Undecorated message for the status block.
    Level       level = Level::Info; ///< Severity the line was emitted with.
    bool        is_err = false; ///< Routed to stderr on replay (Warning and Error).
    std::chrono::steady_clock::time_point at{}; ///< Time the line was accepted.
};

/**
 * @brief Process-wide printing state, guarded by @c mutex.
 */
struct Controller {
    std::mutex mutex; ///< Guards every other member and serialises console output.

    CliConfig config; ///< Configuration applied by configure().
    bool      configured = false; ///< Terminal capabilities have been resolved.

    bool tty   = false; ///< Standard output is a terminal.
    int  width = 100; ///< Frame width in columns, never below 40.
    bool color = true; ///< ANSI colour output is enabled.

    CliConfig::Progress mode = CliConfig::Progress::Live; ///< Resolved progress mode.
    bool active = false; ///< between begincli() and endcli()
    bool live   = false; ///< Live mode: buffers logs and owns the status block

    std::deque<BufferedLine>  recent; ///< last N lines, feeds the status block
    std::vector<BufferedLine> log;    ///< Live-mode replay buffer, flushed at endcli

    std::ofstream logfile;            ///< streaming --cli logfile tee
    std::string   logfile_path;       ///< path currently open in @c logfile

    int    quiet_depth = 0;           ///< active QuietScope nesting
    size_t quiet_suppressed = 0;      ///< Debug/Trace lines dropped while quiet
    std::uint64_t warning_count = 0;  ///< Warning-level lines submitted, whether or not the verbosity filter showed them

    int  lines_drawn = 0; ///< Height of the status block currently on screen, 0 when none.
    int  last_decile = -1; ///< Last progress decile emitted, -1 before the first record.
    bool last_emit_set = false; ///< a non-Live record was emitted, see progress()
    std::chrono::steady_clock::time_point last_draw{}; ///< Time the live block was last redrawn.
    std::chrono::steady_clock::time_point last_emit{}; ///< Time the last non-Live record was emitted.
};

/**
 * @brief Returns the process-wide controller, constructing it on first use.
 * @return [Controller&] The single controller instance.
 */
Controller& ctl();

/**
 * @brief Builds the severity glyph, coloured unless @p color is false.
 * Presentation and Result keep the gutter but blank the sign, so the message column
 * lines up with every tagged line.
 * @param[in] level [Level] Severity to render.
 * @param[in] color [bool] Wrap the glyph in colour escape sequences.
 * @return [std::string] The glyph, a blank gutter of equal width, or an empty string for Plain.
 */
std::string signFor( Level level, bool color );

/**
 * @brief Erases the status block without scrolling, leaving the cursor on its first line.
 * @param[in,out] c [Controller&] Controller whose `lines_drawn` is read and reset to zero.
 */
void eraseBlock( Controller& c );

/**
 * @brief Removes ANSI escape sequences so a line is safe for a status row or logfile.
 * @param[in] in [const std::string&] Text possibly containing CSI sequences.
 * @return [std::string] @p in without any `ESC [ ... final-byte` sequence.
 */
std::string stripAnsi( const std::string& in );

/**
 * @brief Reinterprets a UTF-8 literal as a byte string.
 * @param[in] s [const char8_t*] Null-terminated UTF-8 literal.
 * @return [std::string] The same bytes as a `std::string`.
 * @note The box border and block glyphs are multi-byte but one column wide, so all
 * width arithmetic in the printing module counts codepoints, never bytes.
 */
std::string utf8( const char8_t* s );

/**
 * @brief Concatenates @p n copies of @p unit.
 * @param[in] unit [const std::string&] Text to repeat.
 * @param[in] n [int] Repeat count.
 * @return [std::string] The repetition; empty when @p n is not positive or @p unit is empty.
 */
std::string repeat( const std::string& unit, int n );

/**
 * @brief Cuts a string to at most @p cols visible columns without splitting a codepoint.
 * Escape sequences are copied through at zero cost, and a reset is appended when
 * truncation could have dropped the one that was open.
 * @param[in] s [const std::string&] Text to cut.
 * @param[in] cols [int] Maximum number of visible columns.
 * @return [std::string] The truncated text; empty when @p cols is not positive.
 */
std::string truncateToWidth( const std::string& s, int cols );

/**
 * @brief Truncates or pads a string to exactly @p cols visible columns.
 * @param[in] s [const std::string&] Text to fit.
 * @param[in] cols [int] Target number of visible columns.
 * @return [std::string] @p s cut or right-padded with spaces to @p cols columns.
 */
std::string padToWidth( const std::string& s, int cols );

}
