#pragma once

/**
 * @file cli_config.hpp
 * @brief `--cli` console presentation policy.
 */

#include <string>

namespace PHOENIX {

/**
 * @brief `--cli verbose | less | mute`, `loglevel <...>`, `progress <...>`,
 *        `every <s>`, `nocolor | color <...>`, `logfile <path> | nologfile`,
 *        `width <cols>`.
 * @note `verbose`, `less` and `mute` set the verbosity and progress axes together; an
 * explicit `loglevel` or `progress` overrides whichever shorthand precedes it.
 */
struct CliConfig {
    /**
     * @brief Interim-progress rendering style.
     */
    enum class Progress { Auto, Live, Milestones, Json, Plain, Off }; ///< Interim-progress rendering style.
    /**
     * @brief Colour policy for ANSI output.
     */
    enum class Color { Auto, Always, Never };                         ///< Colour policy for ANSI output.
    /**
     * @brief Severity filter for log lines.
     */
    enum class LogLevel { Error = 0, Warn = 1, Info = 2, Debug = 3, Trace = 4 }; ///< Severity filter for log lines.

    /**
     * @brief Glyph set for the live progress bar; `None` draws the percentage only.
     */
    enum class Symbols { Blocks, Shade, Line, Ascii, None };

    Progress    progress = Progress::Auto;   ///< How interim progress is drawn.
    Color       color = Color::Auto;         ///< Colour policy.
    LogLevel    loglevel = LogLevel::Info;   ///< Log severity filter.
    Symbols     symbols = Symbols::Blocks;   ///< Live progress-bar glyph set.
    double      every = 1.0;                 ///< Progress cadence in seconds; gates the Live redraw and every other record.
    double      log_ttl = 10.0;              ///< Seconds a buffered log line stays in the live block.
    int         log_lines = 2;               ///< How many recent log lines the live block shows (0..20).
    std::string logfile;                     ///< "" = no logfile tee.
    int         width = 0;                   ///< 0 = detect from the terminal.

    /**
     * @brief True when any field differs from its default, i.e. `--cli` was given.
     * @return [bool] true when any field is non-default.
     */
    bool any() const {
        return progress != Progress::Auto || color != Color::Auto ||
               loglevel != LogLevel::Info || symbols != Symbols::Blocks ||
               every != 1.0 || log_ttl != 10.0 || log_lines != 2 ||
               !logfile.empty() || width != 0;
    }
};
}
