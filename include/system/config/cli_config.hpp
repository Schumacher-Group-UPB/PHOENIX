#pragma once

#include <string>

namespace PHOENIX {

/**
 * @file cli_config.hpp
 * @brief `--cli` console presentation policy.
 */

/**
 * @brief `--cli verbose | less | mute`, `loglevel <...>`, `progress <...>`,
 *        `every <s>`, `nocolor | color <...>`, `logfile <path> | nologfile`,
 *        `width <cols>`.
 *
 * Console presentation policy on two independent axes:
 *
 *   - verbosity — what gets logged (error < warn < info < debug < trace);
 *   - progress  — how interim progress is rendered (live 5-line block, 10%
 *                 milestone text, JSON/plain records, or nothing).
 *
 * `verbose` / `less` / `mute` are shorthands that set both axes at once:
 *   - `verbose` = debug verbosity (trace is only ever enabled by an explicit
 *     `loglevel trace`; it is far too verbose to be a shorthand);
 *   - `less`    = info verbosity + milestone progress (linear, log-friendly);
 *   - `mute`    = error verbosity + no progress (only errors + the final result:
 *     banner, device report and other presentation blocks are suppressed, the
 *     result section is not).
 *
 * `every <s>` throttles every progress mode, not just Live: milestone/json/plain
 * records are time-gated by it. Milestone text stays de-duplicated to one line
 * per crossed 10%, and one final 100% record is always emitted.
 *
 * Explicit `loglevel` / `progress` keywords override whichever shorthand came
 * before them. When nothing is given, the print module resolves `Auto`: a TTY
 * gets the live block, anything redirected gets milestone text.
 */
struct CliConfig {
    enum class Progress { Auto, Live, Milestones, Json, Plain, Off }; ///< Interim-progress rendering style.
    enum class Color { Auto, Always, Never };                         ///< Colour policy for ANSI output.
    enum class LogLevel { Error = 0, Warn = 1, Info = 2, Debug = 3, Trace = 4 }; ///< Severity filter for log lines.

    /**
     * Glyph set for the live progress bar.
     *   - Blocks — the original PHOENIX bar (▇ filled blue, ▇ gray empty; a space
     *              when colour is off);
     *   - Shade  — █ / ░;
     *   - Line   — ━ / ─;
     *   - Ascii  — # / .;
     *   - None   — no bar, percentage only.
     */
    enum class Symbols { Blocks, Shade, Line, Ascii, None };

    Progress    progress = Progress::Auto;   ///< How interim progress is drawn.
    Color       color = Color::Auto;         ///< Colour policy.
    LogLevel    loglevel = LogLevel::Info;   ///< Log severity filter.
    Symbols     symbols = Symbols::Blocks;   ///< Live progress-bar glyph set.
    double      every = 1.0;                 ///< Progress cadence in seconds: throttles the Live redraw AND every non-Live (milestone/json/plain) record. The final 100% record is always emitted.
    double      log_ttl = 10.0;              ///< Seconds a buffered log line stays in the live block.
    int         log_lines = 2;               ///< How many recent log lines the live block shows (0..20).
    std::string logfile;                     ///< "" = no logfile tee.
    int         width = 0;                   ///< 0 = detect from the terminal.

    /** @brief True when any field differs from its default, i.e. `--cli` was given. */
    bool any() const {
        return progress != Progress::Auto || color != Color::Auto ||
               loglevel != LogLevel::Info || symbols != Symbols::Blocks ||
               every != 1.0 || log_ttl != 10.0 || log_lines != 2 ||
               !logfile.empty() || width != 0;
    }
};

} // namespace PHOENIX
