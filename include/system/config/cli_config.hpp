#pragma once

#include <string>

namespace PHOENIX {

// --cli verbose | less | mute
//       loglevel <error|warn|info|debug>
//       progress <live|milestones|json|plain|off>
//       every <seconds>
//       nocolor | color <auto|always|never>
//       logfile <path> | nologfile
//       width <cols>
//
// Console presentation policy. Two independent axes:
//
//   verbosity — what gets logged (error < warn < info < debug);
//   progress  — how interim progress is rendered (live 5-line block,
//               10% milestone text, JSON/plain records, or nothing).
//
// `verbose` / `less` / `mute` are shorthands that set both axes at once:
//   verbose = debug verbosity
//   less    = info verbosity + milestone progress (linear, log-friendly)
//   mute    = error verbosity + no progress (only errors + the final result)
//
// Explicit `loglevel` / `progress` keywords override whichever shorthand came
// before them. When nothing is given, the print module resolves `Auto`:
// a TTY gets the live block, anything redirected gets milestone text.
struct CliConfig {
    enum class Progress { Auto, Live, Milestones, Json, Plain, Off };
    enum class Color { Auto, Always, Never };
    enum class LogLevel { Error = 0, Warn = 1, Info = 2, Debug = 3 };

    // Glyph set for the live progress bar.
    //   Blocks — the original PHOENIX bar (▇ filled blue, ▇ gray empty; a space
    //            when colour is off)
    //   Shade  — █ / ░
    //   Line   — ━ / ─
    //   Ascii  — # / .
    //   None   — no bar, percentage only
    enum class Symbols { Blocks, Shade, Line, Ascii, None };

    Progress    progress = Progress::Auto;
    Color       color = Color::Auto;
    LogLevel    loglevel = LogLevel::Info;
    Symbols     symbols = Symbols::Blocks;
    double      every = 1.0;      // live redraw cadence, seconds
    double      log_ttl = 10.0;   // seconds a buffered log line stays in the live block
    int         log_lines = 2;    // how many recent log lines the live block shows (0..20)
    std::string logfile;          // "" = no logfile tee
    int         width = 0;        // 0 = detect from the terminal

    bool any() const {
        return progress != Progress::Auto || color != Color::Auto ||
               loglevel != LogLevel::Info || symbols != Symbols::Blocks ||
               every != 1.0 || log_ttl != 10.0 || log_lines != 2 ||
               !logfile.empty() || width != 0;
    }
};

} // namespace PHOENIX
