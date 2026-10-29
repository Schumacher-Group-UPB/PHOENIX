#pragma once

#include <string>
#include <vector>

#include "system/config/cli_config.hpp"

/**
 * @file print.hpp
 * @brief Console logging, status rendering and layout helpers.
 *
 * Every console line goes through this module: severity-filtered log lines, the
 * `--cli`-driven progress rendering, and the aligned layout helpers used by the
 * summaries. Host-only and backend-neutral; owns the terminal between
 * begincli() and endcli().
 */

namespace PHOENIX::print {

/**
 * @brief Severity of a log line.
 *
 * The filter ladder is `Error < Warning < Info < Debug < Trace`: a configured
 * loglevel emits every level at or below it. `Success` is deliberately NOT a
 * level — a "success" is an Info event; callers that want the visual emphasis
 * use success(), which renders at Info severity.
 *
 * `Plain` is raw output (help text, summaries) and is never filtered or
 * decorated — it exists so a caller can emit a line through the same buffered
 * path without a sign/colour prefix. `Presentation` is the in-between: it keeps
 * the log gutter (so the text aligns with every other line) but leaves the sign
 * blank, for banner / summary / table blocks that are deliberate output rather
 * than an event. Presentation ranks exactly like `Info`, so `--cli mute`
 * (loglevel error) suppresses the banner, the device report and other
 * presentation blocks.
 *
 * `Result` is the non-filtered counterpart of Presentation: it keeps the same
 * blank-sign gutter but is never suppressed by the loglevel. Only the FINAL
 * summary (the run result) uses it, so `--cli mute` still reports what the run
 * produced while everything else is silent.
 *
 * Severity rubric (keep this consistent across the codebase):
 *   - Error   — an operation failed / the run cannot continue. `fatal()` uses this.
 *   - Warning — the user should know: unexpected but recoverable, deprecated, or
 *               something that can affect the result. NOT for normal defaults.
 *   - Info    — lifecycle milestones and user-facing facts (run start, output
 *               written, summary, resolved configuration).
 *   - Debug   — developer-relevant flow: how a decision was reached, file/IO,
 *               backend/device selection, JIT scheduling.
 *   - Trace   — exhaustive init/teardown detail: per matrix, per envelope
 *               component, per kernel, per allocation. Very high volume; only
 *               emitted when explicitly requested with `--cli loglevel trace`.
 */
enum class Level { Error, Warning, Info, Debug, Trace, Plain, Presentation, Result };

/** @brief Formatting modifiers, combinable with operator| and queried with has(). */
enum class Style : unsigned {
    None      = 0,       ///< no modifier.
    Secondary = 1u << 0, ///< dim/gray message
    Bold      = 1u << 1, ///< bold message
    Underline = 1u << 2, ///< underlined message
    ColorText = 1u << 3, ///< colour the message itself
};

/** @brief Combine two formatting modifiers. */
constexpr Style operator|( Style a, Style b ) {
    return static_cast<Style>( static_cast<unsigned>( a ) | static_cast<unsigned>( b ) );
}
/** @brief Whether @p bit is set in @p set. */
constexpr bool has( Style set, Style bit ) {
    return ( static_cast<unsigned>( set ) & static_cast<unsigned>( bit ) ) != 0;
}

// ---- configuration / lifecycle -------------------------------------------

/**
 * @brief Apply the parsed `--cli` policy.
 *
 * Call once after SystemParameters::init() has parsed the flag. Resolves Auto
 * progress/colour against the terminal.
 */
void configure( const CliConfig& config );

/** @brief True between begincli() and endcli(). */
bool cliActive();

/**
 * @brief Enter the CLI session.
 *
 * In Live mode this hides the cursor and turns on log buffering (the last lines
 * feed the status block; the full log is flushed by endcli). In
 * milestone/JSON/plain/off modes it is a lightweight bracket.
 */
void begincli();
/** @brief Leave the CLI session; see begincli(). */
void endcli();

/** @brief RAII bracket for begincli() / endcli(). */
class CliGuard {
   public:
    /** @brief Enters the CLI session. */
    CliGuard() { begincli(); }
    /** @brief Leaves the CLI session. */
    ~CliGuard() { endcli(); }
    /** @brief Deleted copy constructor. */
    CliGuard( const CliGuard& ) = delete;
    /** @brief Deleted copy assignment. */
    CliGuard& operator=( const CliGuard& ) = delete;
};

// ---- logging --------------------------------------------------------------

/** @brief Render a message with the severity sign and colour (but do not emit it). */
std::string format( Level level, const std::string& message, Style style = Style::None );

/**
 * @brief Emit one line.
 *
 * Thread-safe; honours the configured verbosity, and buffers while a Live
 * status block owns the terminal.
 */
void line( Level level, const std::string& message, Style style = Style::None );

/** @brief Emit an info-severity line. */
inline void info( const std::string& m, Style s = Style::None )    { line( Level::Info, m, s ); }
/** @brief Emit a warning-severity line. */
inline void warn( const std::string& m, Style s = Style::None )    { line( Level::Warning, m, s ); }
/** @brief Emit an error-severity line. */
inline void error( const std::string& m, Style s = Style::None )   { line( Level::Error, m, s ); }
/**
 * @brief Emit a success line at Info severity.
 *
 * `Success` is not a filter level: this is a convenience for the common
 * "operation completed" Info event, so call sites read intent-first.
 */
inline void success( const std::string& m, Style s = Style::None ) { line( Level::Info, m, s ); }
/** @brief Emit a debug-severity line (developer flow). */
inline void debug( const std::string& m, Style s = Style::None )   { line( Level::Debug, m, s ); }
/**
 * @brief Emit a trace-severity line (exhaustive init/teardown detail).
 *
 * Only emitted when the loglevel was explicitly raised to Trace. Suppressed
 * while a QuietScope is active, so it is safe to place inside loops that run
 * during the integration hot path.
 */
inline void trace( const std::string& m, Style s = Style::None )   { line( Level::Trace, m, s ); }
/** @brief Emit an undecorated plain line. */
inline void plain( const std::string& m )                          { line( Level::Plain, m, Style::None ); }

// ---- hot-loop / verbose suppression --------------------------------------

/**
 * @brief RAII: suppress Debug and Trace lines while alive.
 *
 * The integration loop wraps its stepping in a QuietScope. Info/Warning/Error
 * always flow. Debug/Trace are still shown in the live status block (the box is
 * transient and bounded by log_ttl/logs), but outside it — milestone/JSON/plain
 * stdout — they are dropped, so enabling verbose logging never floods a linear
 * log per iteration. On destruction, if any verbose lines were dropped, a single
 * Debug line reports the count.
 *
 * Scopes nest: an inner scope's exit does not re-enable verbose output while an
 * outer scope is still active.
 */
class QuietScope {
   public:
    /** @brief Enters a quiet scope. */
    QuietScope();
    /** @brief Leaves the quiet scope (reports the suppressed count at depth 0). */
    ~QuietScope();
    /** @brief Deleted copy constructor. */
    QuietScope( const QuietScope& ) = delete;
    /** @brief Deleted copy assignment. */
    QuietScope& operator=( const QuietScope& ) = delete;
};

/** @brief True while at least one QuietScope is active. */
bool quietActive();

/**
 * @brief Write pre-formatted text verbatim.
 *
 * No severity sign, no decoration, no verbosity filtering and no forced
 * newline. This is the sink for byte-exact output (--markdown, dumped sources).
 * When colour is disabled the ANSI escape sequences in `text` are stripped.
 */
void raw( const std::string& text );

/**
 * @brief A presentation line/block: like info(), but with a BLANK sign.
 *
 * The text starts in the same column as every severity-tagged line. It ranks as
 * Info, so `--cli mute` (or a low loglevel) suppresses it; the banner,
 * capabilities and device report are Presentation. Multi-line text gets the
 * gutter on every line; empty lines stay empty.
 */
void print( const std::string& message, Style style = Style::None );

/**
 * @brief A result line/block: Presentation's layout, but never filtered.
 *
 * Same blank sign and gutter as print(), exempt from the loglevel. Only the
 * final summary uses it, so `--cli mute` still shows what the run produced.
 */
void result( const std::string& message, Style style = Style::None );

/**
 * @brief Visible width of the gutter every log/presentation line starts with.
 *
 * Sign width plus "  | ". Presentation renderers subtract it from the terminal
 * width so their blocks do not wrap once the gutter is added.
 */
size_t prefixWidth();

/** @brief Whether colour is enabled after the `--cli` policy and terminal resolution. */
bool colorEnabled();
/** @brief The `--cli` width override or the detected terminal width (>= 40). */
int  width();

// ---- progress -------------------------------------------------------------

/**
 * @brief Everything the status block / milestone line needs.
 *
 * Filled by the solver's progress call site so the print module stays free of
 * solver types.
 */
struct Stats {
    double t = 0.0;           ///< current simulation time
    double t_max = 0.0;       ///< target simulation time
    double runtime_s = 0.0;   ///< elapsed wall time
    double iterations = 0.0;  ///< completed solver steps
    double dt = 0.0;          ///< current time step
    double remaining_s = 0.0; ///< estimated remaining wall time
    double it_per_s = 0.0;    ///< iterations per second
    double ms_per_iter = 0.0; ///< milliseconds per iteration
    double memory_mb = 0.0;   ///< resident memory in MB
    std::string iterator;  ///< iterator name, e.g. "RK4"
    std::string system;    ///< system name, e.g. "Scalar" / "TE/TM"
    std::string precision; ///< precision name, e.g. "fp32"
    std::string backend;   ///< backend name, e.g. "cuda"
    std::string grid;      ///< grid size, e.g. "512x512"
};

/**
 * @brief Called from the solver thread on every output step.
 *
 * In Live mode this redraws the 5-line block at most once per `every` seconds.
 * Every non-Live rendering is time-gated by the same `every`; milestone text is
 * additionally de-duplicated to one line per crossed 10% step (json/plain are a
 * plain time series and are not decile-gated). One final 100% record is always
 * emitted when t reaches t_max.
 */
void progress( const Stats& stats );

/** @brief A buffered log line as shown inside the live status block. */
struct StatusLog {
    Level       level = Level::Info; ///< severity of the buffered line
    std::string message;             ///< the line text
};

/**
 * @brief Pure renderer: the bordered status block (no ANSI unless `color`).
 *
 * Each line is exactly `width` display columns wide. Exposed for unit testing.
 * `recent_logs` are the still-live buffered lines, newest last; the last
 * `log_lines` are shown (the controller drops them after `CliConfig::log_ttl`
 * seconds).
 */
std::vector<std::string> renderStatus( const Stats& stats, int width,
                                       const std::vector<StatusLog>& recent_logs,
                                       CliConfig::Symbols symbols = CliConfig::Symbols::Blocks,
                                       bool color = false,
                                       int log_lines = 2 );

/**
 * @brief Number of display columns in a UTF-8 string (one per codepoint).
 *
 * Used by the status renderer to keep every line the same width.
 */
size_t displayWidth( const std::string& s );

// ---- layout helpers -------------------------------------------------------
//
// These measure VISIBLE columns (ANSI escape sequences count as zero), so a
// coloured row and its uncoloured counterpart line up identically.

/** @brief A line of @p size fill characters. */
std::string fillLine( size_t size, char fill = ' ' );

/**
 * @brief Word-wrap @p text to @p width visible columns, honouring explicit
 *        newlines (each paragraph is wrapped independently).
 *
 * Every returned line is prefixed with @p indent; explicit blank lines become an
 * indent-only line. ANSI escape sequences count as zero columns, so coloured
 * text wraps like its plain counterpart (see displayWidth()).
 */
std::vector<std::string> wrapText( const std::string& text, size_t width, const std::string& indent = "" );

/**
 * @brief Three columns padded to L1/L2/L3 visible columns.
 *
 * Wrapped at those widths and joined with @p separator. Multi-line cells are
 * emitted as consecutive rows.
 */
std::string unifyLength( std::string w1, std::string w2, std::string w3,
                         int L1 = 40, int L2 = 40, int L3 = 100,
                         std::string separator = " | " );

/**
 * @brief Centre @p input in @p size visible columns.
 *
 * @p raw is the undecorated text used for the width math when @p input carries
 * ANSI escapes (empty = measure @p input directly). Returns @p input unchanged
 * if it is already at least @p size columns wide.
 */
std::string centerString( const std::string& input, size_t size, char fill = ' ',
                          const std::string& raw = "" );
/** @brief Centre @p input in @p size visible columns, measuring @p raw for the width. */
std::string centerStringRaw( const std::string& input, size_t size,
                             const std::string& raw = "", char fill = ' ' );

} // namespace PHOENIX::print
