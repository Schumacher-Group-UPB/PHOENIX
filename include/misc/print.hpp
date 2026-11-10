#pragma once

#include <string>
#include <vector>

#include "system/config/cli_config.hpp"

/**
 * @file print.hpp
 * @brief Console logging, status rendering and layout helpers.
 *
 * Every console line goes through here, and the module owns the terminal between begincli() and
 * endcli(). Host-only and backend-neutral.
 */

namespace PHOENIX::print {

/**
 * @brief Severity of a log line.
 * @note The filter ladder is Error < Warning < Info < Debug < Trace, and a configured loglevel
 * emits every level at or below it. Plain is never filtered or decorated; Presentation keeps the
 * gutter with a blank sign and ranks as Info; Result is Presentation without the filter, used only
 * by the final run summary.
 */
enum class Level { Error, Warning, Info, Debug, Trace, Plain, Presentation, Result };

/**
 * @brief Formatting modifiers, combinable with operator| and queried with has().
 */
enum class Style : unsigned {
    None      = 0,       ///< no modifier.
    Secondary = 1u << 0, ///< dim/gray message
    Bold      = 1u << 1, ///< bold message
    Underline = 1u << 2, ///< underlined message
    ColorText = 1u << 3, ///< colour the message itself
};

/**
 * @brief Combine two formatting modifiers.
 * @param[in] a [Style] TODO
 * @param[in] b [Style] TODO
 * @return [Style] TODO
 */
constexpr Style operator|( Style a, Style b ) {
    return static_cast<Style>( static_cast<unsigned>( a ) | static_cast<unsigned>( b ) );
}
/**
 * @brief Whether @p bit is set in @p set.
 * @param[in] set [Style] TODO
 * @param[in] bit [Style] TODO
 * @return [bool] TODO
 */
constexpr bool has( Style set, Style bit ) {
    return ( static_cast<unsigned>( set ) & static_cast<unsigned>( bit ) ) != 0;
}

/**
 * @brief Applies the parsed --cli policy to the process-wide controller.
 * Installs the atexit cursor restore once, so a process that leaves without
 * reaching endcli() still shows the cursor again.
 * @param[in] config [const CliConfig&] TODO
 * @note Call once after SystemParameters::init(); resolves Auto progress and colour against the
 * terminal.
 */
void configure( const CliConfig& config );

/**
 * @brief Whether a CLI session is active.
 * @return [bool] TODO
 */
bool cliActive();

/**
 * @brief Enters the CLI session, hiding the cursor and buffering the log in Live mode.
 */
void begincli();
/**
 * @brief Leaves the CLI session, replaying the Live-mode buffer.
 * Only Live mode hid lines, so only it replays them; the logfile received every
 * line at emit time and is not written here. stdout is flushed before an error line
 * goes to stderr, keeping the replay order when both share a destination.
 */
void endcli();

/**
 * @brief RAII bracket for begincli() / endcli().
 */
class CliGuard {
   public:
    /**
     * @brief Enters the CLI session.
     */
    CliGuard() { begincli(); }
    /**
     * @brief Leaves the CLI session.
     */
    ~CliGuard() { endcli(); }
    /**
     * @brief Deleted copy constructor.
     */
    CliGuard( const CliGuard& ) = delete;
    /**
     * @brief Deleted copy assignment.
     * @return [CliGuard&] TODO
     */
    CliGuard& operator=( const CliGuard& ) = delete;
};

/**
 * @brief Renders a message with the gutter, sign and style codes, without emitting it.
 * Every line gets the gutter, including blank ones, so multi-line blocks form one
 * continuous left rail. A reset is appended only when the line opened a colour and
 * did not already close it.
 * @param[in] level [Level] TODO
 * @param[in] message [const std::string&] TODO
 * @param[in] style [Style] TODO
 * @return [std::string] TODO
 */
std::string format( Level level, const std::string& message, Style style = Style::None );

/**
 * @brief Emits one line; thread-safe, and filtered by the configured verbosity.
 * Verbose lines inside a quiet scope are dropped outside the live box but kept
 * inside it, where they feed the transient last-logs area only: never retained for
 * the endcli replay or tee'd per iteration. Every other accepted line is tee'd to
 * the logfile exactly once, whether or not a session is active.
 * @param[in] level [Level] TODO
 * @param[in] message [const std::string&] TODO
 * @param[in] style [Style] TODO
 */
void line( Level level, const std::string& message, Style style = Style::None );

/**
 * @brief Emit an info-severity line.
 * @param[in] m [const std::string&] TODO
 * @param[in] s [Style] TODO
 */
inline void info( const std::string& m, Style s = Style::None )    { line( Level::Info, m, s ); }
/**
 * @brief Emit a warning-severity line.
 * @param[in] m [const std::string&] TODO
 * @param[in] s [Style] TODO
 */
inline void warn( const std::string& m, Style s = Style::None )    { line( Level::Warning, m, s ); }
/**
 * @brief Emit an error-severity line.
 * @param[in] m [const std::string&] TODO
 * @param[in] s [Style] TODO
 */
inline void error( const std::string& m, Style s = Style::None )   { line( Level::Error, m, s ); }
/**
 * @brief Emits a success line at Info severity; success is not a filter level.
 * @param[in] m [const std::string&] TODO
 * @param[in] s [Style] TODO
 */
inline void success( const std::string& m, Style s = Style::None ) { line( Level::Info, m, s ); }
/**
 * @brief Emit a debug-severity line (developer flow).
 * @param[in] m [const std::string&] TODO
 * @param[in] s [Style] TODO
 */
inline void debug( const std::string& m, Style s = Style::None )   { line( Level::Debug, m, s ); }
/**
 * @brief Emits a trace line, suppressed while a QuietScope is active.
 * @param[in] m [const std::string&] TODO
 * @param[in] s [Style] TODO
 */
inline void trace( const std::string& m, Style s = Style::None )   { line( Level::Trace, m, s ); }
/**
 * @brief Emit an undecorated plain line.
 * @param[in] m [const std::string&] TODO
 */
inline void plain( const std::string& m )                          { line( Level::Plain, m, Style::None ); }

/**
 * @brief RAII: suppresses Debug and Trace lines while alive.
 * @note Info, Warning and Error always flow. Scopes nest, and the outermost exit reports the
 * suppressed count. Debug and Trace still reach the live status block.
 */
class QuietScope {
   public:
    /**
     * @brief Enters a quiet scope, resetting the drop counter at the outermost level.
     */
    QuietScope();
    /**
     * @brief Leaves the scope and reports the suppressed count at the outermost exit.
     * The summary goes through debug(), so a debug or trace run can tell that the
     * integration loop was silencing per-step lines.
     */
    ~QuietScope();
    /**
     * @brief Deleted copy constructor.
     */
    QuietScope( const QuietScope& ) = delete;
    /**
     * @brief Deleted copy assignment.
     * @return [QuietScope&] TODO
     */
    QuietScope& operator=( const QuietScope& ) = delete;
};

/**
 * @brief True while at least one QuietScope is active.
 * @return [bool] TODO
 */
bool quietActive();

/**
 * @brief Writes pre-formatted text verbatim, with no sign, filtering or forced newline.
 * Presentation output must not land inside the live block, so a drawn block is
 * erased first; the next progress() call redraws it below the text.
 * @param[in] text [const std::string&] TODO
 * @note The sink for byte-exact output; ANSI escapes are stripped when colour is disabled.
 */
void raw( const std::string& text );

/**
 * @brief A presentation line or block: like info() but with a blank sign.
 * @param[in] message [const std::string&] TODO
 * @param[in] style [Style] TODO
 * @note Ranks as Info, so a low loglevel suppresses it. Multi-line text gets the gutter on every
 * line and empty lines stay empty.
 */
void print( const std::string& message, Style style = Style::None );

/**
 * @brief A result line or block: print()'s layout, but never filtered.
 * @param[in] message [const std::string&] TODO
 * @param[in] style [Style] TODO
 */
void result( const std::string& message, Style style = Style::None );

/**
 * @brief Visible width of the gutter every log and presentation line starts with.
 * @return [size_t] TODO
 */
size_t prefixWidth();

/**
 * @brief Whether colour is enabled after the `--cli` policy and terminal resolution.
 * @return [bool] TODO
 */
bool colorEnabled();
/**
 * @brief The `--cli` width override or the detected terminal width (>= 40).
 * @return [int] TODO
 */
int  width();

/**
 * @brief Everything the status block and milestone line need.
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
 * Live redraws the block at most once per interval. Milestones emit one line per
 * crossed decile, while json and plain are a time series and are only gated by
 * `every`; the final 100% record ignores both gates and is emitted once.
 * @param[in] stats [const Stats&] TODO
 * @note Redraws the live block at most once per interval; milestone text is de-duplicated to one
 * line per crossed 10%, and a final 100% record is always emitted at t_max.
 */
void progress( const Stats& stats );

/**
 * @brief A buffered log line as shown inside the live status block.
 */
struct StatusLog {
    Level       level = Level::Info; ///< severity of the buffered line
    std::string message;             ///< the line text
};

/**
 * @brief Pure renderer for the bordered status block, with no ANSI unless @p color.
 * @param[in] stats [const Stats&] TODO
 * @param[in] width [int] TODO
 * @param[in] recent_logs [const std::vector<StatusLog>&] TODO
 * @param[in] symbols [CliConfig::Symbols] TODO
 * @param[in] color [bool] TODO
 * @param[in] log_lines [int] TODO
 * @return [std::vector<std::string>] TODO
 * @note Every line is exactly @p width display columns wide; exposed for unit testing.
 * @note The box is clamped to 20..100 columns; every line is exactly that wide.
 */
std::vector<std::string> renderStatus( const Stats& stats, int width,
                                       const std::vector<StatusLog>& recent_logs,
                                       CliConfig::Symbols symbols = CliConfig::Symbols::Blocks,
                                       bool color = false,
                                       int log_lines = 2 );

/**
 * @brief Counts display columns, treating each escape sequence as zero and each
 *        other codepoint as one.
 * @param[in] s [const std::string&] TODO
 * @return [size_t] TODO
 */
size_t displayWidth( const std::string& s );

/**
 * @brief A line of @p size fill characters.
 * @param[in] size [size_t] TODO
 * @param[in] fill [char] TODO
 * @return [std::string] TODO
 */
std::string fillLine( size_t size, char fill = ' ' );

/**
 * @brief Word-wraps each paragraph to @p width, prefixing every line with @p indent.
 * @param[in] text [const std::string&] TODO
 * @param[in] width [size_t] TODO
 * @param[in] indent [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 * @note Every line is prefixed with @p indent; ANSI escapes count as zero columns, so coloured
 * text wraps like its plain counterpart.
 * @note A zero width falls back to 40.
 */
std::vector<std::string> wrapText( const std::string& text, size_t width, const std::string& indent = "" );

/**
 * @brief Three columns padded to L1/L2/L3 visible columns and joined with @p separator.
 * @param[in] w1 [std::string] TODO
 * @param[in] w2 [std::string] TODO
 * @param[in] w3 [std::string] TODO
 * @param[in] L1 [int] TODO
 * @param[in] L2 [int] TODO
 * @param[in] L3 [int] TODO
 * @param[in] separator [std::string] TODO
 * @return [std::string] TODO
 * @note Multi-line cells are emitted as consecutive rows.
 */
std::string unifyLength( std::string w1, std::string w2, std::string w3,
                         int L1 = 40, int L2 = 40, int L3 = 100,
                         std::string separator = " | " );

/**
 * @brief Centres @p input in @p size columns, measuring @p raw when given.
 * @param[in] input [const std::string&] TODO
 * @param[in] size [size_t] TODO
 * @param[in] fill [char] TODO
 * @param[in] raw [const std::string&] The undecorated text used for the width maths when @p input carries ANSI escapes.
 * @return [std::string] TODO
 */
std::string centerString( const std::string& input, size_t size, char fill = ' ',
                          const std::string& raw = "" );
/**
 * @brief Centre @p input in @p size visible columns, measuring @p raw for the width.
 * @param[in] input [const std::string&] TODO
 * @param[in] size [size_t] TODO
 * @param[in] raw [const std::string&] TODO
 * @param[in] fill [char] TODO
 * @return [std::string] TODO
 */
std::string centerStringRaw( const std::string& input, size_t size,
                             const std::string& raw = "", char fill = ' ' );

}
