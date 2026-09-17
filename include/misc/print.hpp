#pragma once

#include <string>
#include <vector>

#include "system/config/cli_config.hpp"

namespace PHOENIX::print {

// Severity of a log line. `Plain` is raw output (help text, summaries) and is
// never filtered or decorated — it exists so a caller can emit a line through
// the same buffered path without a sign/colour prefix. `Presentation` is the
// in-between: it keeps the log gutter (so the text aligns with every other
// line) but leaves the sign blank, for banner / summary / table blocks that are
// deliberate output rather than an event.
enum class Level { Error, Warning, Info, Success, Debug, Plain, Presentation };

// Formatting modifiers, mirroring the old CLIO::Control bits.
enum class Style : unsigned {
    None      = 0,
    Secondary = 1u << 0, // dim/gray message (the old Control::Secondary)
    Bold      = 1u << 1,
    Underline = 1u << 2,
    ColorText = 1u << 3, // colour the message itself (the old Control::FullColor)
};

constexpr Style operator|( Style a, Style b ) {
    return static_cast<Style>( static_cast<unsigned>( a ) | static_cast<unsigned>( b ) );
}
constexpr bool has( Style set, Style bit ) {
    return ( static_cast<unsigned>( set ) & static_cast<unsigned>( bit ) ) != 0;
}

// ---- configuration / lifecycle -------------------------------------------

// Apply the parsed --cli policy. Call once after SystemParameters::init() has
// parsed the flag. Resolves Auto progress/colour against the terminal.
void configure( const CliConfig& config );

// True between begincli() and endcli().
bool cliActive();

// Enter/leave the CLI session. In Live mode this hides the cursor and turns on
// log buffering (the last lines feed the status block; the full log is flushed
// by endcli). In milestone/JSON/plain/off modes it is a lightweight bracket.
void begincli();
void endcli();

// RAII bracket for the two calls above.
class CliGuard {
   public:
    CliGuard() { begincli(); }
    ~CliGuard() { endcli(); }
    CliGuard( const CliGuard& ) = delete;
    CliGuard& operator=( const CliGuard& ) = delete;
};

// ---- logging --------------------------------------------------------------

// Render a message exactly the way CLIO::prettyPrint did (sign + colour).
std::string format( Level level, const std::string& message, Style style = Style::None );

// Emit one line. Thread-safe; honours the configured verbosity, and buffers
// while a Live status block owns the terminal.
void line( Level level, const std::string& message, Style style = Style::None );

inline void info( const std::string& m, Style s = Style::None )    { line( Level::Info, m, s ); }
inline void warn( const std::string& m, Style s = Style::None )    { line( Level::Warning, m, s ); }
inline void error( const std::string& m, Style s = Style::None )   { line( Level::Error, m, s ); }
inline void success( const std::string& m, Style s = Style::None ) { line( Level::Success, m, s ); }
inline void debug( const std::string& m, Style s = Style::None )   { line( Level::Debug, m, s ); }
inline void plain( const std::string& m )                          { line( Level::Plain, m, Style::None ); }

// Write pre-formatted text verbatim: no severity sign, no decoration, no
// verbosity filtering and no forced newline. This is the sink for byte-exact
// output (--markdown, dumped sources). When colour is disabled the ANSI escape
// sequences in `text` are stripped.
void raw( const std::string& text );

// A presentation line/block: like info(), but with a BLANK sign, so the text
// starts in the same column as every severity-tagged line. Never filtered by
// verbosity (it carries the banner, summaries and tables, not an event).
// Multi-line text gets the gutter on every line; empty lines stay empty.
void print( const std::string& message, Style style = Style::None );

// Visible width of the gutter every log/presentation line starts with
// (sign width + "  | "). Presentation renderers subtract it from the terminal
// width so their blocks do not wrap once the gutter is added.
size_t prefixWidth();

// Resolved presentation state. `colorEnabled()` is the --cli colour policy
// after Auto has been resolved against the terminal; `width()` is the --cli
// width override or the detected terminal width (>= 40).
bool colorEnabled();
int  width();

// ---- progress -------------------------------------------------------------

// Everything the status block / milestone line needs. Filled by the solver's
// progress call site so the print module stays free of solver types.
struct Stats {
    double t = 0.0;
    double t_max = 0.0;
    double runtime_s = 0.0;
    double iterations = 0.0;
    double dt = 0.0;
    double remaining_s = 0.0;
    double it_per_s = 0.0;
    double ms_per_iter = 0.0;
    double memory_mb = 0.0;
    std::string iterator;  // "RK4"
    std::string system;    // "Scalar" / "TE/TM"
    std::string precision; // "fp32"
    std::string backend;   // "cuda"
    std::string grid;      // "512x512"
};

// Called from the solver thread on every output step. In Live mode this
// redraws the 5-line block at most once per `every` seconds; in milestone
// modes it prints one line per crossed 10% step.
void progress( const Stats& stats );

// A buffered log line as shown inside the live status block.
struct StatusLog {
    Level       level = Level::Info;
    std::string message;
};

// Pure renderer: the bordered status block (no ANSI unless `color`), each line
// exactly `width` display columns wide. Exposed for unit testing. `recent_logs`
// are the still-live buffered lines, newest last; the last `log_lines` are shown
// (the controller drops them after `CliConfig::log_ttl` seconds).
std::vector<std::string> renderStatus( const Stats& stats, int width,
                                       const std::vector<StatusLog>& recent_logs,
                                       CliConfig::Symbols symbols = CliConfig::Symbols::Blocks,
                                       bool color = false,
                                       int log_lines = 2 );

// Number of display columns in a UTF-8 string (one per codepoint). Used by the
// status renderer to keep every line the same width.
size_t displayWidth( const std::string& s );

// ---- layout helpers -------------------------------------------------------
//
// Moved here from PHOENIX::CLIO so all console presentation lives in one
// module. Unlike the originals these measure VISIBLE columns (ANSI escape
// sequences count as zero), so a coloured row and its uncoloured counterpart
// line up identically.

// A line of `size` fill characters.
std::string fillLine( size_t size, char fill = ' ' );

// Three columns padded to L1/L2/L3 visible columns, wrapped at those widths and
// joined with `separator`. Multi-line cells are emitted as consecutive rows.
std::string unifyLength( std::string w1, std::string w2, std::string w3,
                         int L1 = 40, int L2 = 40, int L3 = 100,
                         std::string separator = " | " );

// Centre `input` in `size` visible columns. `raw` is the undecorated text used
// for the width math when `input` carries ANSI escapes (empty = measure
// `input` directly). Returns `input` unchanged if it is already at least `size`
// columns wide.
std::string centerString( const std::string& input, size_t size, char fill = ' ',
                          const std::string& raw = "" );
std::string centerStringRaw( const std::string& input, size_t size,
                             const std::string& raw = "", char fill = ' ' );

} // namespace PHOENIX::print
