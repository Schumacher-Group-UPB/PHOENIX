#include "misc/print.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>

#include "misc/escape_sequences.hpp"

#ifdef _WIN32
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <io.h>
    #include <windows.h>
#else
    #include <sys/ioctl.h>
    #include <unistd.h>
#endif

namespace PHOENIX::print {

namespace {

bool detectTty() {
#ifdef _WIN32
    return _isatty( _fileno( stdout ) ) != 0;
#else
    return isatty( fileno( stdout ) ) != 0;
#endif
}

int detectWidth() {
#ifdef _WIN32
    CONSOLE_SCREEN_BUFFER_INFO csbi;
    if ( GetConsoleScreenBufferInfo( GetStdHandle( STD_OUTPUT_HANDLE ), &csbi ) )
        return csbi.srWindow.Right - csbi.srWindow.Left + 1;
    return 100;
#else
    struct winsize w;
    if ( ioctl( 0, TIOCGWINSZ, &w ) == 0 && w.ws_col > 0 ) return w.ws_col;
    return 100;
#endif
}

bool envSet( const char* name ) {
    const char* v = std::getenv( name );
    return v != nullptr && *v != '\0';
}

std::string envValue( const char* name ) {
    const char* v = std::getenv( name );
    return v ? std::string( v ) : std::string();
}

// Strip ANSI escape sequences ("\033[...<letter>") so a status line never
// contains colour codes and logfiles stay readable.
std::string stripAnsi( const std::string& in ) {
    std::string out;
    out.reserve( in.size() );
    for ( size_t i = 0; i < in.size(); ++i ) {
        if ( in[i] == '\033' && i + 1 < in.size() && in[i + 1] == '[' ) {
            i += 2;
            while ( i < in.size() && !( in[i] >= '@' && in[i] <= '~' ) ) i++;
            continue;
        }
        out += in[i];
    }
    return out;
}

// The box border and block glyphs are multi-byte but one column wide, so all
// width math counts codepoints, never bytes.

std::string utf8( const char8_t* s ) {
    return std::string( reinterpret_cast<const char*>( s ) );
}

std::string repeat( const std::string& unit, int n ) {
    std::string out;
    if ( n <= 0 || unit.empty() ) return out;
    out.reserve( unit.size() * (size_t)n );
    for ( int i = 0; i < n; ++i ) out += unit;
    return out;
}

// Keep `s` to at most `cols` VISIBLE columns without splitting a codepoint.
// ANSI escape sequences are copied through for free (they occupy no columns),
// and a trailing reset is appended if truncation could have dropped one.
std::string truncateToWidth( const std::string& s, int cols ) {
    if ( cols <= 0 ) return "";
    std::string out;
    int  w = 0;
    bool had_ansi = false;
    size_t i = 0;
    while ( i < s.size() ) {
        if ( s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[' ) {
            const size_t start = i;
            i += 2;
            while ( i < s.size() && !( s[i] >= '@' && s[i] <= '~' ) ) ++i;
            if ( i < s.size() ) ++i; // consume the final byte
            out.append( s, start, i - start );
            had_ansi = true;
            continue;
        }
        const unsigned char c = (unsigned char)s[i];
        size_t len = 1;
        if      ( ( c & 0x80 ) == 0x00 ) len = 1;
        else if ( ( c & 0xE0 ) == 0xC0 ) len = 2;
        else if ( ( c & 0xF0 ) == 0xE0 ) len = 3;
        else if ( ( c & 0xF8 ) == 0xF0 ) len = 4;
        if ( w + 1 > cols ) break;
        out.append( s, i, len );
        i += len;
        ++w;
    }
    if ( had_ansi && !( out.size() >= 4 && out.compare( out.size() - 4, 4, "\033[0m" ) == 0 ) )
        out += EscapeSequence::RESET;
    return out;
}

std::string padToWidth( const std::string& s, int cols ) {
    std::string t = truncateToWidth( s, cols );
    const int w = (int)displayWidth( t );
    if ( w < cols ) t += std::string( (size_t)( cols - w ), ' ' );
    return t;
}

// Right-pad `s` with `fill` to `cols` VISIBLE columns (never truncates).
std::string padVisible( const std::string& s, int cols, char fill ) {
    const int w = (int)displayWidth( s );
    if ( w >= cols ) return s;
    return s + std::string( (size_t)( cols - w ), fill );
}

// Wrap `text` on whitespace into lines of at most `maxLen` visible columns,
// each right-padded to exactly `maxLen` columns. ANSI escape sequences count as
// zero columns, so coloured cells wrap like their plain text.
std::vector<std::string> wrapToWidth( const std::string& text, int maxLen ) {
    std::vector<std::string> out;
    if ( maxLen <= 0 ) return out;
    std::istringstream iss( text );
    std::string word, line;
    auto flush = [&] {
        if ( !line.empty() ) {
            out.push_back( padVisible( line, maxLen, ' ' ) );
            line.clear();
        }
    };
    while ( iss >> word ) {
        if ( !line.empty() && (int)displayWidth( line ) + 1 + (int)displayWidth( word ) > maxLen )
            flush();
        if ( !line.empty() ) line += " ";
        line += word;
    }
    flush();
    return out;
}

std::string fmtNum( double v ) {
    std::ostringstream ss;
    if ( v != 0.0 && ( std::abs( v ) >= 1e5 || std::abs( v ) < 1e-3 ) )
        ss << std::scientific << std::setprecision( 2 ) << v;
    else
        ss << std::fixed << std::setprecision( 2 ) << v;
    return ss.str();
}

std::string fmtEta( double seconds ) {
    if ( !( seconds > 0.0 ) || std::isnan( seconds ) || std::isinf( seconds ) ) return "--";
    const long total = (long)seconds;
    const long h = total / 3600;
    const long m = ( total % 3600 ) / 60;
    const long s = total % 60;
    std::ostringstream ss;
    if ( h > 0 )      ss << h << "h" << std::setw( 2 ) << std::setfill( '0' ) << m << "m";
    else if ( m > 0 ) ss << m << "m" << std::setw( 2 ) << std::setfill( '0' ) << s << "s";
    else              ss << s << "s";
    return ss.str();
}

struct BufferedLine {
    std::string text;   // formatted (colour + sign) for the flush / logfile
    std::string plain;  // undecorated message for the status block
    Level       level = Level::Info;
    bool        is_err = false;
    std::chrono::steady_clock::time_point at{};
};

struct Controller {
    std::mutex mutex;

    CliConfig config;
    bool      configured = false;

    bool tty   = false;
    int  width = 100;
    bool color = true;

    CliConfig::Progress mode = CliConfig::Progress::Live;
    bool active = false; // between begincli() and endcli()
    bool live   = false; // Live mode: buffer logs + own the 5-line block

    std::deque<BufferedLine>  recent; // last N, feeds the status lines
    std::vector<BufferedLine> log;    // Live-mode replay buffer, flushed at endcli

    std::ofstream logfile;            // streaming --cli logfile tee
    std::string   logfile_path;       // path currently open in `logfile`

    int    quiet_depth = 0;           // active QuietScope nesting
    size_t quiet_suppressed = 0;      // Debug/Trace lines dropped while quiet

    int  lines_drawn = 0;
    int  last_decile = -1;
    bool last_emit_set = false; // a non-Live record was emitted (see progress())
    std::chrono::steady_clock::time_point last_draw{};
    std::chrono::steady_clock::time_point last_emit{};
};

Controller& ctl() {
    static Controller c;
    return c;
}

void ensureInit( Controller& c ) {
    if ( c.configured ) return;
    c.tty   = detectTty();
    c.width = std::max( 40, detectWidth() );
    c.color = c.tty && !envSet( "NO_COLOR" ) && envValue( "TERM" ) != "dumb";
    c.mode  = c.tty ? CliConfig::Progress::Live : CliConfig::Progress::Milestones;
    c.configured = true;
}

std::string signFor( Level level, bool color ) {
    // Presentation and Result keep the gutter but blank the sign: spaces as wide
    // as the info glyph, so the message column lines up with every tagged line.
    if ( level == Level::Presentation || level == Level::Result )
        return std::string( displayWidth( signFor( Level::Info, false ) ), ' ' );

    auto c = [color]( const std::string& code ) { return color ? code : std::string(); };
#ifdef PHOENIX_NO_EXTENDED_SYMBOLS
    (void)c;
    switch ( level ) {
        case Level::Info:    return "[i]";
        case Level::Warning: return "[w]";
        case Level::Error:   return "[x]";
        case Level::Debug:   return "[o]";
        case Level::Trace:   return "[t]";
        default:             return "";
    }
#else
    switch ( level ) {
        case Level::Info:    return c( EscapeSequence::BLUE )   + utf8( u8"\u2139" ) + c( EscapeSequence::RESET );
        case Level::Warning: return c( EscapeSequence::YELLOW ) + utf8( u8"\u26A0" ) + c( EscapeSequence::RESET );
        case Level::Error:   return c( EscapeSequence::RED )    + utf8( u8"\u2612" ) + c( EscapeSequence::RESET );
        case Level::Debug:   return c( EscapeSequence::GRAY )   + utf8( u8"\u2699" ) + c( EscapeSequence::RESET );
        case Level::Trace:   return c( EscapeSequence::GRAY )   + utf8( u8"\u21B3" ) + c( EscapeSequence::RESET );
        default:             return "";
    }
#endif
}

std::string sign( Level level ) { return signFor( level, ctl().color ); }

struct BarSymbols {
    std::string filled;
    std::string empty;
};

BarSymbols barSymbols( CliConfig::Symbols s, bool color ) {
#ifdef PHOENIX_NO_EXTENDED_SYMBOLS
    (void)s; (void)color;
    return { "#", "-" };
#else
    switch ( s ) {
        case CliConfig::Symbols::Ascii: return { "#", "." };
        case CliConfig::Symbols::Shade: return { utf8( u8"\u2588" ), utf8( u8"\u2591" ) };
        case CliConfig::Symbols::Line:  return { utf8( u8"\u2501" ), utf8( u8"\u2500" ) };
        case CliConfig::Symbols::None:  return { "", "" };
        case CliConfig::Symbols::Blocks:
        default:
            // One block glyph for both halves, told apart by colour. Without
            // colour the empty half is a space.
            return { utf8( u8"\u2587" ), color ? utf8( u8"\u2587" ) : std::string( " " ) };
    }
#endif
}

struct BorderChars {
    std::string tl, tr, bl, br, h, v;
};

BorderChars borderChars() {
#ifdef PHOENIX_NO_EXTENDED_SYMBOLS
    return { "+", "+", "+", "+", "-", "|" };
#else
    return { utf8( u8"\u256D" ), utf8( u8"\u256E" ), utf8( u8"\u2570" ), utf8( u8"\u256F" ),
             utf8( u8"\u2500" ), utf8( u8"\u2502" ) };
#endif
}

int levelRank( Level level ) {
    switch ( level ) {
        case Level::Error:   return 0;
        case Level::Warning: return 1;
        case Level::Info:    return 2;
        case Level::Debug:   return 3;
        case Level::Trace:   return 4;
        case Level::Plain:      return -1;     // never filtered
        case Level::Presentation: return 2;    // ranks as Info: mute suppresses it
        case Level::Result:     return -1;     // never filtered (final result)
    }
    return 2;
}

// Redraw the block. The height is variable (log lines age out), so erase the
// previous block first, then draw the new one from its first line.
void eraseBlock( Controller& c );

void drawBlock( Controller& c, const Stats& stats ) {
    eraseBlock( c );

    std::vector<StatusLog> recent;
    const auto now = std::chrono::steady_clock::now();
    for ( const auto& b : c.recent ) {
        const double age = std::chrono::duration<double>( now - b.at ).count();
        if ( age > c.config.log_ttl ) continue;
        recent.push_back( { b.level, b.plain } );
    }

    const std::vector<std::string> lines =
        renderStatus( stats, c.width, recent, c.config.symbols, c.color, c.config.log_lines );
    if ( lines.empty() ) return;

    for ( size_t i = 0; i < lines.size(); ++i ) {
        std::cout << EscapeSequence::CLEAR_LINE << lines[i];
        if ( i + 1 < lines.size() ) std::cout << "\n";
    }
    std::cout << std::flush;
    c.lines_drawn = (int)lines.size();
}

// Erase the block without scrolling, leaving the cursor on its first line.
void eraseBlock( Controller& c ) {
    if ( c.lines_drawn <= 0 ) return;
    if ( c.lines_drawn > 1 )
        std::cout << "\033[" << ( c.lines_drawn - 1 ) << "A\r";
    else
        std::cout << "\r";
    for ( int i = 0; i < c.lines_drawn; ++i ) {
        std::cout << EscapeSequence::CLEAR_LINE;
        if ( i + 1 < c.lines_drawn ) std::cout << "\033[1B"; // down one row, no scroll
    }
    if ( c.lines_drawn > 1 )
        std::cout << "\033[" << ( c.lines_drawn - 1 ) << "A\r";
    else
        std::cout << "\r";
    c.lines_drawn = 0;
}

// Stream one accepted line to the --cli logfile. The file is opened on first
// use and (re)opened when the configured path changes (a harness runstream
// reconstructs SystemParameters, hence print::configure, per config). Kept open
// for the life of the process and appended to; lines are flushed immediately so
// a crash still leaves a usable log.
void teeLogfile( Controller& c, const std::string& text ) {
    if ( c.config.logfile.empty() ) return;
    if ( !c.logfile.is_open() || c.logfile_path != c.config.logfile ) {
        c.logfile.close();
        c.logfile.clear();
        c.logfile.open( c.config.logfile, std::ios::app );
        c.logfile_path = c.logfile ? c.config.logfile : std::string();
        if ( !c.logfile ) return; // unwritable path: stay silent, like before
    }
    c.logfile << text << "\n";
    c.logfile.flush();
}

std::string milestoneText( const Stats& s ) {
    const int pct = s.t_max > 0.0 ? (int)std::floor( 100.0 * s.t / s.t_max ) : 0;
    std::ostringstream ss;
    ss << "[" << std::setw( 3 ) << std::setfill( ' ' ) << pct << "%]  t " << fmtNum( s.t ) << "/" << fmtNum( s.t_max )
       << " ps  ETA " << fmtEta( s.remaining_s ) << "  " << fmtNum( s.it_per_s ) << " it/s";
    return ss.str();
}

std::string jsonText( const Stats& s ) {
    const double prog = s.t_max > 0.0 ? s.t / s.t_max : 0.0;
    std::ostringstream ss;
    ss << std::setprecision( 6 )
       << "{\"t\":" << s.t << ",\"t_max\":" << s.t_max << ",\"progress\":" << prog
       << ",\"runtime_s\":" << s.runtime_s << ",\"remaining_s\":" << s.remaining_s
       << ",\"it_per_s\":" << s.it_per_s << ",\"ms_per_iter\":" << s.ms_per_iter
       << ",\"dt\":" << s.dt << "}";
    return ss.str();
}

std::string plainText( const Stats& s ) {
    const int pct = s.t_max > 0.0 ? (int)std::floor( 100.0 * s.t / s.t_max ) : 0;
    std::ostringstream ss;
    ss << std::setprecision( 6 )
       << "progress pct=" << pct << " t=" << s.t << "/" << s.t_max
       << " runtime=" << s.runtime_s << " remaining=" << s.remaining_s
       << " it_per_s=" << s.it_per_s << " ms_per_iter=" << s.ms_per_iter;
    return ss.str();
}

} // namespace

// Split on '\n'; a single trailing newline does not yield a final empty line.
static std::vector<std::string> splitMessage( const std::string& s ) {
    std::vector<std::string> out;
    std::string cur;
    for ( char ch : s ) {
        if ( ch == '\n' ) { out.push_back( cur ); cur.clear(); }
        else cur += ch;
    }
    out.push_back( cur );
    if ( out.size() > 1 && out.back().empty() ) out.pop_back();
    return out;
}

std::string format( Level level, const std::string& message, Style style ) {
    if ( level == Level::Plain ) return message;

    const bool colored = ctl().color;
    const std::string prefix = sign( level ) + "  | ";

    // Style codes for one line (empty when colour is off).
    std::string open;
    if ( colored ) {
        if ( has( style, Style::ColorText ) ) {
            switch ( level ) {
                case Level::Info:    open += EscapeSequence::BLUE; break;
                case Level::Warning: open += EscapeSequence::YELLOW; break;
                case Level::Error:   open += EscapeSequence::RED; break;
                case Level::Debug:   open += EscapeSequence::GRAY; break;
                case Level::Trace:   open += EscapeSequence::GRAY; break;
                default: break;
            }
        } else if ( has( style, Style::Secondary ) ) {
            open += EscapeSequence::GRAY;
        }
        if ( has( style, Style::Underline ) ) open += EscapeSequence::UNDERLINE;
        if ( has( style, Style::Bold ) )      open += EscapeSequence::BOLD;
    }

    // Every line gets the gutter, including blank separator lines, so
    // multi-line blocks (the banner, summaries, help) form one continuous
    // left rail instead of breaking the "  | " column on empty rows.
    const std::vector<std::string> lines = splitMessage( message );
    std::string ret;
    for ( size_t i = 0; i < lines.size(); ++i ) {
        if ( i ) ret += "\n";
        ret += prefix;
        if ( lines[i].empty() ) continue;
        ret += open;
        ret += lines[i];
        // Close only when this line actually opened a colour and did not already
        // close it: the sign resets itself and a plain line carries no style.
        const bool ends_reset = !EscapeSequence::RESET.empty() && lines[i].size() >= EscapeSequence::RESET.size()
                             && lines[i].compare( lines[i].size() - EscapeSequence::RESET.size(),
                                                  EscapeSequence::RESET.size(), EscapeSequence::RESET ) == 0;
        if ( colored && !ends_reset && ( !open.empty() || lines[i].find( '\033' ) != std::string::npos ) )
            ret += EscapeSequence::RESET;
    }
    return ret;
}

void print( const std::string& message, Style style ) {
    line( Level::Presentation, message, style );
}

void result( const std::string& message, Style style ) {
    line( Level::Result, message, style );
}

size_t prefixWidth() {
    return displayWidth( signFor( Level::Info, false ) ) + 4; // sign + "  | "
}

void raw( const std::string& text ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );

    // Presentation output never belongs inside the live status block; drop the
    // block first so the text is not interleaved with a half-drawn frame (the
    // next progress() call redraws it below).
    if ( c.live && c.lines_drawn > 0 ) eraseBlock( c );

    std::cout << ( c.color ? text : stripAnsi( text ) );
    std::cout.flush();
}

bool colorEnabled() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );
    return c.color;
}

int width() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );
    return c.width;
}

void configure( const CliConfig& config ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );

    c.config = config;
    c.tty    = detectTty();
    c.width  = config.width > 0 ? config.width : detectWidth();
    if ( c.width < 40 ) c.width = 40;

    bool color = true;
    if ( config.color == CliConfig::Color::Never ) {
        color = false;
    } else if ( config.color == CliConfig::Color::Auto ) {
        color = c.tty && !envSet( "NO_COLOR" ) && envValue( "TERM" ) != "dumb";
    }
    c.color = color;

    CliConfig::Progress mode = config.progress;
    if ( mode == CliConfig::Progress::Auto )
        mode = c.tty ? CliConfig::Progress::Live : CliConfig::Progress::Milestones;
    c.mode = mode;

    c.configured = true;

    // Restore the cursor even if the process leaves through an exit path that
    // does not reach endcli().
    static bool atexit_installed = false;
    if ( !atexit_installed ) {
        atexit_installed = true;
        std::atexit( [] { endcli(); } );
    }
}

bool cliActive() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    return c.active;
}

void begincli() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );

    if ( c.active ) return;
    c.active      = true;
    c.live        = ( c.mode == CliConfig::Progress::Live );
    c.recent.clear();
    c.log.clear();
    c.last_decile = -1;
    c.last_emit_set = false;
    c.lines_drawn = 0;
    c.last_draw   = std::chrono::steady_clock::now();

    if ( c.live ) std::cout << EscapeSequence::HIDE_CURSOR;
}

void endcli() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    if ( !c.active ) return;

    // Only Live mode hid its lines; only Live mode replays them. The logfile has
    // already received every line at emit time, so it is not written here.
    if ( c.live ) {
        eraseBlock( c );
        std::cout << EscapeSequence::SHOW_CURSOR << std::flush;
        for ( const auto& b : c.log ) {
            if ( b.is_err ) {
                // Keep the relative order when stdout/stderr share a destination.
                std::cout.flush();
                std::cerr << b.text << "\n";
            } else {
                std::cout << b.text << "\n";
            }
        }
        std::cout.flush();
        std::cerr.flush();
    }

    c.log.clear();
    c.recent.clear();
    c.active = false;
    c.live   = false;
}

bool quietActive() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    return c.quiet_depth > 0;
}

QuietScope::QuietScope() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    if ( c.quiet_depth == 0 ) c.quiet_suppressed = 0;
    ++c.quiet_depth;
}

QuietScope::~QuietScope() {
    size_t suppressed = 0;
    {
        Controller& c = ctl();
        std::lock_guard<std::mutex> lk( c.mutex );
        if ( c.quiet_depth > 0 ) --c.quiet_depth;
        if ( c.quiet_depth == 0 ) suppressed = c.quiet_suppressed;
    }
    // One summary line when verbose output was actually dropped, so a debug/trace
    // run can tell the integration loop was silencing per-step spam.
    if ( suppressed > 0 )
        debug( "Suppressed " + std::to_string( suppressed ) + " verbose log line(s) during integration" );
}

void line( Level level, const std::string& message, Style style ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );

    if ( level != Level::Plain && levelRank( level ) > (int)c.config.loglevel ) return;

    const bool verbose = ( level == Level::Debug || level == Level::Trace );
    const bool hot     = c.quiet_depth > 0 && verbose; // inside the integration loop
    const bool in_box  = c.active && c.live;           // the live status block owns output

    // A hot-loop verbose line outside the live box (milestone/JSON/plain/off
    // stdout) would flood the log: drop it and count it for the summary. Inside
    // the box it is welcome — the box is transient and bounded by log_ttl/logs.
    if ( hot && !in_box ) {
        ++c.quiet_suppressed;
        return;
    }

    std::string text = format( level, message, style );
    // Any ANSI embedded in the message must also obey --cli nocolor.
    if ( !c.color ) text = stripAnsi( text );
    const bool is_err = ( level == Level::Error || level == Level::Warning );

    // Live mode hides lines until endcli (they feed the status block and are
    // replayed on exit). Every other mode prints them immediately — once.
    if ( in_box ) {
        const auto now = std::chrono::steady_clock::now();
        if ( hot ) {
            // Hot-loop verbose feeds the "Last Logs" area only: never retained
            // for the endcli replay and never tee'd per iteration, so a verbose
            // run neither floods the terminal on teardown nor bloats the file.
            c.recent.push_back( { std::string(), message, level, is_err, now } );
            if ( c.recent.size() > 64 ) c.recent.pop_front();
            return;
        }
        if ( !c.config.logfile.empty() ) teeLogfile( c, stripAnsi( text ) );
        c.log.push_back( { text, message, level, is_err, now } );
        c.recent.push_back( { text, message, level, is_err, now } );
        if ( c.recent.size() > 64 ) c.recent.pop_front();
        return;
    }

    // Every accepted line is tee'd to the logfile exactly once, whether or not a
    // CLI session is active (so initialization lines are captured too).
    if ( !c.config.logfile.empty() ) teeLogfile( c, stripAnsi( text ) );

    std::ostream& os = is_err ? std::cerr : std::cout;
    os << text << "\n";
    if ( is_err ) os.flush();
}

void progress( const Stats& stats ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    if ( !c.active ) return;

    if ( c.mode == CliConfig::Progress::Live ) {
        const auto now = std::chrono::steady_clock::now();
        if ( c.lines_drawn > 0 ) {
            const double dt = std::chrono::duration<double>( now - c.last_draw ).count();
            if ( dt < c.config.every ) return;
        }
        drawBlock( c, stats );
        c.last_draw = now;
        return;
    }

    if ( c.mode == CliConfig::Progress::Off ) return;

    const int pct = stats.t_max > 0.0 ? (int)std::floor( 100.0 * stats.t / stats.t_max ) : 0;
    const int decile = std::clamp( pct / 10, 0, 10 );
    const auto now = std::chrono::steady_clock::now();
    const bool final_record = decile >= 10;

    if ( c.mode == CliConfig::Progress::Milestones ) {
        // Milestone de-duplication: one text line per crossed 10% step. The
        // final 100% record is always emitted, however recently the previous one
        // went out — but only once.
        if ( final_record ) {
            if ( c.last_decile >= 10 ) return;
        } else if ( decile <= c.last_decile ) {
            return;
        }
    } else if ( final_record && c.last_decile >= 10 ) {
        // json/plain are a plain time series, not decile milestones: they must
        // not be decile-gated (that is what made `every` look ignored).
        return;
    }

    // Time gate: `every` throttles every non-Live mode, not just Live. The final
    // record ignores it so a run always ends with a 100% sample.
    if ( !final_record && c.last_emit_set &&
         std::chrono::duration<double>( now - c.last_emit ).count() < c.config.every )
        return;

    c.last_decile     = decile;
    c.last_emit       = now;
    c.last_emit_set   = true;

    switch ( c.mode ) {
        case CliConfig::Progress::Milestones: std::cout << milestoneText( stats ) << "\n"; break;
        case CliConfig::Progress::Json:       std::cout << jsonText( stats ) << "\n"; break;
        case CliConfig::Progress::Plain:      std::cout << plainText( stats ) << "\n"; break;
        default: break;
    }
    std::cout << std::flush;
}

// Number of visible display columns: ANSI escape sequences count as zero,
// every other UTF-8 codepoint as one.
size_t displayWidth( const std::string& s ) {
    size_t w = 0;
    for ( size_t i = 0; i < s.size(); ) {
        if ( s[i] == '\033' && i + 1 < s.size() && s[i + 1] == '[' ) {
            i += 2;
            while ( i < s.size() && !( s[i] >= '@' && s[i] <= '~' ) ) ++i;
            if ( i < s.size() ) ++i;
            continue;
        }
        if ( ( static_cast<unsigned char>( s[i] ) & 0xC0 ) != 0x80 ) ++w;
        ++i;
    }
    return w;
}

std::string fillLine( size_t size, char fill ) {
    return std::string( size, fill );
}

std::vector<std::string> wrapText( const std::string& text, size_t width, const std::string& indent ) {
    if ( width == 0 ) width = 40;
    std::vector<std::string> out;
    std::istringstream lines( text );
    std::string paragraph;
    while ( std::getline( lines, paragraph ) ) {
        if ( paragraph.empty() ) { out.push_back( indent ); continue; }
        std::istringstream words( paragraph );
        std::string word, line;
        while ( words >> word ) {
            if ( !line.empty()
                 && displayWidth( indent ) + displayWidth( line ) + 1 + displayWidth( word ) > width ) {
                out.push_back( indent + line );
                line.clear();
            }
            if ( !line.empty() ) line += ' ';
            line += word;
        }
        out.push_back( indent + line );
    }
    return out;
}

std::string unifyLength( std::string w1, std::string w2, std::string w3,
                         int L1, int L2, int L3, std::string separator ) {
    const auto lines1 = wrapToWidth( w1, L1 );
    const auto lines2 = wrapToWidth( w2, L2 );
    const auto lines3 = wrapToWidth( w3, L3 );

    std::string result;
    const size_t maxLines = std::max( std::max( lines1.size(), lines2.size() ), lines3.size() );
    for ( size_t i = 0; i < maxLines; ++i ) {
        result += ( i < lines1.size() ? lines1[i] : std::string( (size_t)std::max( L1, 0 ), ' ' ) );
        result += separator;
        result += ( i < lines2.size() ? lines2[i] : std::string( (size_t)std::max( L2, 0 ), ' ' ) );
        result += separator;
        result += ( i < lines3.size() ? lines3[i] : std::string( (size_t)std::max( L3, 0 ), ' ' ) );
        if ( i + 1 < maxLines ) result += "\n";
    }
    return result;
}

std::string centerString( const std::string& input, size_t size, char fill, const std::string& raw ) {
    const std::string& measure = raw.empty() ? input : raw;
    const int content = (int)displayWidth( measure );
    const int total   = (int)size;
    if ( content >= total ) return input;
    const int left  = ( total - content ) / 2;
    const int right = total - content - left;
    return std::string( (size_t)left, fill ) + input + std::string( (size_t)right, fill );
}

std::string centerStringRaw( const std::string& input, size_t size, const std::string& raw, char fill ) {
    return centerString( input, size, fill, raw );
}

std::vector<std::string> renderStatus( const Stats& stats, int width,
                                       const std::vector<StatusLog>& recent_logs,
                                       CliConfig::Symbols symbols, bool color, int log_lines ) {
    const int box   = std::clamp( width, 20, 100 );
    const int inner = box - 2;
    const auto b    = borderChars();

#ifdef PHOENIX_NO_EXTENDED_SYMBOLS
    const std::string sep = " | ";
#else
    const std::string sep = utf8( u8" \u00B7 " );
#endif

    // One framed content row: a leading space, the text, a trailing space, then
    // padded/truncated to the inner width so the right border lines up exactly.
    auto frame = [&]( const std::string& text ) {
        return b.v + padToWidth( " " + truncateToWidth( text, inner - 2 ) + " ", inner ) + b.v;
    };

    std::vector<std::string> lines;

    {
        const std::string title = " PHOENIX ";
        const int tw = (int)displayWidth( title );
        if ( inner >= tw + 3 )
            lines.push_back( b.tl + b.h + title + repeat( b.h, inner - 1 - tw ) + b.tr );
        else
            lines.push_back( b.tl + repeat( b.h, inner ) + b.tr );
    }

    {
        const double pct  = stats.t_max > 0.0 ? 100.0 * stats.t / stats.t_max : 0.0;
        const int    ipct = (int)std::clamp( pct, 0.0, 100.0 );

        std::ostringstream tail;
        tail << ipct << "%   t " << fmtNum( stats.t ) << "/" << fmtNum( stats.t_max )
             << " ps   ETA " << fmtEta( stats.remaining_s );

        if ( symbols == CliConfig::Symbols::None ) {
            lines.push_back( frame( tail.str() ) );
        } else {
            const auto sym   = barSymbols( symbols, color );
            const int  tailW = (int)displayWidth( tail.str() );
            int barW = std::clamp( inner - 1 - 2 - tailW - 2, 6, 40 );
            const int nfilled = (int)std::clamp( pct / 100.0 * barW, 0.0, (double)barW );

            std::string bar = "[";
            if ( color ) bar += EscapeSequence::BLUE;
            bar += repeat( sym.filled, nfilled );
            if ( color ) bar += EscapeSequence::GRAY;
            bar += repeat( sym.empty, barW - nfilled );
            if ( color ) bar += EscapeSequence::RESET;
            bar += "]";

            lines.push_back( frame( bar + "  " + tail.str() ) );
        }
    }

    // Transient log lines: the last `log_lines` still within the TTL, newest
    // last. The first carries the "Last Logs:" label; the rest are indented.
    const size_t want = (size_t)std::clamp( log_lines, 0, 20 );
    const size_t show = std::min( want, recent_logs.size() );
    const std::string label  = "Last Logs: ";
    const std::string indent( label.size(), ' ' );
    const size_t first = recent_logs.size() - show;
    for ( size_t k = first; k < recent_logs.size(); ++k ) {
        const auto& lg = recent_logs[k];
        lines.push_back( frame( ( k == first ? label : indent ) + signFor( lg.level, color ) + " " + lg.message ) );
    }

    {
        std::ostringstream s1;
        s1 << "runtime " << fmtNum( stats.runtime_s ) << "s" << sep
           << fmtNum( stats.it_per_s ) << " it/s" << sep
           << fmtNum( stats.ms_per_iter ) << " ms/it" << sep
           << fmtNum( stats.memory_mb ) << " MB";
        lines.push_back( frame( s1.str() ) );
    }
    {
        std::ostringstream s2;
        s2 << stats.iterator << sep << stats.system << sep << stats.precision << sep
           << stats.backend << sep << stats.grid << sep << "dt " << fmtNum( stats.dt );
        lines.push_back( frame( s2.str() ) );
    }

    lines.push_back( b.bl + repeat( b.h, inner ) + b.br );
    return lines;
}

} // namespace PHOENIX::print
