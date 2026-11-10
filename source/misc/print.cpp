/**
 * @file print.cpp
 * @brief Console formatting, the live status block and the --cli logfile tee.
 */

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
        /**
         * @brief TODO
         */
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

/**
 * @brief Whether standard output is a terminal.
 * @return [bool] TODO
 */
bool detectTty() {
#ifdef _WIN32
    return _isatty( _fileno( stdout ) ) != 0;
#else
    return isatty( fileno( stdout ) ) != 0;
#endif
}

/**
 * @brief Terminal width in columns, falling back to 100 when it cannot be queried.
 * @return [int] TODO
 */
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

/**
 * @brief Whether an environment variable is present and non-empty.
 * @param[in] name [const char*] TODO
 * @return [bool] TODO
 */
bool envSet( const char* name ) {
    const char* v = std::getenv( name );
    return v != nullptr && *v != '\0';
}

/**
 * @brief Reads an environment variable, empty when unset.
 * @param[in] name [const char*] TODO
 * @return [std::string] TODO
 */
std::string envValue( const char* name ) {
    const char* v = std::getenv( name );
    return v ? std::string( v ) : std::string();
}

/**
 * @brief Removes ANSI escape sequences so a line is safe for a status row or logfile.
 * @param[in] in [const std::string&] TODO
 * @return [std::string] TODO
 */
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

/**
 * @brief Reinterprets a UTF-8 literal as a byte string.
 * @param[in] s [const char8_t*] TODO
 * @return [std::string] TODO
 * @note The box border and block glyphs are multi-byte but one column wide, so all
 * width arithmetic in this file counts codepoints, never bytes.
 */
std::string utf8( const char8_t* s ) {
    return std::string( reinterpret_cast<const char*>( s ) );
}

/**
 * @brief Concatenates @p n copies of @p unit.
 * @param[in] unit [const std::string&] TODO
 * @param[in] n [int] TODO
 * @return [std::string] TODO
 */
std::string repeat( const std::string& unit, int n ) {
    std::string out;
    if ( n <= 0 || unit.empty() ) return out;
    out.reserve( unit.size() * (size_t)n );
    for ( int i = 0; i < n; ++i ) out += unit;
    return out;
}

/**
 * @brief Cuts a string to at most @p cols visible columns without splitting a codepoint.
 * Escape sequences are copied through at zero cost, and a reset is appended when
 * truncation could have dropped the one that was open.
 * @param[in] s [const std::string&] TODO
 * @param[in] cols [int] TODO
 * @return [std::string] TODO
 */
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
            if ( i < s.size() ) ++i;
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

/**
 * @brief Truncates or pads a string to exactly @p cols visible columns.
 * @param[in] s [const std::string&] TODO
 * @param[in] cols [int] TODO
 * @return [std::string] TODO
 */
std::string padToWidth( const std::string& s, int cols ) {
    std::string t = truncateToWidth( s, cols );
    const int w = (int)displayWidth( t );
    if ( w < cols ) t += std::string( (size_t)( cols - w ), ' ' );
    return t;
}

/**
 * @brief Right-pads with @p fill to @p cols visible columns; never truncates.
 * @param[in] s [const std::string&] TODO
 * @param[in] cols [int] TODO
 * @param[in] fill [char] TODO
 * @return [std::string] TODO
 */
std::string padVisible( const std::string& s, int cols, char fill ) {
    const int w = (int)displayWidth( s );
    if ( w >= cols ) return s;
    return s + std::string( (size_t)( cols - w ), fill );
}

/**
 * @brief Wraps on whitespace and right-pads every line to exactly @p maxLen columns.
 * @param[in] text [const std::string&] TODO
 * @param[in] maxLen [int] TODO
 * @return [std::vector<std::string>] TODO
 * @note Escape sequences count as zero columns, so coloured cells wrap like plain text.
 */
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

/**
 * @brief Formats a number with two decimals, switching to scientific outside 1e-3..1e5.
 * @param[in] v [double] TODO
 * @return [std::string] TODO
 */
std::string fmtNum( double v ) {
    std::ostringstream ss;
    if ( v != 0.0 && ( std::abs( v ) >= 1e5 || std::abs( v ) < 1e-3 ) )
        ss << std::scientific << std::setprecision( 2 ) << v;
    else
        ss << std::fixed << std::setprecision( 2 ) << v;
    return ss.str();
}

/**
 * @brief Formats an ETA as hours/minutes/seconds at the coarsest useful precision.
 * @param[in] seconds [double] TODO
 * @return [std::string] "--" for a non-positive, NaN or infinite duration.
 */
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

/**
 * @brief One emitted line, as it will be replayed or shown in the status block.
 */
struct BufferedLine {
    std::string text;   ///< formatted text for the flush and the logfile
    std::string plain;  ///< undecorated message for the status block
    Level       level = Level::Info; ///< TODO
    bool        is_err = false; ///< TODO
    std::chrono::steady_clock::time_point at{}; ///< TODO
};

/**
 * @brief Process-wide printing state, guarded by @c mutex.
 */
struct Controller {
    std::mutex mutex; ///< TODO

    CliConfig config; ///< TODO
    bool      configured = false; ///< TODO

    bool tty   = false; ///< TODO
    int  width = 100; ///< TODO
    bool color = true; ///< TODO

    CliConfig::Progress mode = CliConfig::Progress::Live; ///< TODO
    bool active = false; ///< between begincli() and endcli()
    bool live   = false; ///< Live mode: buffers logs and owns the status block

    std::deque<BufferedLine>  recent; ///< last N lines, feeds the status block
    std::vector<BufferedLine> log;    ///< Live-mode replay buffer, flushed at endcli

    std::ofstream logfile;            ///< streaming --cli logfile tee
    std::string   logfile_path;       ///< path currently open in @c logfile

    int    quiet_depth = 0;           ///< active QuietScope nesting
    size_t quiet_suppressed = 0;      ///< Debug/Trace lines dropped while quiet

    int  lines_drawn = 0; ///< TODO
    int  last_decile = -1; ///< TODO
    bool last_emit_set = false; ///< a non-Live record was emitted, see progress()
    std::chrono::steady_clock::time_point last_draw{}; ///< TODO
    std::chrono::steady_clock::time_point last_emit{}; ///< TODO
};

/**
 * @brief Returns the process-wide controller, constructing it on first use.
 * @return [Controller&] TODO
 */
Controller& ctl() {
    static Controller c;
    return c;
}

/**
 * @brief Resolves terminal, width, colour and progress mode on first use.
 * @param[in,out] c [Controller&] TODO
 */
void ensureInit( Controller& c ) {
    if ( c.configured ) return;
    c.tty   = detectTty();
    c.width = std::max( 40, detectWidth() );
    c.color = c.tty && !envSet( "NO_COLOR" ) && envValue( "TERM" ) != "dumb";
    c.mode  = c.tty ? CliConfig::Progress::Live : CliConfig::Progress::Milestones;
    c.configured = true;
}

/**
 * @brief Builds the severity glyph, coloured unless @p color is false.
 * Presentation and Result keep the gutter but blank the sign, so the message column
 * lines up with every tagged line.
 * @param[in] level [Level] TODO
 * @param[in] color [bool] TODO
 * @return [std::string] TODO
 */
std::string signFor( Level level, bool color ) {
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

/**
 * @brief The severity glyph with the process colour setting applied.
 * @param[in] level [Level] TODO
 * @return [std::string] TODO
 */
std::string sign( Level level ) { return signFor( level, ctl().color ); }

/**
 * @brief Filled and empty glyphs of the progress bar.
 */
struct BarSymbols {
    std::string filled; ///< TODO
    std::string empty; ///< TODO
};

/**
 * @brief Resolves the bar glyphs for a symbol set.
 * @param[in] s [CliConfig::Symbols] TODO
 * @param[in] color [bool] TODO
 * @return [BarSymbols] TODO
 * @note With Blocks, both halves are the same glyph and only the colour tells them
 * apart; without colour the empty half becomes a space.
 */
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
            return { utf8( u8"\u2587" ), color ? utf8( u8"\u2587" ) : std::string( " " ) };
    }
#endif
}

/**
 * @brief Corner, horizontal and vertical glyphs of the status frame.
 */
struct BorderChars {
    std::string tl, tr, bl, br, h, v; ///< TODO
};

/**
 * @brief Resolves the frame glyphs, ASCII when extended symbols are compiled out.
 * @return [BorderChars] TODO
 */
BorderChars borderChars() {
#ifdef PHOENIX_NO_EXTENDED_SYMBOLS
    return { "+", "+", "+", "+", "-", "|" };
#else
    return { utf8( u8"\u256D" ), utf8( u8"\u256E" ), utf8( u8"\u2570" ), utf8( u8"\u256F" ),
             utf8( u8"\u2500" ), utf8( u8"\u2502" ) };
#endif
}

/**
 * @brief Maps a level to its filter rank; -1 means never filtered.
 * @param[in] level [Level] TODO
 * @return [int] TODO
 * @note Presentation ranks as Info so a mute suppresses it; Result is never filtered.
 */
int levelRank( Level level ) {
    switch ( level ) {
        case Level::Error:   return 0;
        case Level::Warning: return 1;
        case Level::Info:    return 2;
        case Level::Debug:   return 3;
        case Level::Trace:   return 4;
        case Level::Plain:      return -1;
        case Level::Presentation: return 2;
        case Level::Result:     return -1;
    }
    return 2;
}

/**
 * @brief TODO
 * @param[in,out] c [Controller&] TODO
 */
void eraseBlock( Controller& c );

/**
 * @brief Redraws the status block after erasing the previous one.
 * @param[in,out] c [Controller&] TODO
 * @param[in] stats [const Stats&] TODO
 * @note The height varies as log lines age out, so the old block is erased first.
 */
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

/**
 * @brief Erases the block without scrolling, leaving the cursor on its first line.
 * @param[in,out] c [Controller&] TODO
 */
void eraseBlock( Controller& c ) {
    if ( c.lines_drawn <= 0 ) return;
    if ( c.lines_drawn > 1 )
        std::cout << "\033[" << ( c.lines_drawn - 1 ) << "A\r";
    else
        std::cout << "\r";
    for ( int i = 0; i < c.lines_drawn; ++i ) {
        std::cout << EscapeSequence::CLEAR_LINE;
        if ( i + 1 < c.lines_drawn ) std::cout << "\033[1B";
    }
    if ( c.lines_drawn > 1 )
        std::cout << "\033[" << ( c.lines_drawn - 1 ) << "A\r";
    else
        std::cout << "\r";
    c.lines_drawn = 0;
}

/**
 * @brief Streams one accepted line to the configured logfile, if any.
 * The file is opened on first use and reopened when the path changes, since a
 * harness runstream reconstructs the parameters per config. It stays open for the
 * process lifetime, appended to, and flushed per line so a crash leaves a usable log.
 * @param[in,out] c [Controller&] TODO
 * @param[in] text [const std::string&] TODO
 * @note An unwritable path disables the tee silently.
 */
void teeLogfile( Controller& c, const std::string& text ) {
    if ( c.config.logfile.empty() ) return;
    if ( !c.logfile.is_open() || c.logfile_path != c.config.logfile ) {
        c.logfile.close();
        c.logfile.clear();
        c.logfile.open( c.config.logfile, std::ios::app );
        c.logfile_path = c.logfile ? c.config.logfile : std::string();
        if ( !c.logfile ) return;
    }
    c.logfile << text << "\n";
    c.logfile.flush();
}

/**
 * @brief One-line milestone rendering of the run state.
 * @param[in] s [const Stats&] TODO
 * @return [std::string] TODO
 */
std::string milestoneText( const Stats& s ) {
    const int pct = s.t_max > 0.0 ? (int)std::floor( 100.0 * s.t / s.t_max ) : 0;
    std::ostringstream ss;
    ss << "[" << std::setw( 3 ) << std::setfill( ' ' ) << pct << "%]  t " << fmtNum( s.t ) << "/" << fmtNum( s.t_max )
       << " ps  ETA " << fmtEta( s.remaining_s ) << "  " << fmtNum( s.it_per_s ) << " it/s";
    return ss.str();
}

/**
 * @brief One-line JSON rendering of the run state.
 * @param[in] s [const Stats&] TODO
 * @return [std::string] TODO
 */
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

/**
 * @brief One-line plain key=value rendering of the run state.
 * @param[in] s [const Stats&] TODO
 * @return [std::string] TODO
 */
std::string plainText( const Stats& s ) {
    const int pct = s.t_max > 0.0 ? (int)std::floor( 100.0 * s.t / s.t_max ) : 0;
    std::ostringstream ss;
    ss << std::setprecision( 6 )
       << "progress pct=" << pct << " t=" << s.t << "/" << s.t_max
       << " runtime=" << s.runtime_s << " remaining=" << s.remaining_s
       << " it_per_s=" << s.it_per_s << " ms_per_iter=" << s.ms_per_iter;
    return ss.str();
}

}

/**
 * @brief Splits a message on newlines, dropping one trailing empty line.
 * @param[in] s [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 * @note A single trailing newline does not produce a final empty line.
 */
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

    const std::vector<std::string> lines = splitMessage( message );
    std::string ret;
    for ( size_t i = 0; i < lines.size(); ++i ) {
        if ( i ) ret += "\n";
        ret += prefix;
        if ( lines[i].empty() ) continue;
        ret += open;
        ret += lines[i];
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
    return displayWidth( signFor( Level::Info, false ) ) + 4;
}

void raw( const std::string& text ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );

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

    if ( c.live ) {
        eraseBlock( c );
        std::cout << EscapeSequence::SHOW_CURSOR << std::flush;
        for ( const auto& b : c.log ) {
            if ( b.is_err ) {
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
    if ( suppressed > 0 )
        debug( "Suppressed " + std::to_string( suppressed ) + " verbose log line(s) during integration" );
}

void line( Level level, const std::string& message, Style style ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );

    if ( level != Level::Plain && levelRank( level ) > (int)c.config.loglevel ) return;

    const bool verbose = ( level == Level::Debug || level == Level::Trace );
    const bool hot     = c.quiet_depth > 0 && verbose;
    const bool in_box  = c.active && c.live;

    if ( hot && !in_box ) {
        ++c.quiet_suppressed;
        return;
    }

    std::string text = format( level, message, style );
    if ( !c.color ) text = stripAnsi( text );
    const bool is_err = ( level == Level::Error || level == Level::Warning );

    if ( in_box ) {
        const auto now = std::chrono::steady_clock::now();
        if ( hot ) {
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
        if ( final_record ) {
            if ( c.last_decile >= 10 ) return;
        } else if ( decile <= c.last_decile ) {
            return;
        }
    } else if ( final_record && c.last_decile >= 10 ) {
        return;
    }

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

}
