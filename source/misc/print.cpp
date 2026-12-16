/**
 * @file print.cpp
 * @brief Console formatting, the process-wide print controller and the --cli logfile tee.
 */

#include "misc/print.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>

#include "misc/detail/print_internal.hpp"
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

using namespace detail;

namespace {

/**
 * @brief Whether standard output is a terminal.
 * @return [bool] True when stdout is attached to a terminal.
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
 * @return [int] Visible console columns, or 100 when the query fails.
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
 * @param[in] name [const char*] Variable name.
 * @return [bool] True when the variable is set to a non-empty value.
 */
bool envSet( const char* name ) {
    const char* v = std::getenv( name );
    return v != nullptr && *v != '\0';
}

/**
 * @brief Reads an environment variable, empty when unset.
 * @param[in] name [const char*] Variable name.
 * @return [std::string] The value, or an empty string when unset.
 */
std::string envValue( const char* name ) {
    const char* v = std::getenv( name );
    return v ? std::string( v ) : std::string();
}

/**
 * @brief Resolves terminal, width, colour and progress mode on first use.
 * @param[in,out] c [Controller&] Controller whose terminal fields are filled on the first call.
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
 * @brief The severity glyph with the process colour setting applied.
 * @param[in] level [Level] Severity to render.
 * @return [std::string] The glyph as built by signFor() with the controller's colour setting.
 */
std::string sign( Level level ) { return signFor( level, ctl().color ); }

/**
 * @brief Maps a level to its filter rank; -1 means never filtered.
 * @param[in] level [Level] Severity to rank.
 * @return [int] Rank compared against `CliConfig::loglevel`, or -1 when the level is never filtered.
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
 * @brief Streams one accepted line to the configured logfile, if any.
 * The file is opened on first use and reopened when the path changes, since a
 * harness runstream reconstructs the parameters per config. It stays open for the
 * process lifetime, appended to, and flushed per line so a crash leaves a usable log.
 * @param[in,out] c [Controller&] Controller owning the logfile stream and its configured path.
 * @param[in] text [const std::string&] Line to append, without a trailing newline.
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

}

namespace detail {

Controller& ctl() {
    static Controller c;
    return c;
}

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

}

/**
 * @brief Splits a message on newlines, dropping one trailing empty line.
 * @param[in] s [const std::string&] Message text.
 * @return [std::vector<std::string>] One entry per line of @p s.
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

std::uint64_t warningCount() {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    return c.warning_count;
}

void line( Level level, const std::string& message, Style style ) {
    Controller& c = ctl();
    std::lock_guard<std::mutex> lk( c.mutex );
    ensureInit( c );

    if ( level == Level::Warning ) ++c.warning_count;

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

}
