// PHOENIX_print_test — unit checks for PHOENIX::print.
//
// Host-only, no TTY and no CUDA/GUI needed: it drives the pure pieces of the
// print module (format() and renderStatus()) so the bordered status-block
// layout, the runtime colour switch, the symbol sets and the width rule stay
// covered. Exit code is non-zero on any failure.

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "misc/print.hpp"

using namespace PHOENIX;

namespace {

int failures = 0;

void check( bool condition, const std::string& name ) {
    if ( condition ) {
        std::cout << "  PASS  " << name << "\n";
    } else {
        std::cout << "  FAIL  " << name << "\n";
        ++failures;
    }
}

std::string u8( const char8_t* s ) { return std::string( reinterpret_cast<const char*>( s ) ); }

bool allWidth( const std::vector<std::string>& lines, int width ) {
    for ( const auto& l : lines )
        if ( (int)print::displayWidth( l ) != width ) return false;
    return true;
}

print::Stats sampleStats() {
    print::Stats st;
    st.t = 620.0;
    st.t_max = 1000.0;
    st.runtime_s = 182.0;
    st.iterations = 53480;
    st.dt = 0.05;
    st.remaining_s = 111.6;
    st.it_per_s = 293.8;
    st.ms_per_iter = 3.4;
    st.memory_mb = 812.0;
    st.iterator = "RK4";
    st.system = "Scalar";
    st.precision = "fp32";
    st.backend = "cuda";
    st.grid = "512x512";
    return st;
}

} // namespace

int main() {
    // ---- format(): colour off -------------------------------------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Never;
        cfg.progress = CliConfig::Progress::Off;
        print::configure( cfg );

        const std::string s = print::format( print::Level::Info, "hello" );
        check( s.find( "hello" ) != std::string::npos, "format keeps the message" );
        check( s.find( "  | " ) != std::string::npos, "format keeps the sign separator" );
        check( s.find( '\033' ) == std::string::npos, "nocolor emits no ANSI" );
    }

    // ---- format(): colour forced on -------------------------------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Always;
        cfg.progress = CliConfig::Progress::Off;
        print::configure( cfg );

        const std::string s = print::format( print::Level::Error, "boom" );
        check( s.find( '\033' ) != std::string::npos, "color always emits ANSI" );
        check( s.find( "boom" ) != std::string::npos, "error keeps the message" );
    }

    // ---- displayWidth() --------------------------------------------------
    check( print::displayWidth( "abc" ) == 3, "displayWidth ascii" );
    check( print::displayWidth( u8( u8"\u2587\u2587" ) ) == 2, "displayWidth multi-byte glyphs" );
    check( print::displayWidth( "\033[91mabc\033[0m" ) == 3, "displayWidth ignores ANSI" );

    // ---- renderStatus(): bordered block with two logs --------------------
    {
        const std::vector<print::StatusLog> logs = {
            { print::Level::Info, "previous log" },
            { print::Level::Warning, "most recent log" },
        };
        const auto lines = print::renderStatus( sampleStats(), 100, logs );

        check( lines.size() == 7, "renderStatus: top + bar + 2 logs + 2 stats + bottom" );
        check( lines.front().substr( 0, 3 ) == u8( u8"\u256D" ), "top-left rounded corner" );
        check( lines.back().substr( 0, 3 ) == u8( u8"\u2570" ), "bottom-left rounded corner" );
        check( allWidth( lines, 100 ), "every line is exactly `width` columns" );
        check( lines[1].find( '[' ) != std::string::npos && lines[1].find( '%' ) != std::string::npos,
               "bar row carries the bar and percentage" );
        check( lines[2].find( "Last Logs: " ) != std::string::npos, "log area is labelled 'Last Logs:'" );
        check( lines[2].find( "previous log" ) != std::string::npos, "log row 1 is the older log" );
        check( lines[3].find( "most recent log" ) != std::string::npos, "log row 2 is the newest log" );
        check( lines[4].find( "it/s" ) != std::string::npos, "stats row carries the rate" );
        check( lines[5].find( "RK4" ) != std::string::npos && lines[5].find( "cuda" ) != std::string::npos,
               "stats row carries the config" );
    }

    // ---- renderStatus(): no logs shrinks the block -----------------------
    {
        const auto lines = print::renderStatus( sampleStats(), 100, {} );
        check( lines.size() == 5, "renderStatus without logs is top + bar + 2 stats + bottom" );
        check( allWidth( lines, 100 ), "no-log block lines stay `width` columns" );
    }

    // ---- renderStatus(): narrow terminal ---------------------------------
    {
        const auto lines = print::renderStatus( sampleStats(), 30, {} );
        check( lines.size() == 5 && allWidth( lines, 30 ), "narrow width: 5 lines of 30 columns" );
    }

    // ---- renderStatus(): symbol sets -------------------------------------
    {
        const auto ascii = print::renderStatus( sampleStats(), 80, {}, CliConfig::Symbols::Ascii, false );
        check( ascii[1].find( '#' ) != std::string::npos, "ascii symbols use '#'" );

        const auto shade = print::renderStatus( sampleStats(), 80, {}, CliConfig::Symbols::Shade, false );
        check( shade[1].find( u8( u8"\u2588" ) ) != std::string::npos, "shade symbols use the full block" );

        const auto none = print::renderStatus( sampleStats(), 80, {}, CliConfig::Symbols::None, false );
        check( none[1].find( '[' ) == std::string::npos && none[1].find( '%' ) != std::string::npos,
               "symbols none shows only the percentage" );
    }

    // ---- renderStatus(): colour adds ANSI, plain does not ----------------
    {
        const std::vector<print::StatusLog> logs = { { print::Level::Info, "hello" } };
        const auto plain  = print::renderStatus( sampleStats(), 80, logs, CliConfig::Symbols::Blocks, false );
        const auto colour = print::renderStatus( sampleStats(), 80, logs, CliConfig::Symbols::Blocks, true );
        bool plain_clean = true;
        for ( const auto& l : plain )
            if ( l.find( '\033' ) != std::string::npos ) plain_clean = false;
        check( plain_clean, "plain render has no ANSI" );
        check( colour[1].find( '\033' ) != std::string::npos, "coloured render has ANSI" );

        bool same_width = plain.size() == colour.size();
        for ( size_t i = 0; same_width && i < plain.size(); ++i )
            if ( print::displayWidth( plain[i] ) != print::displayWidth( colour[i] ) ) same_width = false;
        check( same_width, "coloured rows keep the plain visible width (borders align)" );
    }

    // ---- renderStatus(): long log message is truncated to the frame ------
    {
        const std::vector<print::StatusLog> logs = {
            { print::Level::Info, std::string( 400, 'x' ) },
        };
        const auto lines = print::renderStatus( sampleStats(), 80, logs );
        check( lines.size() == 6, "one log adds one row" );
        check( allWidth( lines, 80 ), "over-long log is truncated to the frame width" );
    }

    // ---- renderStatus(): log_lines controls the log window ----------------
    {
        const std::vector<print::StatusLog> logs = {
            { print::Level::Info, "log one" },
            { print::Level::Info, "log two" },
            { print::Level::Warning, "log three" },
        };
        const auto three = print::renderStatus( sampleStats(), 80, logs, CliConfig::Symbols::Blocks, false, 3 );
        check( three.size() == 8, "logs 3: top + bar + 3 logs + 2 stats + bottom" );
        check( three[2].find( "log one" ) != std::string::npos && three[4].find( "log three" ) != std::string::npos,
               "logs 3 shows the oldest-to-newest window" );
        check( three[2].find( "Last Logs: " ) != std::string::npos &&
               three[3].find( "Last Logs: " ) == std::string::npos,
               "only the first log row carries the label" );

        const auto zero = print::renderStatus( sampleStats(), 80, logs, CliConfig::Symbols::Blocks, false, 0 );
        check( zero.size() == 5, "logs 0 hides the log area" );
    }

    // ---- layout helpers --------------------------------------------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Never;
        cfg.progress = CliConfig::Progress::Off;
        print::configure( cfg );

        check( print::fillLine( 10, '-' ) == std::string( 10, '-' ), "fillLine repeats the fill char" );
        check( print::fillLine( 0 ).empty(), "fillLine of zero is empty" );

        // centerString counts visible columns, ignoring ANSI.
        const std::string colored = "\033[91mAB\033[0m";
        const std::string centred = print::centerString( colored, 10, ' ', "AB" );
        check( print::displayWidth( centred ) == 10, "centerString: ANSI input still centres to width" );
        check( centred.find( colored ) != std::string::npos, "centerString: keeps the coloured input verbatim" );

        // unifyLength: three columns of L1/L2/L3 plus two separators.
        const std::string row = print::unifyLength( "a", "bb", "ccc", 5, 5, 5, "|" );
        check( print::displayWidth( row ) == 5 + 1 + 5 + 1 + 5, "unifyLength: row width = L1+sep+L2+sep+L3" );
        check( row.find( "bb" ) == 6, "unifyLength: second column starts after L1+sep" );
        check( row.find( "ccc" ) == 12, "unifyLength: third column starts after L1+sep+L2+sep" );

        // A wrapped description yields multiple rows, each keeping the widths.
        const std::string multi = print::unifyLength( "x", "", "one two three four", 3, 3, 8, "|" );
        check( multi.find( '\n' ) != std::string::npos, "unifyLength: wraps a long cell into rows" );
        check( print::displayWidth( multi.substr( 0, multi.find( '\n' ) ) ) == 3 + 1 + 3 + 1 + 8,
               "unifyLength: each wrapped row keeps the column widths" );

        // wrapText: wraps to width, keeps the indent on every line, honours newlines.
        const auto wrapped = print::wrapText( "one two three four five", 10, ">> " );
        check( wrapped.size() >= 2, "wrapText wraps a long paragraph" );
        bool indent_ok = true;
        for ( const auto& l : wrapped )
            if ( l.rfind( ">> ", 0 ) != 0 ) indent_ok = false;
        check( indent_ok, "wrapText prefixes every line with the indent" );
        const auto two = print::wrapText( "a\nb", 10 );
        check( two.size() == 2 && two[0] == "a" && two[1] == "b", "wrapText honours explicit newlines" );
    }

    // ---- colour state accessors ------------------------------------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Always;
        cfg.progress = CliConfig::Progress::Off;
        print::configure( cfg );
        check( print::colorEnabled(), "colorEnabled() reflects --cli color always" );

        cfg.color = CliConfig::Color::Never;
        print::configure( cfg );
        check( !print::colorEnabled(), "colorEnabled() reflects --cli color never" );
        check( print::width() >= 40, "width() is at least 40" );
    }

    // ---- presentation level + multi-line gutter --------------------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Never;
        cfg.progress = CliConfig::Progress::Off;
        print::configure( cfg );

        const std::string one = print::format( print::Level::Presentation, "hello" );
        check( one.find( "hello" ) != std::string::npos, "presentation keeps the message" );
        check( one.find( "  | " ) != std::string::npos, "presentation keeps the gutter" );
        check( !one.empty() && one[0] == ' ', "presentation sign is blank" );
        check( one.find( '\033' ) == std::string::npos, "presentation nocolor has no ANSI" );

        // Result shares Presentation's layout (blank sign + gutter) but is not
        // filtered by the loglevel.
        const std::string res = print::format( print::Level::Result, "result line" );
        check( res.find( "result line" ) != std::string::npos, "result keeps the message" );
        check( res.find( "  | " ) != std::string::npos, "result keeps the gutter" );
        check( !res.empty() && res[0] == ' ', "result sign is blank" );

        // Every line of a multi-line message carries the gutter.
        const std::string multi = print::format( print::Level::Info, "a\nb" );
        check( multi.find( "  | a" ) != std::string::npos && multi.find( "  | b" ) != std::string::npos,
               "multi-line prefixes every line with the gutter" );

        // Blank separator lines carry the gutter too, so a block's left rail is
        // continuous.
        const std::string gapped = print::format( print::Level::Presentation, "a\n\nb" );
        check( gapped.find( "   | \n" ) != std::string::npos, "blank lines keep the gutter" );

        check( print::prefixWidth() >= 5, "prefixWidth covers sign + separator" );
    }

    // ---- 3.11: mute suppresses Presentation, keeps Result ----------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Never;
        cfg.progress = CliConfig::Progress::Off;
        cfg.loglevel = CliConfig::LogLevel::Error; // --cli mute
        print::configure( cfg );

        std::ostringstream captured;
        std::streambuf* prev_out = std::cout.rdbuf( captured.rdbuf() );
        std::streambuf* prev_err = std::cerr.rdbuf( captured.rdbuf() );
        print::print( "banner line" );
        print::result( "final result" );
        print::info( "info line" );
        print::warn( "warning line" );
        print::error( "error line" );
        std::cout.rdbuf( prev_out );
        std::cerr.rdbuf( prev_err );

        check( captured.str().find( "banner line" ) == std::string::npos,
               "mute suppresses presentation (banner/device report)" );
        check( captured.str().find( "final result" ) != std::string::npos,
               "mute keeps the final result section" );
        check( captured.str().find( "info line" ) == std::string::npos, "mute suppresses info" );
        check( captured.str().find( "error line" ) != std::string::npos, "mute keeps errors" );

        // Presentation ranks as Info, so the default loglevel still shows it.
        cfg.loglevel = CliConfig::LogLevel::Info;
        print::configure( cfg );
        std::ostringstream shown;
        prev_out = std::cout.rdbuf( shown.rdbuf() );
        print::print( "banner line" );
        std::cout.rdbuf( prev_out );
        check( shown.str().find( "banner line" ) != std::string::npos,
               "default loglevel keeps presentation output" );
    }

    // ---- trace level + quiet scope ---------------------------------------
    {
        CliConfig cfg;
        cfg.color    = CliConfig::Color::Never;
        cfg.progress = CliConfig::Progress::Off;
        print::configure( cfg );

        const std::string tr = print::format( print::Level::Trace, "trace line" );
        check( tr.find( "trace line" ) != std::string::npos, "trace keeps the message" );
        check( tr.find( "  | " ) != std::string::npos, "trace keeps the gutter" );

        check( !print::quietActive(), "quiet scope is inactive by default" );
        {
            print::QuietScope q;
            check( print::quietActive(), "quiet scope is active inside the scope" );
        }
        check( !print::quietActive(), "quiet scope is inactive after leaving the scope" );
    }

    std::cout << ( failures == 0 ? "ALL PASS" : "FAILURES" ) << ": " << failures << "\n";
    return failures == 0 ? 0 : 1;
}
