/**
 * @file print_progress.cpp
 * @brief Progress reporting: the live status block, milestone/json/plain records and renderStatus().
 */

#include "misc/print.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>

#include "misc/detail/print_internal.hpp"
#include "misc/escape_sequences.hpp"

namespace PHOENIX::print {

using namespace detail;

namespace {

/**
 * @brief Formats a number with two decimals, switching to scientific outside 1e-3..1e5.
 * @param[in] v [double] Value to format.
 * @return [std::string] The formatted number.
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
 * @param[in] seconds [double] Remaining wall time in seconds.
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
 * @brief Filled and empty glyphs of the progress bar.
 */
struct BarSymbols {
    std::string filled; ///< Glyph for the completed part of the bar.
    std::string empty; ///< Glyph for the remaining part of the bar.
};

/**
 * @brief Resolves the bar glyphs for a symbol set.
 * @param[in] s [CliConfig::Symbols] Requested symbol set.
 * @param[in] color [bool] Whether the bar is drawn in colour.
 * @return [BarSymbols] The filled and empty glyphs.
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
    std::string tl, tr, bl, br, h, v; ///< Top-left, top-right, bottom-left and bottom-right corners, horizontal and vertical edges.
};

/**
 * @brief Resolves the frame glyphs, ASCII when extended symbols are compiled out.
 * @return [BorderChars] The frame glyph set.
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
 * @brief Redraws the status block after erasing the previous one.
 * @param[in,out] c [Controller&] Controller supplying width, colour, symbols and the recent-log buffer.
 * @param[in] stats [const Stats&] Run state shown in the block.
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
 * @brief One-line milestone rendering of the run state.
 * @param[in] s [const Stats&] Run state to render.
 * @return [std::string] The rendered line, without a trailing newline.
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
 * @param[in] s [const Stats&] Run state to render.
 * @return [std::string] The rendered line, without a trailing newline.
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
 * @param[in] s [const Stats&] Run state to render.
 * @return [std::string] The rendered line, without a trailing newline.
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

namespace detail {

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
