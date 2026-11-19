/**
 * @file print_text.cpp
 * @brief Column-aware string utilities: display width, truncation, padding, wrapping and centring.
 * Escape sequences count as zero columns and UTF-8 codepoints as one.
 */

#include "misc/print.hpp"

#include <algorithm>
#include <sstream>

#include "misc/detail/print_internal.hpp"
#include "misc/escape_sequences.hpp"

namespace PHOENIX::print {

namespace detail {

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

std::string padToWidth( const std::string& s, int cols ) {
    std::string t = truncateToWidth( s, cols );
    const int w = (int)displayWidth( t );
    if ( w < cols ) t += std::string( (size_t)( cols - w ), ' ' );
    return t;
}

}

using namespace detail;

namespace {

/**
 * @brief Right-pads with @p fill to @p cols visible columns; never truncates.
 * @param[in] s [const std::string&] Text to pad.
 * @param[in] cols [int] Target number of visible columns.
 * @param[in] fill [char] Padding character.
 * @return [std::string] @p s followed by fill characters, or @p s unchanged when already wide enough.
 */
std::string padVisible( const std::string& s, int cols, char fill ) {
    const int w = (int)displayWidth( s );
    if ( w >= cols ) return s;
    return s + std::string( (size_t)( cols - w ), fill );
}

/**
 * @brief Wraps on whitespace and right-pads every line to exactly @p maxLen columns.
 * @param[in] text [const std::string&] Text to wrap; whitespace runs collapse to single spaces.
 * @param[in] maxLen [int] Column count every returned line is padded to.
 * @return [std::vector<std::string>] The padded lines; empty when @p maxLen is not positive.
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

}
