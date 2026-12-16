/**
 * @file source_lines.hpp
 * @brief Line splitter that keeps each line's byte extent in the source text.
 * Shared by the DSL kernel-metadata parser and the `.system` parser, both of which slice
 * a verbatim body out of the original text after the last metadata line.
 */

#pragma once
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::Str {

/**
 * @brief One physical source line with its position in the source text.
 */
struct Line {
    std::string text; ///< Line content without the line terminator.
    std::size_t offset = 0; ///< Byte offset of the line start in the source text.
    std::size_t raw_len = 0; ///< Byte length of the line, excluding the trailing '\n'.
};

/**
 * @brief Splits the source into lines, recording each line's byte offset.
 * A trailing '\r' is removed from `Line::text` but still counted in `Line::raw_len`.
 * @param[in] text [const std::string&] Whole source text.
 * @return [std::vector<Line>] One entry per line, including a final empty line after a trailing newline.
 */
inline std::vector<Line> splitLines( const std::string& text ) {
    std::vector<Line> out;
    std::size_t start = 0;
    while ( start <= text.size() ) {
        const std::size_t nl = text.find( '\n', start );
        Line l;
        l.offset = start;
        if ( nl == std::string::npos ) {
            l.text    = text.substr( start );
            l.raw_len = l.text.size();
            start     = text.size() + 1;
        } else {
            l.text    = text.substr( start, nl - start );
            l.raw_len = l.text.size();
            start     = nl + 1;
        }
        if ( !l.text.empty() && l.text.back() == '\r' ) l.text.pop_back();
        out.push_back( std::move( l ) );
    }
    return out;
}

}
