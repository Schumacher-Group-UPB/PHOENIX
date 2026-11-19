/**
 * @file parser_text.cpp
 * @brief Lexical and text helpers of the `.system` parser: splitters, comment stripping, section markers and body scanning.
 */

#include "system/definition/detail/parser_internal.hpp"

#include "misc/string_util.hpp"

#include <cctype>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::System::detail {

bool iequals( const std::string& a, const std::string& b ) {
    if ( a.size() != b.size() ) return false;
    for ( std::size_t i = 0; i < a.size(); ++i )
        if ( std::tolower( static_cast<unsigned char>( a[i] ) ) != std::tolower( static_cast<unsigned char>( b[i] ) ) )
            return false;
    return true;
}

std::vector<std::string> splitChar( const std::string& s, char delim ) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while ( start <= s.size() ) {
        const std::size_t d = s.find( delim, start );
        if ( d == std::string::npos ) {
            out.push_back( s.substr( start ) );
            break;
        }
        out.push_back( s.substr( start, d - start ) );
        start = d + 1;
    }
    return out;
}

std::vector<std::string> splitWhitespace( const std::string& s ) {
    std::vector<std::string> out;
    std::istringstream iss( s );
    std::string tok;
    while ( iss >> tok ) out.push_back( tok );
    return out;
}

std::string collapseWhitespace( const std::string& s ) {
    std::string out;
    bool pending = false;
    for ( char c : s ) {
        if ( std::isspace( static_cast<unsigned char>( c ) ) ) {
            pending = !out.empty();
        } else {
            if ( pending ) out.push_back( ' ' );
            pending = false;
            out.push_back( c );
        }
    }
    return out;
}

bool isReservedName( const std::string& s ) {
    return s == "arguments" || s == "i" || s == "row_stride" || s == "stage_stride"
        || s == "local_tid" || s == "group_id" || s == "tid" || s == "complex"
        || s == "Arguments" || s == "in" || s == "out" || s == "matrix"
        || s == "state" || s == "input" || s == "output" || s == "auxiliary";
}

std::vector<Line> splitLines( const std::string& text ) {
    std::vector<Line> out;
    std::size_t start = 0;
    while ( start <= text.size() ) {
        const std::size_t nl = text.find( '\n', start );
        Line l;
        l.offset = start;
        if ( nl == std::string::npos ) {
            l.text = text.substr( start );
            l.raw_len = l.text.size();
            start = text.size() + 1;
        } else {
            l.text = text.substr( start, nl - start );
            l.raw_len = l.text.size();
            start = nl + 1;
        }
        if ( !l.text.empty() && l.text.back() == '\r' ) l.text.pop_back();
        out.push_back( std::move( l ) );
    }
    return out;
}

std::string stripTrailingComment( const std::string& s ) {
    char quote = 0;
    for ( std::size_t i = 0; i < s.size(); ++i ) {
        const char c = s[i];
        if ( quote ) {
            if ( c == '\\' && i + 1 < s.size() ) { ++i; continue; }
            if ( c == quote ) quote = 0;
            continue;
        }
        if ( c == '"' || c == '\'' ) quote = c;
        else if ( c == '/' && i + 1 < s.size() && s[i + 1] == '/' ) return s.substr( 0, i );
    }
    return s;
}

std::vector<std::string> splitTopLevel( const std::string& s, char delim ) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    char quote = 0;
    for ( std::size_t i = 0; i < s.size(); ++i ) {
        const char c = s[i];
        if ( quote ) {
            cur.push_back( c );
            if ( c == '\\' && i + 1 < s.size() ) { cur.push_back( s[++i] ); continue; }
            if ( c == quote ) quote = 0;
            continue;
        }
        if ( c == '"' || c == '\'' ) quote = c;
        else if ( c == '(' || c == '[' || c == '{' ) ++depth;
        else if ( ( c == ')' || c == ']' || c == '}' ) && depth > 0 ) --depth;
        else if ( c == delim && depth == 0 ) {
            out.push_back( std::move( cur ) );
            cur.clear();
            continue;
        }
        cur.push_back( c );
    }
    out.push_back( std::move( cur ) );
    return out;
}

bool isSectionMarker( const std::string& line, std::string& name_out ) {
    const std::string t = Str::trim( line );
    if ( t.size() < 4 || t.rfind( "--", 0 ) != 0 || t.substr( t.size() - 2 ) != "--" ) return false;
    name_out = Str::toLower( collapseWhitespace( Str::trim( t.substr( 2, t.size() - 4 ) ) ) );
    return true;
}

void scanBody( const std::string& body, int start_line,
               std::vector<BindingDecl>& inputs, std::vector<BindingDecl>& outputs,
               std::vector<std::string>& identifiers ) {
    const std::size_t n = body.size();
    std::size_t i = 0;
    int line = start_line;
    while ( i < n ) {
        const char c = body[i];
        if ( c == '\n' ) { ++line; ++i; continue; }
        if ( c == '/' && i + 1 < n && body[i + 1] == '/' ) {
            while ( i < n && body[i] != '\n' ) ++i;
            continue;
        }
        if ( c == '/' && i + 1 < n && body[i + 1] == '*' ) {
            i += 2;
            while ( i + 1 < n && !( body[i] == '*' && body[i + 1] == '/' ) ) {
                if ( body[i] == '\n' ) ++line;
                ++i;
            }
            i = ( i + 1 < n ) ? i + 2 : n;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const char quote = c;
            ++i;
            while ( i < n && body[i] != quote ) {
                if ( body[i] == '\\' && i + 1 < n ) { i += 2; continue; }
                if ( body[i] == '\n' ) ++line;
                ++i;
            }
            if ( i < n ) ++i;
            continue;
        }
        if ( Str::isIdentStart( c ) ) {
            std::size_t j = i + 1;
            while ( j < n && Str::isIdentChar( body[j] ) ) ++j;
            const std::string id = body.substr( i, j - i );
            if ( id == "in" || id == "out" ) {
                std::size_t k = j;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) {
                    if ( body[k] == '\n' ) ++line;
                    ++k;
                }
                if ( k < n && body[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) {
                        if ( body[k] == '\n' ) ++line;
                        ++k;
                    }
                    std::size_t m = k;
                    while ( m < n && Str::isIdentChar( body[m] ) ) ++m;
                    const std::string target = body.substr( k, m - k );
                    while ( m < n && std::isspace( static_cast<unsigned char>( body[m] ) ) ) {
                        if ( body[m] == '\n' ) ++line;
                        ++m;
                    }
                    if ( !target.empty() && m < n && body[m] == ')' ) {
                        BindingDecl b;
                        b.name = target;
                        b.is_output = ( id == "out" );
                        b.accessor = true;
                        b.line = line;
                        if ( b.is_output ) outputs.push_back( std::move( b ) );
                        else inputs.push_back( std::move( b ) );
                        i = m + 1;
                        continue;
                    }
                }
            }
            identifiers.push_back( id );
            i = j;
            continue;
        }
        ++i;
    }
}

}
