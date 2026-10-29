#include <sstream>
#include <string>
#include <vector>
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <cctype>
#include <stdexcept>
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"

int PHOENIX::CLIO::findInArgv( const std::string& toFind, int argc, char** argv, int start ) {
    for ( int i = start; i < argc; i++ ) {
        std::string current = std::string( argv[i] );
        if ( current.compare( toFind ) == 0 )
            return i;
    }
    return -1;
}

int PHOENIX::CLIO::findInArgv( const std::vector<std::string>& toFind, int argc, char** argv, int start, const std::string& prefix ) {
    for ( int i = start; i < argc; i++ ) {
        std::string current = std::string( argv[i] );
        for ( auto& tf : toFind )
            if ( current.compare( prefix + tf ) == 0 )
                return i;
    }
    return -1;
}

int PHOENIX::CLIO::findInArgvLast( const std::string& toFind, int argc, char** argv ) {
    for ( int i = argc - 1; i >= 0; --i ) {
        if ( argv[i] && toFind.compare( argv[i] ) == 0 ) return i;
    }
    return -1;
}

int PHOENIX::CLIO::findInArgvLast( const std::vector<std::string>& toFind, int argc, char** argv, const std::string& prefix ) {
    for ( int i = argc - 1; i >= 0; --i ) {
        if ( !argv[i] ) continue;
        const std::string current = argv[i];
        for ( auto& tf : toFind )
            if ( current.compare( prefix + tf ) == 0 ) return i;
    }
    return -1;
}

std::string PHOENIX::CLIO::quoteArg( const std::string& value ) {
    // A backslash alone does not force quoting (Windows paths stay terse), but
    // it must be escaped once the token is quoted so the tokenizer cannot treat
    // `\"` as a closing quote or a trailing `\` as an escape of the delimiter.
    bool need_quotes = value.empty();
    for ( const char c : value ) {
        if ( c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '"' || c == '\'' || c == '#' ) {
            need_quotes = true;
            break;
        }
    }
    if ( !need_quotes ) return value;
    std::string out;
    out.reserve( value.size() + 2 );
    out.push_back( '"' );
    for ( std::size_t i = 0; i < value.size(); ++i ) {
        const char c = value[i];
        if ( c == '"' ) {
            out += "\\\"";
        } else if ( c == '\\' ) {
            const bool last = ( i + 1 == value.size() );
            const char next = last ? '\0' : value[i + 1];
            if ( last || next == '"' || next == '\\' ) out.push_back( '\\' );
            out.push_back( '\\' );
        } else {
            out.push_back( c );
        }
    }
    out.push_back( '"' );
    return out;
}

std::vector<std::string> PHOENIX::CLIO::tokenizeConfigLine( const std::string& line ) {
    std::vector<std::string> out;
    std::string              cur;
    bool                     in_quote = false;
    bool                     has      = false;
    for ( std::size_t i = 0; i < line.size(); ++i ) {
        const char c = line[i];
        if ( in_quote ) {
            if ( c == '\\' && i + 1 < line.size() ) {
                const char n = line[++i];
                if ( n == '"' || n == '\\' ) {
                    cur.push_back( n );
                } else {
                    cur.push_back( '\\' );
                    cur.push_back( n );
                }
            } else if ( c == '"' ) {
                in_quote = false;
            } else {
                cur.push_back( c );
            }
            has = true;
        } else if ( c == '#' ) {
            break; // comment to end of line
        } else if ( c == '"' ) {
            in_quote = true;
            has      = true;
        } else if ( c == ' ' || c == '\t' || c == '\r' || c == '\n' ) {
            if ( has ) {
                out.push_back( cur );
                cur.clear();
                has = false;
            }
        } else {
            cur.push_back( c );
            has = true;
        }
    }
    if ( has ) out.push_back( cur );
    return out;
}

std::vector<std::string> PHOENIX::CLIO::tokenizeRunstring( const std::string& text ) {
    std::vector<std::string> tokens;
    std::istringstream       lines( text );
    std::string              line;
    while ( std::getline( lines, line ) ) {
        for ( auto& t : tokenizeConfigLine( line ) ) tokens.push_back( std::move( t ) );
        tokens.push_back( " " );
    }
    return tokens;
}

bool PHOENIX::CLIO::globMatch( const std::string& pattern, const std::string& text ) {
    const auto lower = []( char c ) { return ( c >= 'A' && c <= 'Z' ) ? char( c - 'A' + 'a' ) : c; };
    size_t p = 0, t = 0, star = std::string::npos, mark = 0;
    while ( t < text.size() ) {
        if ( p < pattern.size() && ( pattern[p] == '?' || lower( pattern[p] ) == lower( text[t] ) ) ) {
            p++;
            t++;
        } else if ( p < pattern.size() && pattern[p] == '*' ) {
            star = p++;
            mark = t;
        } else if ( star != std::string::npos ) {
            // Backtrack to the last '*' and let it swallow one more character.
            p = star + 1;
            t = ++mark;
        } else {
            return false;
        }
    }
    while ( p < pattern.size() && pattern[p] == '*' ) p++;
    return p == pattern.size();
}

namespace {
/** @brief True when @p s is a negative quantity ("-4", "-4.0ps", "-.5e2mum^2"). */
bool isSignedNumber( const std::string& s ) {
    if ( s.size() < 2 || s[0] != '-' ) return false;
    const char* begin = s.c_str();
    char*       end   = nullptr;
    std::strtod( begin, &end );
    if ( end == begin ) return false;
    // A unit suffix may follow the number ("-4ps", "-0.1mum^2").
    for ( const char* p = end; *p; ++p )
        if ( !( std::isalpha( (unsigned char)*p ) || *p == '^' || std::isdigit( (unsigned char)*p ) ) ) return false;
    return true;
}
} // namespace

int PHOENIX::CLIO::keywordBlockEnd( int argc, char** argv, int begin ) {
    int i = begin;
    // A dash-prefixed token is the next flag UNLESS it is a complete number: a
    // signed value such as `center -4 -2`, `threshold -0.1` or
    // `--benchmark from -5` must stay inside the block. A bare "-" is also a
    // value (stdin). Without this rule a negative value silently truncates the
    // block and drops every keyword that follows it.
    const auto is_flag = []( const char* t ) {
        const std::string s( t ? t : "" );
        if ( s.empty() || s[0] != '-' ) return false;
        if ( s == "-" ) return false;
        return !isSignedNumber( s );
    };
    while ( i < argc && !is_flag( argv[i] ) ) i++;
    return i;
}

namespace {
// "keyword" or "prefix.keyword", for the getNextInput log line.
std::string keywordLogName( const std::string& prefix, const std::string& keyword ) {
    return prefix.empty() ? keyword : prefix + "." + keyword;
}
} // namespace

bool PHOENIX::CLIO::matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, PHOENIX::Type::real& out, const std::string& log_prefix ) {
    if ( index >= argc || std::string( argv[index] ) != keyword || index + 1 >= argc )
        return false;
    int value_index = index + 1;
    out = getNextInput( argv, argc, keywordLogName( log_prefix, keyword ), value_index );
    index = value_index;
    return true;
}

bool PHOENIX::CLIO::matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, int& out, const std::string& log_prefix ) {
    PHOENIX::Type::real value = 0;
    if ( !matchKeyword( argv, argc, index, keyword, value, log_prefix ) )
        return false;
    out = (int)value;
    return true;
}

bool PHOENIX::CLIO::matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, std::string& out, const std::string& log_prefix ) {
    if ( index >= argc || std::string( argv[index] ) != keyword || index + 1 >= argc )
        return false;
    int value_index = index + 1;
    out = getNextStringInput( argv, argc, keywordLogName( log_prefix, keyword ), value_index );
    index = value_index;
    return true;
}

bool PHOENIX::CLIO::matchKeyword( char** argv, const int argc, int& index, const std::string& keyword, bool& out ) {
    if ( index >= argc || std::string( argv[index] ) != keyword )
        return false;
    out = true;
    index++;
    return true;
}

PHOENIX::Type::real PHOENIX::CLIO::getNextInput( char** argv, const int argc, const std::string name, int& index ) {
    if ( index >= argc )
        return 0.0;
    PHOENIX::print::debug( "Read input '" + name + "' as '" + std::string( argv[index] ) + "'", PHOENIX::print::Style::Secondary );
    PHOENIX::Type::real result = 0.0;
    try {
        result = std::stod( argv[index++] );
    } catch ( const std::invalid_argument& e ) {
        PHOENIX::print::error( "Error: Invalid argument for '" + name + "'", PHOENIX::print::Style::ColorText );
        PHOENIX::print::error( "Error: parsing variable '" + name + "' as '" + std::string( argv[index] ) + "' cannot be converted to a numerical value! Exitting!", PHOENIX::print::Style::ColorText );
        exit( EXIT_FAILURE );
    }
    return result;
}

std::string PHOENIX::CLIO::getNextStringInput( char** argv, const int argc, const std::string name, int& index ) {
    if ( index >= argc )
        return "";
    PHOENIX::print::debug( "Read input " + name + " as " + std::string( argv[index] ), PHOENIX::print::Style::Secondary );
    try {
        return std::string( argv[index++] );
    } catch ( const std::invalid_argument& e ) {
        PHOENIX::print::error( "Error: Invalid argument for " + name, PHOENIX::print::Style::ColorText );
        PHOENIX::print::error( "Error: parsing variable '" + name + "' as '" + std::string( argv[index] ) + "'. Maybe you missed some arguments? Exitting!", PHOENIX::print::Style::ColorText );
        exit( EXIT_FAILURE );
    }
}

