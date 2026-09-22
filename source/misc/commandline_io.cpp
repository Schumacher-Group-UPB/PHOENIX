#include <sstream>
#include <string>
#include <vector>
#include <iostream>
#include <iomanip>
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

int PHOENIX::CLIO::keywordBlockEnd( int argc, char** argv, int begin ) {
    int i = begin;
    // A bare "-" is a value (e.g. stdin), not the start of the next flag.
    while ( i < argc && !( argv[i][0] == '-' && std::string( argv[i] ) != "-" ) ) i++;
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

