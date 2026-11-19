/**
 * @file csv.cpp
 * @brief CSV writing and export-path helpers shared with the GUI writers.
 */

#include "analysis/csv.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Removes an ImGui "##id" suffix from a label.
 * Must stay byte-identical to Gui::stripImGuiId.
 * @param[in] s [const std::string&] Label that may carry an "##id" suffix.
 * @return [std::string] The label up to the first "##", or the whole label when there is none.
 */
std::string stripImGuiId( const std::string& s ) {
    const auto hash = s.find( "##" );
    if ( hash == std::string::npos ) return s;
    return s.substr( 0, hash );
}

}

std::string sanitiseFileComponent( const std::string& s ) {
    std::string out = stripImGuiId( s );
    for ( char& c : out ) {
        const bool ok = ( c >= 'a' && c <= 'z' ) || ( c >= 'A' && c <= 'Z' ) ||
                        ( c >= '0' && c <= '9' ) || c == '+' || c == '.' || c == '_' || c == '-';
        if ( !ok ) c = '_';
    }
    return out;
}

std::string uniqueExportPath( const std::string& dir, const std::string& fname ) {
    const auto dot  = fname.rfind( '.' );
    const auto stem = fname.substr( 0, dot );
    const auto ext  = ( dot == std::string::npos ) ? std::string() : fname.substr( dot );
    std::string candidate = dir + "/" + fname;
    for ( int i = 2; std::filesystem::exists( candidate ); ++i )
        candidate = dir + "/" + stem + "_" + std::to_string( i ) + ext;
    return candidate;
}

namespace {

/**
 * @brief Quotes a field for CSV output when it contains a delimiter, quote or line break.
 * @param[in] s [const std::string&] Raw field text.
 * @return [std::string] The field unchanged, or wrapped in double quotes with embedded quotes doubled.
 */
std::string csvField( const std::string& s ) {
    const bool quote = s.find_first_of( ",\"\n\r" ) != std::string::npos;
    if ( !quote ) return s;
    std::string out;
    out.reserve( s.size() + 2 );
    out += '"';
    for ( char c : s ) {
        if ( c == '"' ) out += '"';
        out += c;
    }
    out += '"';
    return out;
}

}

bool writeCsvFile( const std::string& path,
                   const std::vector<std::string>& header,
                   const std::vector<std::vector<std::string>>& rows ) {
    std::ofstream f( path, std::ios::out );
    if ( !f.is_open() ) return false;

    auto writeRow = [&]( const std::vector<std::string>& cells ) {
        for ( size_t k = 0; k < cells.size(); ++k ) {
            if ( k ) f << ',';
            f << csvField( cells[k] );
        }
        f << '\n';
    };
    if ( !header.empty() ) writeRow( header );
    for ( const auto& row : rows ) writeRow( row );

    return f.good();
}

}
