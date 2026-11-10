/**
 * @file parser.cpp
 * @brief Hand-written parser for the DSL kernel metadata block.
 */

#include "dsl/parser.hpp"

#include <algorithm>
#include <cctype>
#include <map>
#include <stdexcept>
#include <cstddef>

namespace PHOENIX::DSL {

namespace {

/**
 * @brief One source line plus its raw extent, used to slice the verbatim body.
 */
struct Line {
    std::string text; ///< TODO
    std::size_t offset = 0; ///< TODO
    std::size_t raw_len = 0; ///< length in the original text, excluding the newline
};

/**
 * @brief Copy of @p s without leading or trailing whitespace.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string trim( std::string s ) {
    auto not_space = []( unsigned char c ) { return !std::isspace( c ); };
    s.erase( s.begin(), std::find_if( s.begin(), s.end(), not_space ) );
    s.erase( std::find_if( s.rbegin(), s.rend(), not_space ).base(), s.end() );
    return s;
}

/**
 * @brief Splits @p text into lines, stripping any carriage return.
 * @param[in] text [const std::string&] TODO
 * @return [std::vector<Line>] TODO
 */
std::vector<Line> splitLines( const std::string& text ) {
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

/**
 * @brief True for a blank line, a directive or a `//` comment.
 * @param[in] line [const std::string&] TODO
 * @return [bool] TODO
 */
bool isCommentOrBlank( const std::string& line ) {
    const std::string t = trim( line );
    return t.empty() || t[0] == '#' || t.rfind( "//", 0 ) == 0;
}

/**
 * @brief True when @p s is a valid C identifier.
 * @param[in] s [const std::string&] TODO
 * @return [bool] TODO
 */
bool isIdentifier( const std::string& s ) {
    if ( s.empty() ) return false;
    if ( !( std::isalpha( static_cast<unsigned char>( s[0] ) ) || s[0] == '_' ) ) return false;
    for ( char c : s )
        if ( !( std::isalnum( static_cast<unsigned char>( c ) ) || c == '_' ) ) return false;
    return true;
}

/**
 * @brief True for a name the skeleton or emitters own; users may not shadow them.
 * @param[in] s [const std::string&] TODO
 * @return [bool] TODO
 */
bool isReserved( const std::string& s ) {
    return s == "arguments" || s == "i" || s == "row_stride" || s == "stage_stride" ||
           s == "local_tid" || s == "group_id" ||
           s == "tid" || s == "complex" || s == "Arguments";
}

/**
 * @brief Recognises a `-- Section --` marker and returns its lower-cased name.
 * @param[in] line [const std::string&] TODO
 * @param[in,out] section_out [std::string&] TODO
 * @return [bool] TODO
 */
bool isSectionMarker( const std::string& line, std::string& section_out ) {
    const std::string t = trim( line );
    if ( t.size() < 4 || t.rfind( "--", 0 ) != 0 || t.substr( t.size() - 2 ) != "--" ) return false;
    section_out = trim( t.substr( 2, t.size() - 4 ) );
    for ( char& c : section_out ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
    return true;
}

/**
 * @brief TODO
 */
enum class Section { None, Input, Output, Shared };

/**
 * @brief Parses one `name : type | type ... [& matrix[ * ]]` declaration line.
 * An alias is substituted after the `& matrix` suffix has been stripped and before the
 * type list is split, so the family-homogeneity and highest-first checks see the
 * resolved types and every other rule applies unchanged. Aliases never nest.
 * @param[in] line [const std::string&] TODO
 * @param[in] line_no [int] TODO
 * @param[in] source_name [const std::string&] TODO
 * @param[in] in_output_section [bool] Gates scalar declarations, which are input-only.
 * @param[in] aliases [const std::map<std::string, std::string>*] Optional alias table; a type position of `$NAME` is expanded from it.
 * @param[in,out] name_out [std::string&] TODO
 * @param[in,out] types_out [std::vector<VectorType>&] TODO
 * @param[in,out] matrix_out [bool&] TODO
 * @param[in,out] pointer_array_out [bool&] TODO
 * @throws std::runtime_error TODO
 */
void parseDeclaration( const std::string& line, int line_no, const std::string& source_name,
                       bool in_output_section, const std::map<std::string, std::string>* aliases,
                       std::string& name_out,
                       std::vector<VectorType>& types_out, bool& matrix_out, bool& pointer_array_out ) {
    const std::string t = trim( line );
    const std::size_t colon = t.find( ':' );
    if ( colon == std::string::npos )
        throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": expected 'name : type [...]'" );
    const std::string name = trim( t.substr( 0, colon ) );
    std::string rhs = trim( t.substr( colon + 1 ) );

    if ( !isIdentifier( name ) )
        throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": invalid name '" + name + "'" );
    if ( isReserved( name ) )
        throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": '" + name + "' is a reserved name" );

    bool is_matrix = false;
    bool pointer_array = false;
    const std::string matrix_suffix = "& matrix";
    const std::string ptr_suffix = "& matrix*";
    if ( rhs.size() >= ptr_suffix.size() && rhs.substr( rhs.size() - ptr_suffix.size() ) == ptr_suffix ) {
        is_matrix = true;
        pointer_array = true;
        rhs = trim( rhs.substr( 0, rhs.size() - ptr_suffix.size() ) );
    } else if ( rhs.size() >= matrix_suffix.size() && rhs.substr( rhs.size() - matrix_suffix.size() ) == matrix_suffix ) {
        is_matrix = true;
        rhs = trim( rhs.substr( 0, rhs.size() - matrix_suffix.size() ) );
    }
    if ( rhs.find( '&' ) != std::string::npos )
        throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": '& matrix' must be the trailing qualifier" );
    if ( rhs.empty() )
        throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": no datatype given for '" + name + "'" );

    if ( rhs[0] == '$' ) {
        const std::string* expansion = nullptr;
        if ( aliases ) {
            const auto it = aliases->find( rhs );
            if ( it != aliases->end() ) expansion = &it->second;
        }
        if ( !expansion )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": unknown type alias '" + rhs + "' for '" + name + "' (not supplied in EmitConfig::type_aliases)" );
        rhs = trim( *expansion );
        if ( rhs.empty() )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": type alias for '" + name + "' expands to nothing" );
        if ( rhs.find( '$' ) != std::string::npos )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": type alias for '" + name + "' expands to another alias (aliases do not nest)" );
        if ( rhs.find( '&' ) != std::string::npos )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": type alias for '" + name + "' may only expand to a type list" );
    }

    std::vector<VectorType> types;
    std::size_t pos = 0;
    while ( pos < rhs.size() ) {
        const std::size_t bar = rhs.find( '|', pos );
        const std::string tok = trim( bar == std::string::npos ? rhs.substr( pos ) : rhs.substr( pos, bar - pos ) );
        if ( tok.empty() )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": empty type in '" + rhs + "'" );
        VectorType vt{};
        if ( !vectorTypeFromString( tok, vt ) )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": unknown datatype '" + tok + "' (expected int32|int64|float16|float32|float64|complex32|complex64)" );
        types.push_back( vt );
        if ( bar == std::string::npos ) break;
        pos = bar + 1;
    }

    for ( std::size_t k = 1; k < types.size(); ++k )
        if ( !sameFamily( types[0], types[k] ) )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": '" + name + "' mixes datatype families" );
    for ( std::size_t k = 1; k < types.size(); ++k )
        if ( vectorRank( types[k - 1] ) < vectorRank( types[k] ) )
            throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": '" + name + "' must declare precisions highest first (e.g. 'float64 | float32')" );

    if ( !is_matrix && in_output_section )
        throw std::runtime_error( source_name + ":" + std::to_string( line_no ) + ": scalar params are input-only (use '& matrix' in -- Output --)" );

    name_out  = name;
    types_out = std::move( types );
    matrix_out = is_matrix;
    pointer_array_out = pointer_array;
}

}

DslSource parseDslSource( const std::string& text, const std::string& name,
                          const std::map<std::string, std::string>* aliases ) {
    DslSource out;
    const std::string src = name.empty() ? "<dsl>" : name;
    Section section = Section::None;

    enum class Kind { Scalar, Shared, MatrixIn, MatrixOut };
    std::map<std::string, Kind> seen;

    const std::vector<Line> lines = splitLines( text );
    for ( std::size_t li = 0; li < lines.size(); ++li ) {
        const Line& line = lines[li];
        const int line_no = static_cast<int>( li + 1 );
        if ( isCommentOrBlank( line.text ) ) continue;

        std::string sec;
        if ( isSectionMarker( line.text, sec ) ) {
            if ( sec == "kernel" ) {
                const std::size_t body_start = line.offset + line.raw_len + 1;
                out.body = body_start < text.size() ? text.substr( body_start ) : std::string();
                return out;
            }
            if ( sec == "input" ) section = Section::Input;
            else if ( sec == "output" ) section = Section::Output;
            else if ( sec == "shared" ) section = Section::Shared;
            else throw std::runtime_error( src + ":" + std::to_string( line_no ) + ": unknown section '-- " + sec + " --' (expected Input, Output, Shared or Kernel)" );
            continue;
        }

        if ( section == Section::None )
            throw std::runtime_error( src + ":" + std::to_string( line_no ) + ": declaration outside of a section" );

        if ( section == Section::Shared ) {
            std::string decl_name;
            std::vector<VectorType> types;
            bool is_matrix = false, pointer_array = false;
            parseDeclaration( line.text, line_no, src, false, aliases, decl_name, types, is_matrix, pointer_array );
            if ( is_matrix || pointer_array )
                throw std::runtime_error( src + ":" + std::to_string( line_no ) + ": -- Shared -- declarations are plain types (no '& matrix')" );
            if ( seen.count( decl_name ) ) {
                throw std::runtime_error( src + ":" + std::to_string( line_no ) + ": '" + decl_name + "' declared more than once" );
            }
            seen[decl_name] = Kind::Shared;
            out.shared.push_back( { decl_name, std::move( types ) } );
            continue;
        }

        std::string decl_name;
        std::vector<VectorType> types;
        bool is_matrix = false, pointer_array = false;
        parseDeclaration( line.text, line_no, src, section == Section::Output, aliases, decl_name, types, is_matrix, pointer_array );

        const auto report_dup = [&]() {
            throw std::runtime_error( src + ":" + std::to_string( line_no ) + ": '" + decl_name + "' declared more than once" );
        };

        if ( !is_matrix ) {
            if ( seen.count( decl_name ) ) report_dup();
            seen[decl_name] = Kind::Scalar;
            out.scalars.push_back( { decl_name, std::move( types ) } );
        } else if ( section == Section::Input ) {
            if ( seen.count( decl_name ) ) report_dup();
            seen[decl_name] = Kind::MatrixIn;
            out.inputs.push_back( { decl_name, std::move( types ), pointer_array } );
        } else {
            const auto it = seen.find( decl_name );
            if ( it != seen.end() ) {
                if ( it->second == Kind::MatrixOut ) report_dup();
                it->second = Kind::MatrixOut;
            } else {
                seen[decl_name] = Kind::MatrixOut;
            }
            out.outputs.push_back( { decl_name, std::move( types ), pointer_array } );
        }
    }

    throw std::runtime_error( src + ": missing '-- Kernel --' section" );
}

}
