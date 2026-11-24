#pragma once

/**
 * @file matrix_io.hpp
 * @brief The single host-side hub for PHOENIX's matrix file formats.
 *
 * Handles the three containers: `txt` (a header line plus real and imaginary blocks), `npy` (a
 * NumPy v1.0 array) and `ash` (byte-identical to npy under a distinct magic). Host-only, with
 * fp64 payloads; the device element type is converted at the boundary.
 */

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "misc/simple_binary.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::Output {

/**
 * @brief A matrix container format PHOENIX can write and read.
 */
enum class MatrixFormat { Txt, Npy, Ash };

/**
 * @brief Format for a file extension without the dot (case-insensitive). Unknown -> Txt.
 * @param[in] ext [const std::string&] File extension without the dot, in any case.
 * @return [MatrixFormat] The matching format; Txt for an unrecognised extension.
 */
inline MatrixFormat formatFromExtension( const std::string& ext ) {
    const std::string e = Str::toLower( ext );
    if ( e == "npy" ) return MatrixFormat::Npy;
    if ( e == "ash" ) return MatrixFormat::Ash;
    return MatrixFormat::Txt;
}

/**
 * @brief Format implied by a path's extension. Unknown -> Txt.
 * @param[in] path [const std::string&] File path; only the text after the last dot is examined.
 * @return [MatrixFormat] The format implied by the extension; Txt when there is none or it is unknown.
 */
inline MatrixFormat formatFromPath( const std::string& path ) {
    const std::size_t dot = path.find_last_of( '.' );
    if ( dot == std::string::npos ) return MatrixFormat::Txt;
    return formatFromExtension( path.substr( dot + 1 ) );
}

/**
 * @brief Extension (without the dot) for a format.
 * @param[in] f [MatrixFormat] Matrix format.
 * @return [const char*] Lower-case extension: "npy", "ash" or "txt".
 */
inline const char* extensionFor( MatrixFormat f ) {
    switch ( f ) {
        case MatrixFormat::Npy: return "npy";
        case MatrixFormat::Ash: return "ash";
        case MatrixFormat::Txt: return "txt";
    }
    return "txt";
}

/**
 * @brief Magic tail used by the binary containers ("NUMPY" / "PHOENIX").
 * @param[in] f [MatrixFormat] Matrix format.
 * @return [const char*] "PHOENIX" for Ash, otherwise "NUMPY".
 */
inline const char* magicFor( MatrixFormat f ) {
    return f == MatrixFormat::Ash ? "PHOENIX" : "NUMPY";
}

/**
 * @brief Parse a `--output type` token (short or long spelling).
 * @param[in] token [const std::string&] Token as given to `--output type`, in any case.
 * @param[in,out] out [MatrixFormat&] Receives the parsed format on success; unchanged otherwise.
 * @return [bool] false for an unknown token; `mat`/`matlab` is intentionally rejected.
 */
inline bool parseFormatToken( const std::string& token, MatrixFormat& out ) {
    const std::string t = Str::toLower( token );
    if ( t == "npy" || t == "numpy" ) { out = MatrixFormat::Npy; return true; }
    if ( t == "ash" || t == "phoenix" ) { out = MatrixFormat::Ash; return true; }
    if ( t == "txt" || t == "text" ) { out = MatrixFormat::Txt; return true; }
    return false;
}

/**
 * @brief A decoded row-major matrix (host fp64). Exactly one payload is used.
 */
struct MatrixData {
    bool                       complex = false;    ///< true -> cdata, else rdata.
    std::size_t                rows = 0, cols = 0; ///< shape (N_r rows x N_c cols).
    std::vector<Type::complex> cdata;              ///< complex payload when `complex`.
    std::vector<Type::real>    rdata;              ///< real payload when `!complex`.

    /**
     * @brief Number of stored elements.
     * @return [std::size_t] rows * cols.
     */
    std::size_t elements() const { return rows * cols; }
    /**
     * @brief True when the matrix has no elements.
     * @return [bool] True when rows * cols is 0.
     */
    bool empty() const { return elements() == 0; }
};

namespace detail {

/**
 * @brief Significant digits for a text dump; -1 means full round-trip precision.
 * @param[in] precision [int] Requested precision; -1 selects full round-trip precision.
 * @return [int] Significant digits to print.
 */
inline int textDigits( int precision ) {
    return precision != -1 ? precision : std::numeric_limits<Type::real>::max_digits10;
}

/**
 * @brief Append one value in `%g` form plus the column separator, straight into @p out.
 * @param[in,out] out [std::vector<char>&] Byte buffer the text is appended to.
 * @param[in] value [Type::real] Value to format.
 * @param[in] precision [int] Significant digits, or -1 for full round-trip precision.
 */
inline void appendTextReal( std::vector<char>& out, Type::real value, int precision ) {
    char      buf[64];
    const int n = std::snprintf( buf, sizeof( buf ), "%.*g", textDigits( precision ), static_cast<double>( value ) );
    if ( n > 0 ) out.insert( out.end(), buf, buf + std::min<int>( n, (int)sizeof( buf ) - 1 ) );
    out.push_back( ' ' );
}

/**
 * @brief Append the `# SIZE <cols> <rows>[ <header_text>] :: PHOENIX_ MATRIX` line.
 * @param[in,out] out [std::vector<char>&] Byte buffer the line is appended to.
 * @param[in] cols [std::size_t] Matrix column count.
 * @param[in] rows [std::size_t] Matrix row count.
 * @param[in] header_text [const std::string&] Optional geometry text inserted before the marker; empty for none.
 */
inline void appendTextHeader( std::vector<char>& out, std::size_t cols, std::size_t rows,
                              const std::string& header_text ) {
    const std::string header = "# SIZE " + std::to_string( cols ) + " " + std::to_string( rows )
                               + ( header_text.empty() ? std::string() : " " + header_text ) + " :: PHOENIX_ MATRIX\n";
    out.insert( out.end(), header.begin(), header.end() );
}

/**
 * @brief Bytes needed per value for the reserve() estimate (digits + sign + point + exponent + space).
 * @param[in] precision [int] Significant digits, or -1 for full round-trip precision.
 * @return [std::size_t] Reserve estimate in bytes for one formatted value.
 */
inline std::size_t textValueStride( int precision ) {
    return static_cast<std::size_t>( textDigits( precision ) + 8 );
}

}

template <typename GetReal>
/**
 * @brief Serialises a real matrix from a `get(i, j)` accessor, with no intermediate MatrixData.
 * @tparam GetReal Callable returning the real value at (row, column).
 * @param[in] rows [std::size_t] Number of rows.
 * @param[in] cols [std::size_t] Number of columns.
 * @param[in] precision [int] Significant digits per value, or -1 for full round-trip precision.
 * @param[in] header_text [const std::string&] Optional geometry text appended to the header line; empty for none.
 * @param[in] get [GetReal] Element accessor called as `get( i, j )` with row i and column j.
 * @return [std::vector<char>] The text file bytes: header line, then one line per row.
 */
inline std::vector<char> serializeTextMatrixReal( std::size_t rows, std::size_t cols, int precision,
                                                  const std::string& header_text, GetReal get ) {
    std::vector<char> out;
    out.reserve( 64 + header_text.size() + rows * cols * detail::textValueStride( precision ) + rows );
    detail::appendTextHeader( out, cols, rows, header_text );
    for ( std::size_t i = 0; i < rows; ++i ) {
        for ( std::size_t j = 0; j < cols; ++j ) detail::appendTextReal( out, get( i, j ), precision );
        out.push_back( '\n' );
    }
    return out;
}

template <typename GetComplex>
/**
 * @brief Serialises a complex matrix from a `get(i, j)` accessor: a real block, then an imaginary
 * one.
 * @tparam GetComplex Callable returning the complex value at (row, column) by value or const reference.
 * @param[in] rows [std::size_t] Number of rows.
 * @param[in] cols [std::size_t] Number of columns.
 * @param[in] precision [int] Significant digits per value, or -1 for full round-trip precision.
 * @param[in] header_text [const std::string&] Optional geometry text appended to the header line; empty for none.
 * @param[in] get [GetComplex] Element accessor called as `get( i, j )` with row i and column j.
 * @return [std::vector<char>] The text file bytes: header line, a real block, then an imaginary block.
 */
inline std::vector<char> serializeTextMatrixComplex( std::size_t rows, std::size_t cols, int precision,
                                                     const std::string& header_text, GetComplex get ) {
    std::vector<char> out;
    out.reserve( 64 + header_text.size() + rows * cols * detail::textValueStride( precision ) * 2 + rows * 2 );
    detail::appendTextHeader( out, cols, rows, header_text );
    for ( int block = 0; block < 2; ++block ) {
        for ( std::size_t i = 0; i < rows; ++i ) {
            for ( std::size_t j = 0; j < cols; ++j ) {
                const auto& v = get( i, j );
                detail::appendTextReal( out, block == 0 ? Math::real( v ) : Math::imag( v ), precision );
            }
            out.push_back( '\n' );
        }
    }
    return out;
}

/**
 * @brief Serialises @p m as the PHOENIX text form: a `# SIZE <cols> <rows>` header, a real block
 * and, when complex, an imaginary block.
 * @param[in] m [const MatrixData&] Matrix to serialise; its `complex` flag selects the blocks written.
 * @param[in] precision [int] Significant digits, or -1 for full precision.
 * @param[in] header_text [const std::string&] Optional geometry text appended to the header line; empty for none.
 * @return [std::vector<char>] The text file bytes.
 */
inline std::vector<char> serializeTextMatrix( const MatrixData& m, int precision, const std::string& header_text ) {
    if ( m.complex )
        return serializeTextMatrixComplex( m.rows, m.cols, precision, header_text,
                                           [&]( std::size_t i, std::size_t j ) -> const Type::complex& {
                                               return m.cdata[i * m.cols + j];
                                           } );
    return serializeTextMatrixReal( m.rows, m.cols, precision, header_text,
                                    [&]( std::size_t i, std::size_t j ) { return m.rdata[i * m.cols + j]; } );
}

/**
 * @brief Parses the text form; a headerless file is accepted as a single row.
 * @param[in] bytes [const std::vector<char>&] Text file contents.
 * @param[in,out] out [MatrixData&] Receives the decoded matrix; reset on entry.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True on success; false when the text is empty, has no values or is truncated.
 */
inline bool parseTextMatrix( const std::vector<char>& bytes, MatrixData& out, std::string& error ) {
    out = MatrixData{};
    std::istringstream in( std::string( bytes.begin(), bytes.end() ) );
    std::string        line;
    if ( !std::getline( in, line ) ) {
        error = "text matrix is empty";
        return false;
    }
    std::istringstream header( line );
    std::string        t0, t1;
    std::size_t        cols = 0, rows = 0;
    if ( !( header >> t0 >> t1 >> cols >> rows ) || cols == 0 || rows == 0 ) {
        in.clear();
        in.seekg( 0, std::ios::beg );
        std::vector<Type::real> values;
        Type::real              v;
        while ( in >> v ) values.push_back( v );
        if ( values.empty() ) {
            error = "text matrix has no values";
            return false;
        }
        out.rows    = 1;
        out.cols    = values.size();
        out.complex = false;
        out.rdata   = std::move( values );
        return true;
    }

    const std::size_t       n = cols * rows;
    std::vector<Type::real> values;
    values.reserve( n * 2 );
    Type::real v;
    while ( in >> v ) values.push_back( v );
    if ( values.size() < n ) {
        error = "text matrix is truncated";
        return false;
    }
    out.rows = rows;
    out.cols = cols;
    if ( values.size() >= n * 2 ) {
        out.complex = true;
        out.cdata.resize( n );
        for ( std::size_t i = 0; i < n; ++i )
            out.cdata[i] = Type::complex( values[i], values[n + i] );
    } else {
        out.complex = false;
        out.rdata.assign( values.begin(), values.begin() + n );
    }
    return true;
}

/**
 * @brief Serialise @p m in @p fmt. @p header_text is the optional txt geometry suffix.
 * @param[in] fmt [MatrixFormat] Container format.
 * @param[in] m [const MatrixData&] Matrix to serialise.
 * @param[in] precision [int] Significant digits per value, or -1 for full round-trip precision.
 * @param[in] header_text [const std::string&] Optional geometry text appended to the header line; empty for none.
 * @return [std::vector<char>] The file bytes in @p fmt; empty for an unrecognised format.
 */
inline std::vector<char> serializeMatrix( MatrixFormat fmt, const MatrixData& m, int precision,
                                          const std::string& header_text = {} ) {
    switch ( fmt ) {
        case MatrixFormat::Txt: return serializeTextMatrix( m, precision, header_text );
        case MatrixFormat::Npy:
        case MatrixFormat::Ash:
            return m.complex ? serialize_binary( m.cdata, m.rows, m.cols, magicFor( fmt ) )
                             : serialize_binary( m.rdata, m.rows, m.cols, magicFor( fmt ) );
    }
    return {};
}

/**
 * @brief Parses @p bytes in @p fmt. Both binary magics are accepted.
 * @param[in] fmt [MatrixFormat] Container format.
 * @param[in] bytes [const std::vector<char>&] File contents.
 * @param[in,out] out [MatrixData&] Receives the decoded matrix; reset on entry.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True on success; false when parsing fails or the shape is empty.
 */
inline bool parseMatrix( MatrixFormat fmt, const std::vector<char>& bytes, MatrixData& out, std::string& error ) {
    out = MatrixData{};
    if ( fmt == MatrixFormat::Txt ) return parseTextMatrix( bytes, out, error );

    NumPyArray arr;
    if ( !parse_numpy( bytes, arr, error, true ) ) return false;
    out.rows    = arr.rows();
    out.cols    = arr.cols();
    out.complex = arr.complex;
    out.cdata   = std::move( arr.complex_data );
    out.rdata   = std::move( arr.real_data );
    if ( out.empty() ) {
        error = "matrix file has an empty shape";
        return false;
    }
    return true;
}

/**
 * @brief Shape/complexity of a matrix, decoded from the header only.
 */
struct MatrixProbe {
    bool        complex = false; ///< True when the payload is complex.
    std::size_t rows = 0, cols = 0; ///< Matrix shape, rows by columns.
    bool        has_geometry = false; ///< True when a txt header carried LX, LY, DX, DY and TIME.
    double      Lx = 0, Ly = 0, dx = 0, dy = 0; ///< Physical extent and spacing from a txt header.
    double      t = 0;                          ///< Simulation time from a txt header.
};

/**
 * @brief Probes the shape and complexity of @p bytes without decoding the payload.
 * @param[in] fmt [MatrixFormat] Container format.
 * @param[in] bytes [const std::vector<char>&] File contents.
 * @param[in,out] out [MatrixProbe&] Receives the probed shape and complexity; reset on entry.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True on success; false when the header is missing, malformed or has an empty shape.
 * @note A txt matrix always reports complex=false: the flag is not needed to index a frame, and
 * loadFrame reconstructs a complex buffer regardless. A txt header that names LX, LY, DX, DY and TIME also fills the geometry fields.
 */
inline bool probeMatrixBytes( MatrixFormat fmt, const std::vector<char>& bytes, MatrixProbe& out, std::string& error ) {
    out = MatrixProbe{};
    if ( fmt == MatrixFormat::Txt ) {
        std::size_t start = 0;
        while ( start < bytes.size() && bytes[start] != '\n' ) start++;
        const std::string line( bytes.begin(), bytes.begin() + (std::ptrdiff_t)start );
        std::istringstream header( line );
        std::string        t0, t1;
        std::size_t        cols = 0, rows = 0;
        if ( !( header >> t0 >> t1 >> cols >> rows ) || cols == 0 || rows == 0 ) {
            error = "text matrix has no shaped header";
            return false;
        }
        out.rows = rows;
        out.cols = cols;
        unsigned found = 0;
        std::string key;
        double      value = 0.0;
        while ( header >> key >> value ) {
            if      ( key == "LX" )   { out.Lx = value; found |= 1u; }
            else if ( key == "LY" )   { out.Ly = value; found |= 2u; }
            else if ( key == "DX" )   { out.dx = value; found |= 4u; }
            else if ( key == "DY" )   { out.dy = value; found |= 8u; }
            else if ( key == "TIME" ) { out.t  = value; found |= 16u; }
        }
        out.has_geometry = found == 31u;
        return true;
    }

    NpyHeaderInfo h;
    if ( !parse_numpy_header( bytes, h, error, true ) ) return false;
    out.rows    = h.rows();
    out.cols    = h.cols();
    out.complex = h.isComplex();
    if ( out.rows == 0 || out.cols == 0 ) {
        error = "matrix header has an empty shape";
        return false;
    }
    return true;
}

/**
 * @brief Read a whole file into memory (binary). Fails on a missing/empty file.
 * @param[in] path [const std::string&] Path of the file to read.
 * @param[in,out] bytes [std::vector<char>&] Receives the file contents, resized to the file size.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True when the whole file was read; false when it cannot be opened, is empty or the read fails.
 */
inline bool readWholeFile( const std::string& path, std::vector<char>& bytes, std::string& error ) {
    std::ifstream in( path, std::ios::binary );
    if ( !in.is_open() ) {
        error = "unable to open '" + path + "'";
        return false;
    }
    in.seekg( 0, std::ios::end );
    const std::streamoff size = in.tellg();
    in.seekg( 0, std::ios::beg );
    if ( size <= 0 ) {
        error = "'" + path + "' is empty";
        return false;
    }
    bytes.resize( (std::size_t)size );
    in.read( bytes.data(), size );
    return (bool)in;
}

/**
 * @brief Writes @p bytes to @p path.
 * @param[in] path [const std::string&] Path of the file to write; truncated if it exists.
 * @param[in] fmt [MatrixFormat] Container format.
 * @param[in] bytes [const std::vector<char>&] File contents.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True when every byte was written; false when the file cannot be opened.
 * @note Binary formats open in binary mode: text mode on Windows would rewrite every 0x0A into
 * 0x0D 0x0A and corrupt the payload.
 */
inline bool writeWholeFile( const std::string& path, MatrixFormat fmt, const std::vector<char>& bytes, std::string& error ) {
    std::ios::openmode mode = std::ios::out | std::ios::trunc;
    if ( fmt != MatrixFormat::Txt ) mode |= std::ios::binary;
    std::ofstream out( path, mode );
    if ( !out.is_open() ) {
        error = "unable to open '" + path + "' for writing";
        return false;
    }
    out.write( bytes.data(), (std::streamsize)bytes.size() );
    return (bool)out;
}

/**
 * @brief Read and parse a matrix file, choosing the format from its extension.
 * @param[in] path [const std::string&] Path of the file; the extension selects the format.
 * @param[in,out] out [MatrixData&] Receives the decoded matrix.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True on success; false on a read or parse failure.
 */
inline bool readMatrixFile( const std::string& path, MatrixData& out, std::string& error ) {
    std::vector<char> bytes;
    if ( !readWholeFile( path, bytes, error ) ) return false;
    return parseMatrix( formatFromPath( path ), bytes, out, error );
}

/**
 * @brief Probes a matrix file's shape and complexity without reading its payload.
 * @param[in] path [const std::string&] Path of the file; the extension selects the format.
 * @param[in,out] out [MatrixProbe&] Receives the probed shape and complexity.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True on success; false on a read or header failure.
 * @note Only a 64 KB prefix is read, which holds either header, so scanning a large history
 * directory never loads the matrices.
 */
inline bool probeMatrixFile( const std::string& path, MatrixProbe& out, std::string& error ) {
    out = MatrixProbe{};
    std::ifstream in( path, std::ios::binary );
    if ( !in.is_open() ) {
        error = "unable to open '" + path + "'";
        return false;
    }
    constexpr std::size_t kPrefixBytes = 64 * 1024;
    std::vector<char>     bytes( kPrefixBytes );
    in.read( bytes.data(), (std::streamsize)kPrefixBytes );
    bytes.resize( (std::size_t)in.gcount() );
    if ( bytes.empty() ) {
        error = "'" + path + "' is empty";
        return false;
    }
    return probeMatrixBytes( formatFromPath( path ), bytes, out, error );
}

/**
 * @brief Serialise and write a matrix file in one call.
 * @param[in] path [const std::string&] Path of the file to write; the extension is not consulted.
 * @param[in] fmt [MatrixFormat] Container format.
 * @param[in] m [const MatrixData&] Matrix to serialise.
 * @param[in] precision [int] Significant digits per value, or -1 for full round-trip precision.
 * @param[in] header_text [const std::string&] Optional geometry text appended to the header line; empty for none.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @return [bool] True when serialising and writing succeeded.
 */
inline bool writeMatrixFile( const std::string& path, MatrixFormat fmt, const MatrixData& m, int precision,
                             const std::string& header_text, std::string& error ) {
    return writeWholeFile( path, fmt, serializeMatrix( fmt, m, precision, header_text ), error );
}

}
