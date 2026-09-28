#pragma once

/**
 * @file matrix_io.hpp
 * @brief The single host-side hub for PHOENIX's matrix file formats.
 *
 * PHOENIX writes and reads three matrix containers:
 *
 *   - `txt` — a text form (`# SIZE <cols> <rows> ...`, a real block, and for a
 *     complex matrix an imaginary block);
 *   - `npy` — a NumPy v1.0 `.npy` array (dtype `f8`/`c16`, C order);
 *   - `ash` — PHOENIX's own container, byte-identical to `.npy` but under the
 *     8-byte magic `\x93PHOENIX` so it is never mistaken for a `.npy`.
 *
 * Every consumer — individual-run output (`FileHandler`), the declarative
 * `init file` layer (`System::loadMatrixFile`), the GUI history browser and the
 * `.phoenix` project archive — goes through these helpers so the grammar and the
 * shape/complexity rules exist exactly once. Host-only and CUDA-free: the host
 * side is always fp64, the device element type is converted at the boundary.
 *
 * MATLAB `.mat` is deliberately not supported.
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

namespace PHOENIX::Output {

/** @brief A matrix container format PHOENIX can write and read. */
enum class MatrixFormat { Txt, Npy, Ash };

/** @brief Lower-case copy of @p s. */
inline std::string toLowerCopy( std::string s ) {
    for ( char& c : s ) c = (char)std::tolower( (unsigned char)c );
    return s;
}

/** @brief Format for a file extension without the dot (case-insensitive). Unknown -> Txt. */
inline MatrixFormat formatFromExtension( const std::string& ext ) {
    const std::string e = toLowerCopy( ext );
    if ( e == "npy" ) return MatrixFormat::Npy;
    if ( e == "ash" ) return MatrixFormat::Ash;
    return MatrixFormat::Txt;
}

/** @brief Format implied by a path's extension. Unknown -> Txt. */
inline MatrixFormat formatFromPath( const std::string& path ) {
    const std::size_t dot = path.find_last_of( '.' );
    if ( dot == std::string::npos ) return MatrixFormat::Txt;
    return formatFromExtension( path.substr( dot + 1 ) );
}

/** @brief Extension (without the dot) for a format. */
inline const char* extensionFor( MatrixFormat f ) {
    switch ( f ) {
        case MatrixFormat::Npy: return "npy";
        case MatrixFormat::Ash: return "ash";
        case MatrixFormat::Txt: return "txt";
    }
    return "txt";
}

/** @brief Magic tail used by the binary containers ("NUMPY" / "PHOENIX"). */
inline const char* magicFor( MatrixFormat f ) {
    return f == MatrixFormat::Ash ? "PHOENIX" : "NUMPY";
}

/**
 * @brief Parse a `--outputFileType` token (short or long spelling).
 * @return false for an unknown token; `mat`/`matlab` is intentionally rejected.
 */
inline bool parseFormatToken( const std::string& token, MatrixFormat& out ) {
    const std::string t = toLowerCopy( token );
    if ( t == "npy" || t == "numpy" ) { out = MatrixFormat::Npy; return true; }
    if ( t == "ash" || t == "phoenix" ) { out = MatrixFormat::Ash; return true; }
    if ( t == "txt" || t == "text" ) { out = MatrixFormat::Txt; return true; }
    return false;
}

/** @brief A decoded row-major matrix (host fp64). Exactly one payload is used. */
struct MatrixData {
    bool                       complex = false;    ///< true -> cdata, else rdata.
    std::size_t                rows = 0, cols = 0; ///< shape (N_r rows x N_c cols).
    std::vector<Type::complex> cdata;              ///< complex payload when `complex`.
    std::vector<Type::real>    rdata;              ///< real payload when `!complex`.

    /** @brief Number of stored elements. */
    std::size_t elements() const { return rows * cols; }
    /** @brief True when the matrix has no elements. */
    bool empty() const { return elements() == 0; }
};

namespace detail {

/** @brief Significant digits for a text dump; -1 means full round-trip precision. */
inline int textDigits( int precision ) {
    return precision != -1 ? precision : std::numeric_limits<Type::real>::max_digits10;
}

/** @brief Append one value in `%g` form plus the column separator, straight into @p out. */
inline void appendTextReal( std::vector<char>& out, Type::real value, int precision ) {
    char      buf[64];
    const int n = std::snprintf( buf, sizeof( buf ), "%.*g", textDigits( precision ), static_cast<double>( value ) );
    if ( n > 0 ) out.insert( out.end(), buf, buf + std::min<int>( n, (int)sizeof( buf ) - 1 ) );
    out.push_back( ' ' );
}

/** @brief Append the `# SIZE <cols> <rows>[ <header_text>] :: PHOENIX_ MATRIX` line. */
inline void appendTextHeader( std::vector<char>& out, std::size_t cols, std::size_t rows,
                              const std::string& header_text ) {
    const std::string header = "# SIZE " + std::to_string( cols ) + " " + std::to_string( rows )
                               + ( header_text.empty() ? std::string() : " " + header_text ) + " :: PHOENIX_ MATRIX\n";
    out.insert( out.end(), header.begin(), header.end() );
}

/** @brief Bytes needed per value for the reserve() estimate (digits + sign + point + exponent + space). */
inline std::size_t textValueStride( int precision ) {
    return static_cast<std::size_t>( textDigits( precision ) + 8 );
}

} // namespace detail

/**
 * @brief Serialise a real matrix straight from a `get(i, j)` accessor, with no
 * intermediate MatrixData/ostringstream. The output is the same text form as
 * serializeTextMatrix().
 */
template <typename GetReal>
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

/**
 * @brief Serialise a complex matrix straight from a `get(i, j) -> complex`
 * accessor: a real block followed by an imaginary block, as serializeTextMatrix().
 */
template <typename GetComplex>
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
 * @brief Serialise @p m as the PHOENIX text form:
 *   `# SIZE <cols> <rows>[ <header_text>] :: PHOENIX_ MATRIX`
 * followed by a real block (row-major, one row per line) and, for a complex
 * matrix, an imaginary block.
 * @param precision  significant digits, or -1 for full precision.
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
 * @brief Parse the text form written by serializeTextMatrix(). A headerless file
 * is accepted as a single row (matching the legacy reader).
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
        // Headerless: infer the shape as one row.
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

/** @brief Serialise @p m in @p fmt. @p header_text is the optional txt geometry suffix. */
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

/** @brief Parse @p bytes in @p fmt. Both binary magics are accepted. */
inline bool parseMatrix( MatrixFormat fmt, const std::vector<char>& bytes, MatrixData& out, std::string& error ) {
    out = MatrixData{};
    if ( fmt == MatrixFormat::Txt ) return parseTextMatrix( bytes, out, error );

    NumPyArray arr;
    if ( !parse_numpy( bytes, arr, error, /*accept_phoenix=*/true ) ) return false;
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

/** @brief Shape/complexity of a matrix, decoded from the header only. */
struct MatrixProbe {
    bool        complex = false;
    std::size_t rows = 0, cols = 0;
};

/** @brief Probe the shape/complexity of @p bytes without decoding the payload. */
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
        // The complex flag is not needed to index a frame; loadFrame always
        // reconstructs a complex buffer.
        out.rows = rows;
        out.cols = cols;
        return true;
    }

    NpyHeaderInfo h;
    if ( !parse_numpy_header( bytes, h, error, /*accept_phoenix=*/true ) ) return false;
    out.rows    = h.rows();
    out.cols    = h.cols();
    out.complex = h.isComplex();
    if ( out.rows == 0 || out.cols == 0 ) {
        error = "matrix header has an empty shape";
        return false;
    }
    return true;
}

/** @brief Read a whole file into memory (binary). Fails on a missing/empty file. */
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
 * @brief Write @p bytes to @p path. Binary formats are opened in binary mode:
 * on Windows text mode would rewrite every 0x0A into 0x0D 0x0A and corrupt the
 * payload.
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

/** @brief Read and parse a matrix file, choosing the format from its extension. */
inline bool readMatrixFile( const std::string& path, MatrixData& out, std::string& error ) {
    std::vector<char> bytes;
    if ( !readWholeFile( path, bytes, error ) ) return false;
    return parseMatrix( formatFromPath( path ), bytes, out, error );
}

/**
 * @brief Probe a matrix file's shape/complexity without reading its payload.
 *
 * Only a header-sized prefix is read: a `.txt` header line and an `.npy`/`.ash`
 * dict both fit comfortably in 64 KB, so scanning a large history directory
 * never loads the matrices.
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

/** @brief Serialise and write a matrix file in one call. */
inline bool writeMatrixFile( const std::string& path, MatrixFormat fmt, const MatrixData& m, int precision,
                             const std::string& header_text, std::string& error ) {
    return writeWholeFile( path, fmt, serializeMatrix( fmt, m, precision, header_text ), error );
}

} // namespace PHOENIX::Output
