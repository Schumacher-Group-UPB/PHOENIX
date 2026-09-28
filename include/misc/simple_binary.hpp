#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <numeric>
#include <typeinfo>
#include <cassert>
#include <cstring>

#include "core/types.hpp"

/**
 * @file simple_binary.hpp
 * @brief NumPy `.npy` / PHOENIX `.ash` binary writers and readers. The text form
 *        and the format dispatch live in misc/matrix_io.hpp.
 */

/** @brief Binary matrix file formats written and read by PHOENIX. */
namespace PHOENIX::Output {

/** @brief '<' on little-endian hosts, '>' on big-endian ones. */
inline char endian_char() {
    int x = 1;
    return ( *reinterpret_cast<char*>( &x ) ) ? '<' : '>';
}

/** @brief NumPy dtype descriptor ("f8", "c16", ...) for a host type. */
template <typename T>
std::string type_char() {
    if constexpr ( std::is_same<T, float>::value )
        return "f4";
    if constexpr ( std::is_same<T, double>::value )
        return "f8";
    if constexpr ( std::is_same<T, int8_t>::value )
        return "i1";
    if constexpr ( std::is_same<T, int16_t>::value )
        return "i2";
    if constexpr ( std::is_same<T, int32_t>::value )
        return "i4";
    if constexpr ( std::is_same<T, int64_t>::value )
        return "i8";
    if constexpr ( std::is_same<T, uint8_t>::value )
        return "u1";
    if constexpr ( std::is_same<T, uint16_t>::value )
        return "u2";
    if constexpr ( std::is_same<T, uint32_t>::value )
        return "u4";
    if constexpr ( std::is_same<T, uint64_t>::value )
        return "u8";
    if constexpr ( std::is_same<T, bool>::value )
        return "b1";
    // Complex: NumPy stores as pairs (real, imag). The host is always fp64
    // (the file I/O source of truth), so complex files are always c16.
    if constexpr ( std::is_same<T, Type::complex>::value )
        return "c16";
    return "?"; // Unknown type
}

/**
 * @brief Build a NumPy v1 `.npy` header (magic + padded dict) for a @p shape array
 * of type @p T. @p name is the 5-byte magic tail ("NUMPY" or "PHOENIX").
 */
template <typename T>
std::vector<char> create_binary_header( const std::vector<size_t>& shape, const std::string& name ) {
    std::string header = "{'descr': '";
    header += endian_char();
    header += type_char<T>();
    header += "', 'fortran_order': False, 'shape': (";
    for ( size_t i = 0; i < shape.size(); ++i ) {
        if ( i > 0 )
            header += ", ";
        header += std::to_string( shape[i] );
    }
    if ( shape.size() == 1 )
        header += ",";
    header += "), }";

    while ( ( 10 + header.size() ) % 16 != 15 ) header += ' ';
    header += '\n';

    std::vector<char> final_header;
    final_header.push_back( 0x93 );
    final_header.insert( final_header.end(), name.begin(), name.end() );
    final_header.push_back( 0x01 );
    final_header.push_back( 0x00 );

    uint16_t header_len = static_cast<uint16_t>( header.size() );
    final_header.push_back( header_len & 0xFF );
    final_header.push_back( ( header_len >> 8 ) & 0xFF );
    final_header.insert( final_header.end(), header.begin(), header.end() );

    return final_header;
}

/**
 * @brief Flattens complex data into a real buffer.
 * @param complex_data  the complex values.
 * @param interleaved   true  -> [real, imag, real, imag, ...]
 *                      false -> [real, real, ..., imag, imag, ...]
 * @return the flattened real data.
 */
inline std::vector<Type::real> flatten_complex_data(const std::vector<Type::complex>& complex_data, bool interleaved = false) {
    std::vector<Type::real> flat_data(complex_data.size() * 2);
    
    if (interleaved) {
        for ( size_t i = 0; i < complex_data.size(); ++i ) {
            flat_data[2 * i] = complex_data[i].real();
            flat_data[2 * i + 1] = complex_data[i].imag();
        }
    } else {
        for ( size_t i = 0; i < complex_data.size(); ++i ) {
            flat_data[i] = complex_data[i].real();
            flat_data[complex_data.size() + i] = complex_data[i].imag();
        }
    }
    return flat_data;
}

/**
 * @brief Writes a real/integer buffer as a NumPy `.npy` file.
 * @param fstream  open output stream.
 * @param dtype    magic tail ("NUMPY" or "PHOENIX").
 * @param data     row-major element data.
 * @param rows,cols matrix shape written into the header.
 */
template <typename T>
void save_binary( std::ofstream& fstream, const std::string& dtype, const std::vector<T>& data, size_t rows, size_t cols ) {
    std::vector<size_t> shape = { rows, cols };
    std::vector<char> header = create_binary_header<T>( shape, dtype );

    assert( fstream.is_open() && "Could not open file for writing." );

    fstream.write( header.data(), header.size() );
    fstream.write( reinterpret_cast<const char*>( data.data() ), rows * cols * sizeof( T ) );
}

/**
 * @brief Writes a complex buffer as a NumPy `.npy` file.
 * @param interleaved  true -> real/imag interleaved (NumPy '<c16'); false -> all
 *                     reals then all imags.
 */
inline void save_binary( std::ofstream& fstream, const std::string& dtype, const std::vector<Type::complex>& data, size_t rows, size_t cols, bool interleaved ) {
    std::vector<size_t> shape = { rows, cols };
    std::vector<char> header = create_binary_header<Type::complex>( shape, dtype );

    assert( fstream.is_open() && "Could not open file for writing." );

    std::vector<Type::real> flat_data = flatten_complex_data( data, interleaved );

    fstream.write( header.data(), header.size() );
    fstream.write( reinterpret_cast<char*>( flat_data.data() ), flat_data.size() * sizeof( Type::real ) );
}

/**
 * @brief Serialises a real/integer buffer to a full binary payload (header +
 * row-major data) under the given magic tail ("NUMPY" for `.npy`, "PHOENIX" for
 * `.ash`). Byte-identical to save_binary() for the same input.
 */
template <typename T>
std::vector<char> serialize_binary( const std::vector<T>& data, size_t rows, size_t cols, const std::string& magic ) {
    const std::vector<size_t> shape = { rows, cols };
    std::vector<char>         bytes = create_binary_header<T>( shape, magic );
    const char*               p     = reinterpret_cast<const char*>( data.data() );
    bytes.insert( bytes.end(), p, p + data.size() * sizeof( T ) );
    return bytes;
}

/**
 * @brief Complex overload: interleaved real/imag pairs, exactly the layout
 * save_binary(..., interleaved=true) writes (NumPy '<c16').
 */
inline std::vector<char> serialize_binary( const std::vector<Type::complex>& data, size_t rows, size_t cols, const std::string& magic ) {
    const std::vector<size_t>     shape = { rows, cols };
    std::vector<char>             bytes = create_binary_header<Type::complex>( shape, magic );
    const std::vector<Type::real> flat  = flatten_complex_data( data, /*interleaved=*/true );
    const char*                   p     = reinterpret_cast<const char*>( flat.data() );
    bytes.insert( bytes.end(), p, p + flat.size() * sizeof( Type::real ) );
    return bytes;
}

/**
 * @brief Serialise a contiguous row-major buffer (header + payload) without an
 * intermediate copy. @p T is `Type::real` or `Type::complex`; the complex case
 * is written as interleaved real/imag pairs, which is exactly the in-memory
 * `std::complex` layout, so no flattening is needed.
 */
template <typename T>
std::vector<char> serialize_binary_ptr( const T* data, size_t rows, size_t cols, const std::string& magic ) {
    const std::vector<size_t> shape = { rows, cols };
    std::vector<char>         bytes = create_binary_header<T>( shape, magic );
    const char*               p     = reinterpret_cast<const char*>( data );
    bytes.insert( bytes.end(), p, p + rows * cols * sizeof( T ) );
    return bytes;
}

// save_binary() writes straight to an ofstream; the .phoenix archive needs the
// same payload as an in-memory byte range. These helpers wrap the same
// writer/reader semantics so a file written via save_binary() and one written
// via serialize_npy() are byte-identical for the same input (and therefore a
// NumPy/Python consumer sees them the same way).

/**
 * @brief Serialises a real/integer buffer to the full .npy byte payload (header +
 * row-major data). Mirrors save_binary() (little-endian, order='C').
 */
template <typename T>
std::vector<char> serialize_npy( const std::vector<T>& data, size_t rows, size_t cols ) {
    return serialize_binary( data, rows, cols, "NUMPY" );
}

// Complex overload: interleaved real/imag pairs, exactly the layout
// save_binary(..., interleaved=true) writes (NumPy '<c16'):
//   [re0, im0, re1, im1, ...]
inline std::vector<char> serialize_npy( const std::vector<Type::complex>& data, size_t rows, size_t cols ) {
    return serialize_binary( data, rows, cols, "NUMPY" );
}

/**
 * @brief A parsed NumPy array (row-major).
 *
 * Exactly one of complex_data/real_data is populated; rows()/cols() describe the
 * last two dims (N_r rows x N_c cols).
 */
struct NumPyArray {
    std::vector<size_t>       shape;      ///< Full shape, fastest dim last.
    bool                      complex = false; ///< true => complex_data, else real_data.
    std::vector<Type::complex> complex_data;   ///< populated when complex is true.
    std::vector<Type::real>    real_data;      ///< populated when complex is false.

    /** @brief Second-to-last dimension (N_r), or 0/1 for degenerate shapes. */
    size_t rows() const { return shape.size() >= 2 ? shape[shape.size() - 2] : ( shape.empty() ? 0 : 1 ); }
    /** @brief Last dimension (N_c), or 0 when empty. */
    size_t cols() const { return shape.empty() ? 0 : shape.back(); }
    /** @brief Product of all dimensions. */
    size_t elements() const {
        size_t n = 1;
        for ( auto s : shape ) n *= s;
        return n;
    }
};

/**
 * @brief Parsed `.npy`/`.ash` header (no payload decode), so a caller can probe
 * an array's shape/dtype without materialising it.
 */
struct NpyHeaderInfo {
    size_t              header_start = 0; ///< Offset of the dict text.
    size_t              header_len   = 0; ///< Length of the dict text.
    std::vector<size_t> shape;            ///< Declared shape.
    std::string         descr;            ///< dtype descriptor, e.g. "<c16".
    bool                fortran = false;  ///< fortran_order flag.

    /** @brief Element-type character ('c','f','i','u','b'), or '?'. */
    char elementType() const { return descr.size() < 2 ? '?' : descr[1]; }
    /** @brief True for a complex payload. */
    bool isComplex() const { return elementType() == 'c'; }
    /** @brief Second-to-last dimension (rows), or 0 for a degenerate shape. */
    size_t rows() const { return shape.size() >= 2 ? shape[shape.size() - 2] : 0; }
    /** @brief Last dimension (columns), or 0 for an empty shape. */
    size_t cols() const { return shape.empty() ? 0 : shape.back(); }
};

/**
 * @brief Parse only the `.npy`/`.ash` header (magic, version, dict) from a byte
 * range, leaving the payload untouched. @p accept_phoenix also accepts PHOENIX's
 * `.ash` magic ("\x93PHOENIX").
 */
inline bool parse_numpy_header( const std::vector<char>& bytes, NpyHeaderInfo& out, std::string& error,
                                bool accept_phoenix = false ) {
    out = NpyHeaderInfo{};
    if ( bytes.size() < 10 ) {
        error = "npy payload too short";
        return false;
    }
    // magic \x93NUMPY (or \x93PHOENIX when accept_phoenix).
    const bool numpy_magic = bytes[0] == char( 0x93 ) && bytes[1] == 'N' && bytes[2] == 'U' && bytes[3] == 'M' && bytes[4] == 'P' && bytes[5] == 'Y';
    const bool phoenix_magic = accept_phoenix && bytes.size() >= 12 && bytes[0] == char( 0x93 ) && bytes[1] == 'P' && bytes[2] == 'H' && bytes[3] == 'O' && bytes[4] == 'E' && bytes[5] == 'N' && bytes[6] == 'I' && bytes[7] == 'X';
    if ( !numpy_magic && !phoenix_magic ) {
        error = "not a valid .npy file (bad magic)";
        return false;
    }
    // The name is part of the fixed magic; every following offset depends on it.
    const size_t name_len = phoenix_magic ? 7 : 5;
    const size_t major_off = 1 + name_len;
    if ( bytes.size() < major_off + 1 ) {
        error = "npy payload too short for header";
        return false;
    }
    const unsigned char major = static_cast<unsigned char>( bytes[major_off] );
    size_t header_len = 0, header_start = 0;
    if ( major == 1 ) {
        if ( bytes.size() < major_off + 4 ) {
            error = "npy payload too short for v1 header";
            return false;
        }
        header_len = static_cast<size_t>( static_cast<unsigned char>( bytes[major_off + 2] ) ) | ( static_cast<size_t>( static_cast<unsigned char>( bytes[major_off + 3] ) ) << 8 );
        header_start = major_off + 4;
    } else if ( major == 2 || major == 3 ) {
        if ( bytes.size() < major_off + 6 ) {
            error = "npy payload too short for v2 header";
            return false;
        }
        header_len = static_cast<size_t>( static_cast<unsigned char>( bytes[major_off + 2] ) ) | ( static_cast<size_t>( static_cast<unsigned char>( bytes[major_off + 3] ) ) << 8 ) | ( static_cast<size_t>( static_cast<unsigned char>( bytes[major_off + 4] ) ) << 16 ) | ( static_cast<size_t>( static_cast<unsigned char>( bytes[major_off + 5] ) ) << 24 );
        header_start = major_off + 6;
    } else {
        error = "unsupported .npy header version";
        return false;
    }
    if ( header_start + header_len > bytes.size() ) {
        error = "npy header out of bounds";
        return false;
    }
    const std::string hdr( bytes.begin() + header_start, bytes.begin() + header_start + header_len );

    // descr: a quoted token after "'descr':". Accepts both Python dict forms.
    auto read_quoted = [&]( const char* key ) -> std::string {
        size_t pos = hdr.find( key );
        if ( pos == std::string::npos ) return {};
        pos += std::string( key ).size();
        while ( pos < hdr.size() && ( hdr[pos] == ' ' || hdr[pos] == ':' || hdr[pos] == '\t' ) ) pos++;
        while ( pos < hdr.size() && ( hdr[pos] == ' ' ) ) pos++;
        if ( pos >= hdr.size() || hdr[pos] != '\'' ) return {};
        const size_t start = ++pos;
        while ( pos < hdr.size() && hdr[pos] != '\'' ) pos++;
        return hdr.substr( start, pos - start );
    };

    out.descr = read_quoted( "'descr'" );
    if ( out.descr.size() < 2 ) {
        error = "npy header missing descr";
        return false;
    }

    // shape: "(a, b, ...)" after "'shape'".
    {
        size_t pos = hdr.find( "'shape'" );
        if ( pos == std::string::npos ) {
            error = "npy header missing shape";
            return false;
        }
        pos = hdr.find( '(', pos );
        const size_t end_pos = hdr.find( ')', pos );
        if ( pos == std::string::npos || end_pos == std::string::npos ) {
            error = "npy header malformed shape";
            return false;
        }
        std::string s = hdr.substr( pos + 1, end_pos - pos - 1 );
        std::string cur;
        for ( const char c : s ) {
            if ( c == ',' ) {
                if ( !cur.empty() ) {
                    out.shape.push_back( static_cast<size_t>( std::stoull( cur ) ) );
                    cur.clear();
                }
            } else if ( c != ' ' && c != '\t' ) {
                cur.push_back( c );
            }
        }
        if ( !cur.empty() ) out.shape.push_back( static_cast<size_t>( std::stoull( cur ) ) );
        if ( out.shape.empty() ) {
            error = "npy header empty shape";
            return false;
        }
    }
    {
        size_t pos = hdr.find( "'fortran_order'" );
        if ( pos != std::string::npos ) {
            pos = hdr.find( ':', pos );
            if ( pos != std::string::npos ) {
                while ( pos < hdr.size() && hdr[pos] != 'T' && hdr[pos] != 'F' ) pos++;
                if ( pos < hdr.size() && hdr[pos] == 'T' ) out.fortran = true;
            }
        }
    }

    out.header_start = header_start;
    out.header_len   = header_len;
    return true;
}

/**
 * @brief Reads a NumPy `.npy` payload from an in-memory byte range.
 *
 * Handles v1.0/v2.0/v3.0 headers, little / big / native endianness, complex
 * (c8/c16), real (f4/f8) and integer (i1..u8) dtypes, and converts Fortran-order
 * input to row-major.
 *
 * @param bytes           the raw file payload.
 * @param out             filled with the parsed array on success.
 * @param error           set to a human-readable reason on failure.
 * @param accept_phoenix  also accept PHOENIX's own `.ash` container, which is
 *                        the same header layout under the 7-byte magic
 *                        "\x93PHOENIX" (see create_binary_header). Default false
 *                        keeps strict `.npy` behaviour.
 * @return false on any malformed input.
 */
inline bool parse_numpy( const std::vector<char>& bytes, NumPyArray& out, std::string& error,
                         bool accept_phoenix = false ) {
    out = NumPyArray{};
    NpyHeaderInfo hdr;
    if ( !parse_numpy_header( bytes, hdr, error, accept_phoenix ) ) return false;
    out.shape = hdr.shape;

    const std::string& descr        = hdr.descr;
    const bool         fortran      = hdr.fortran;
    const size_t       header_start = hdr.header_start;
    const size_t       header_len   = hdr.header_len;

    const char   endian     = descr[0]; // '<', '>', '=' or '|'
    const char   typec      = descr[1];
    // Itemsize is the digits after the type char. Guard against a malformed
    // (non-digit) tail so a bad .npy is rejected instead of throwing from stoull.
    size_t itemsize = 0;
    if ( descr.size() > 2 ) {
        bool all_digits = true;
        for ( size_t i = 2; i < descr.size(); ++i )
            if ( descr[i] < '0' || descr[i] > '9' ) {
                all_digits = false;
                break;
            }
        if ( all_digits ) itemsize = static_cast<size_t>( std::stoull( descr.substr( 2 ) ) );
    }

    const size_t count = out.elements();
    if ( itemsize == 0 || itemsize > 16 ) {
        error = "unsupported numpy itemsize";
        return false;
    }
    const size_t data_start = header_start + header_len;
    if ( data_start + count * itemsize > bytes.size() ) {
        error = "npy data truncated";
        return false;
    }
    const unsigned char* base = reinterpret_cast<const unsigned char*>( bytes.data() ) + data_start;

    const bool host_little = ( endian_char() == '<' );
    bool       want_little = host_little;
    if ( endian == '<' ) want_little = true;
    else if ( endian == '>' ) want_little = false;
    else if ( endian == '=' ) want_little = host_little; // native; '|' -> assume native
    const bool swap = ( host_little != want_little );

    auto read_real_swapped = [&]( const unsigned char* p, size_t n ) -> Type::real {
        unsigned char tmp[8];
        if ( swap ) {
            for ( size_t i = 0; i < n; i++ ) tmp[i] = p[n - 1 - i];
        } else {
            for ( size_t i = 0; i < n; i++ ) tmp[i] = p[i];
        }
        if ( n == 4 ) {
            float f;
            std::memcpy( &f, tmp, 4 );
            return static_cast<Type::real>( f );
        }
        if ( n == 8 ) {
            double d;
            std::memcpy( &d, tmp, 8 );
            return d;
        }
        return Type::real( 0 );
    };
    auto read_integer_swapped = [&]( const unsigned char* p, size_t n, bool is_signed ) -> Type::real {
        unsigned long long u = 0;
        if ( swap ) {
            for ( size_t i = 0; i < n; i++ ) u = ( u << 8 ) | p[n - 1 - i];
        } else {
            for ( size_t i = 0; i < n; i++ ) u = ( u << 8 ) | p[i];
        }
        if ( is_signed ) {
            long long s = static_cast<long long>( u );
            if ( n < 8 && ( u & ( 1ULL << ( n * 8 - 1 ) ) ) ) s = static_cast<long long>( u | ( ~0ULL << ( n * 8 ) ) );
            return static_cast<Type::real>( s );
        }
        return static_cast<Type::real>( u );
    };

    if ( typec == 'c' ) {
        const size_t rsize = itemsize / 2;
        out.complex = true;
        out.complex_data.resize( count );
        for ( size_t i = 0; i < count; i++ ) {
            const unsigned char* p = base + i * itemsize;
            out.complex_data[i]    = Type::complex( read_real_swapped( p, rsize ), read_real_swapped( p + rsize, rsize ) );
        }
    } else if ( typec == 'f' || typec == 'F' ) {
        out.real_data.resize( count );
        for ( size_t i = 0; i < count; i++ ) out.real_data[i] = read_real_swapped( base + i * itemsize, itemsize );
    } else if ( typec == 'i' || typec == 'u' || typec == 'b' ) {
        out.real_data.resize( count );
        for ( size_t i = 0; i < count; i++ ) out.real_data[i] = read_integer_swapped( base + i * itemsize, itemsize, typec == 'i' || typec == 'b' );
    } else {
        error = std::string( "unsupported numpy dtype '" ) + typec + "'";
        return false;
    }

    // Fortran-order (column-major) 2D input -> row-major output.
    if ( fortran && out.shape.size() == 2 ) {
        const size_t R = out.shape[0], C = out.shape[1];
        if ( out.complex ) {
            std::vector<Type::complex> rm( R * C );
            for ( size_t j = 0; j < C; j++ )
                for ( size_t i = 0; i < R; i++ ) rm[i * C + j] = out.complex_data[j * R + i];
            out.complex_data.swap( rm );
        } else {
            std::vector<Type::real> rm( R * C );
            for ( size_t j = 0; j < C; j++ )
                for ( size_t i = 0; i < R; i++ ) rm[i * C + j] = out.real_data[j * R + i];
            out.real_data.swap( rm );
        }
    }

    return true;
}

} // namespace PHOENIX::Output
