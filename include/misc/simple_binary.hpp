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
 * @brief NumPy `.npy` and PHOENIX `.ash` binary writers and readers.
 */

/**
 * @brief Binary matrix file formats written and read by PHOENIX.
 */
namespace PHOENIX::Output {

/**
 * @brief '<' on little-endian hosts, '>' on big-endian ones.
 * @return [char] `<` on little-endian hosts, `>` on big-endian ones.
 */
inline char endian_char() {
    int x = 1;
    return ( *reinterpret_cast<char*>( &x ) ) ? '<' : '>';
}

template <typename T>
/**
 * @brief NumPy dtype descriptor for a host type, e.g. "f8" or "c16".
 * @tparam T Host element type: a floating-point, integer or bool type, or Type::complex.
 * @return [std::string] "c16" for a complex type, "?" for an unknown one; the host is fp64, so complex files
 * are always c16.
 */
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
    if constexpr ( std::is_same<T, Type::complex>::value )
        return "c16";
    return "?";
}

template <typename T>
/**
 * @brief Builds a NumPy v1 header (magic plus padded dict) for @p shape.
 * @tparam T Element type that determines the `descr` entry.
 * @param[in] shape [const std::vector<size_t>&] Array dimensions, slowest-varying first; a single entry is written with a trailing comma.
 * @param[in] name [const std::string&] The magic tail, "NUMPY" or "PHOENIX".
 * @return [std::vector<char>] The 0x93 magic, version 1.0 and the little-endian header length, followed by the dict text padded so the payload starts at a multiple of 16 bytes.
 */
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
 * @brief Flattens complex values into a real buffer.
 * @param[in] complex_data [const std::vector<Type::complex>&] Complex values to split into real and imaginary parts.
 * @param[in] interleaved [bool] true for [re, im, re, im, ...], false for all reals then all imags.
 * @return [std::vector<Type::real>] 2 * N reals, ordered according to @p interleaved.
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

template <typename T>
/**
 * @brief Writes a real or integer buffer as a NumPy `.npy` file.
 * @tparam T Element type of the buffer.
 * @param[in,out] fstream [std::ofstream&] Open binary output stream the header and payload are written to.
 * @param[in] dtype [const std::string&] The magic tail, "NUMPY" or "PHOENIX".
 * @param[in] data [const std::vector<T>&] Row-major elements; at least @p rows * @p cols entries.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 */
void save_binary( std::ofstream& fstream, const std::string& dtype, const std::vector<T>& data, size_t rows, size_t cols ) {
    std::vector<size_t> shape = { rows, cols };
    std::vector<char> header = create_binary_header<T>( shape, dtype );

    assert( fstream.is_open() && "Could not open file for writing." );

    fstream.write( header.data(), header.size() );
    fstream.write( reinterpret_cast<const char*>( data.data() ), rows * cols * sizeof( T ) );
}

/**
 * @brief Writes a complex buffer as a NumPy `.npy` file.
 * @param[in,out] fstream [std::ofstream&] Open binary output stream the header and payload are written to.
 * @param[in] dtype [const std::string&] Magic tail written after the 0x93 byte: "NUMPY" or "PHOENIX".
 * @param[in] data [const std::vector<Type::complex>&] Row-major complex elements; at least @p rows * @p cols entries.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 * @param[in] interleaved [bool] true for interleaved real/imag pairs (NumPy '<c16'), false for all reals
 * followed by all imags.
 */
inline void save_binary( std::ofstream& fstream, const std::string& dtype, const std::vector<Type::complex>& data, size_t rows, size_t cols, bool interleaved ) {
    std::vector<size_t> shape = { rows, cols };
    std::vector<char> header = create_binary_header<Type::complex>( shape, dtype );

    assert( fstream.is_open() && "Could not open file for writing." );

    std::vector<Type::real> flat_data = flatten_complex_data( data, interleaved );

    fstream.write( header.data(), header.size() );
    fstream.write( reinterpret_cast<char*>( flat_data.data() ), flat_data.size() * sizeof( Type::real ) );
}

template <typename T>
/**
 * @brief Serialises a real or integer buffer to a full binary payload, header plus data.
 * @tparam T Element type of the buffer.
 * @param[in] data [const std::vector<T>&] Row-major elements; at least rows * cols entries.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 * @param[in] magic [const std::string&] The magic tail: "NUMPY" for `.npy`, "PHOENIX" for `.ash`.
 * @return [std::vector<char>] The header followed by the raw element bytes.
 */
std::vector<char> serialize_binary( const std::vector<T>& data, size_t rows, size_t cols, const std::string& magic ) {
    const std::vector<size_t> shape = { rows, cols };
    std::vector<char>         bytes = create_binary_header<T>( shape, magic );
    const char*               p     = reinterpret_cast<const char*>( data.data() );
    bytes.insert( bytes.end(), p, p + data.size() * sizeof( T ) );
    return bytes;
}

/**
 * @brief Complex overload: interleaved real/imag pairs, the layout save_binary writes when
 * interleaved is true.
 * @param[in] data [const std::vector<Type::complex>&] Row-major elements; at least rows * cols entries.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 * @param[in] magic [const std::string&] Magic tail written after the 0x93 byte: "NUMPY" for `.npy`, "PHOENIX" for `.ash`.
 * @return [std::vector<char>] The header followed by the interleaved real/imag doubles.
 */
inline std::vector<char> serialize_binary( const std::vector<Type::complex>& data, size_t rows, size_t cols, const std::string& magic ) {
    const std::vector<size_t>     shape = { rows, cols };
    std::vector<char>             bytes = create_binary_header<Type::complex>( shape, magic );
    const std::vector<Type::real> flat  = flatten_complex_data( data, true );
    const char*                   p     = reinterpret_cast<const char*>( flat.data() );
    bytes.insert( bytes.end(), p, p + flat.size() * sizeof( Type::real ) );
    return bytes;
}

template <typename T>
/**
 * @brief Serialises a contiguous buffer, header plus payload, with no intermediate copy.
 * @tparam T Element type of the buffer; a complex type is stored as interleaved real/imag pairs.
 * @param[in] data [const T*] Row-major elements; at least @p rows * @p cols entries are read.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 * @param[in] magic [const std::string&] Magic tail written after the 0x93 byte: "NUMPY" for `.npy`, "PHOENIX" for `.ash`.
 * @return [std::vector<char>] The header followed by the raw element bytes.
 * @note A complex buffer is written as interleaved real/imag pairs, which is already the
 * in-memory layout, so no flattening is needed.
 */
std::vector<char> serialize_binary_ptr( const T* data, size_t rows, size_t cols, const std::string& magic ) {
    const std::vector<size_t> shape = { rows, cols };
    std::vector<char>         bytes = create_binary_header<T>( shape, magic );
    const char*               p     = reinterpret_cast<const char*>( data );
    bytes.insert( bytes.end(), p, p + rows * cols * sizeof( T ) );
    return bytes;
}

template <typename T>
/**
 * @brief Serialises a real or integer buffer to the full `.npy` payload, mirroring save_binary()
 * byte for byte.
 * @tparam T Element type of the buffer.
 * @param[in] data [const std::vector<T>&] Row-major elements; at least rows * cols entries.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 * @return [std::vector<char>] A `.npy` file image: header plus element bytes.
 */
std::vector<char> serialize_npy( const std::vector<T>& data, size_t rows, size_t cols ) {
    return serialize_binary( data, rows, cols, "NUMPY" );
}

/**
 * @brief Complex overload: interleaved real/imag pairs, the layout of NumPy '<c16'.
 * @param[in] data [const std::vector<Type::complex>&] Row-major elements; at least rows * cols entries.
 * @param[in] rows [size_t] Number of rows.
 * @param[in] cols [size_t] Number of columns.
 * @return [std::vector<char>] A `.npy` file image: header plus interleaved real/imag doubles.
 */
inline std::vector<char> serialize_npy( const std::vector<Type::complex>& data, size_t rows, size_t cols ) {
    return serialize_binary( data, rows, cols, "NUMPY" );
}

/**
 * @brief A parsed NumPy array (row-major).
 * @note Exactly one of complex_data and real_data is populated; rows() and cols() describe the
 * last two dimensions.
 */
struct NumPyArray {
    std::vector<size_t>       shape;      ///< Full shape, fastest dim last.
    bool                      complex = false; ///< true => complex_data, else real_data.
    std::vector<Type::complex> complex_data;   ///< populated when complex is true.
    std::vector<Type::real>    real_data;      ///< populated when complex is false.

    /**
     * @brief Second-to-last dimension (N_r), or 0/1 for degenerate shapes.
     * @return [size_t] Second-to-last dimension; 1 for a one-dimensional shape, 0 for an empty one.
     */
    size_t rows() const { return shape.size() >= 2 ? shape[shape.size() - 2] : ( shape.empty() ? 0 : 1 ); }
    /**
     * @brief Last dimension (N_c), or 0 when empty.
     * @return [size_t] Column count, or 0 when the shape is empty.
     */
    size_t cols() const { return shape.empty() ? 0 : shape.back(); }
    /**
     * @brief Product of all dimensions.
     * @return [size_t] Number of elements; 1 when the shape is empty.
     */
    size_t elements() const {
        size_t n = 1;
        for ( auto s : shape ) n *= s;
        return n;
    }
};

/**
 * @brief Parsed `.npy` or `.ash` header, without the payload, so a caller can probe shape and
 * dtype without materialising the array.
 */
struct NpyHeaderInfo {
    size_t              header_start = 0; ///< Offset of the dict text.
    size_t              header_len   = 0; ///< Length of the dict text.
    std::vector<size_t> shape;            ///< Declared shape.
    std::string         descr;            ///< dtype descriptor, e.g. "<c16".
    bool                fortran = false;  ///< fortran_order flag.

    /**
     * @brief Element-type character ('c','f','i','u','b'), or '?'.
     * @return [char] Character after the byte-order mark in `descr`, or `?` when `descr` is shorter than two characters.
     */
    char elementType() const { return descr.size() < 2 ? '?' : descr[1]; }
    /**
     * @brief True for a complex payload.
     * @return [bool] True when elementType() is `c`.
     */
    bool isComplex() const { return elementType() == 'c'; }
    /**
     * @brief Second-to-last dimension (rows), or 0 for a degenerate shape.
     * @return [size_t] Row count, or 0 when the shape has fewer than two dimensions.
     */
    size_t rows() const { return shape.size() >= 2 ? shape[shape.size() - 2] : 0; }
    /**
     * @brief Last dimension (columns), or 0 for an empty shape.
     * @return [size_t] Column count, or 0 when the shape is empty.
     */
    size_t cols() const { return shape.empty() ? 0 : shape.back(); }
};

/**
 * @brief Parses only the header of a `.npy` or `.ash` byte range, leaving the payload untouched.
 * @param[in] bytes [const std::vector<char>&] File contents; only the header region is read.
 * @param[in,out] out [NpyHeaderInfo&] Receives the parsed header; reset on entry.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @param[in] accept_phoenix [bool] Also accepts the `.ash` magic, so a strict `.npy` read stays the default.
 * @return [bool] True on success; false on a short payload, wrong magic, unsupported version or malformed dict.
 */
inline bool parse_numpy_header( const std::vector<char>& bytes, NpyHeaderInfo& out, std::string& error,
                                bool accept_phoenix = false ) {
    out = NpyHeaderInfo{};
    if ( bytes.size() < 10 ) {
        error = "npy payload too short";
        return false;
    }
    const bool numpy_magic = bytes[0] == char( 0x93 ) && bytes[1] == 'N' && bytes[2] == 'U' && bytes[3] == 'M' && bytes[4] == 'P' && bytes[5] == 'Y';
    const bool phoenix_magic = accept_phoenix && bytes.size() >= 12 && bytes[0] == char( 0x93 ) && bytes[1] == 'P' && bytes[2] == 'H' && bytes[3] == 'O' && bytes[4] == 'E' && bytes[5] == 'N' && bytes[6] == 'I' && bytes[7] == 'X';
    if ( !numpy_magic && !phoenix_magic ) {
        error = "not a valid .npy file (bad magic)";
        return false;
    }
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
 * An endianness descriptor of '=' or '|' is read as native order, and a non-digit itemsize tail is
 * rejected rather than passed to stoull, which would throw.
 * @param[in] bytes [const std::vector<char>&] Complete file contents.
 * @param[in,out] out [NumPyArray&] Receives the decoded array; reset on entry.
 * @param[in,out] error [std::string&] Receives a failure description when the call returns false.
 * @param[in] accept_phoenix [bool] Also accepts the `.ash` container, the same header layout under the
 * 7-byte magic, so a strict `.npy` read stays the default.
 * @return [bool] false on any malformed input. Handles v1, v2 and v3 headers, either endianness, complex
 * c8/c16, real and integer dtypes, and converts Fortran-order input to row-major.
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

    const char   endian     = descr[0];
    const char   typec      = descr[1];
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
    else if ( endian == '=' ) want_little = host_little;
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

}
