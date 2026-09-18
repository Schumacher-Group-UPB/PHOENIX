#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <numeric>
#include <typeinfo>
#include <cassert>
#include <cstring>

#include "core/types.hpp"

namespace PHOENIX::Output {

inline char endian_char() {
    int x = 1;
    return ( *reinterpret_cast<char*>( &x ) ) ? '<' : '>';
}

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

    // Numpy magic string with header as text
    //{ char( 0x93 ), ... name ..., 0x01, 0x00 };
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

// Specialization for complex numbers: Ensure (real, imag) pairs are stored correctly
// Interleaved: [real, imag, real, imag, ...]
// Non-interleaved: [real, real, ..., imag, imag, ...]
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
void save_binary( std::ofstream& fstream, const std::string& dtype, const std::vector<T>& data, size_t rows, size_t cols ) {
    std::vector<size_t> shape = { rows, cols };
    std::vector<char> header = create_binary_header<T>( shape, dtype );

    assert( fstream.is_open() && "Could not open file for writing." );

    fstream.write( header.data(), header.size() );
    fstream.write( reinterpret_cast<const char*>( data.data() ), rows * cols * sizeof( T ) );
}

// Overload for complex number saving
inline void save_binary( std::ofstream& fstream, const std::string& dtype, const std::vector<Type::complex>& data, size_t rows, size_t cols, bool interleaved ) {
    std::vector<size_t> shape = { rows, cols };
    std::vector<char> header = create_binary_header<Type::complex>( shape, dtype );

    assert( fstream.is_open() && "Could not open file for writing." );

    std::vector<Type::real> flat_data = flatten_complex_data( data, interleaved );

    fstream.write( header.data(), header.size() );
    fstream.write( reinterpret_cast<char*>( flat_data.data() ), flat_data.size() * sizeof( Type::real ) );
}

// Write MATLAB v4 .mat file
//
// The MATLAB v4 format is quite simple for a single matrix variable:
//   1) A 128‑byte descriptive text header (often "MATLAB 4.0 MAT‑file...").
//   2) An array header of 5 int32 fields:
//        type   (e.g. 0 == double matrix)
//        mrows  (# of rows)
//        ncols  (# of columns)
//        imagf  (1 if complex, 0 if real)
//        namelen (length of the variable name + 1 for '\0')
//   3) The variable name (null‑terminated)
//   4) The real part data, in column‑major order (mrows*ncols doubles).
//   5) If imagf==1, the imaginary part data, also mrows*ncols doubles.

#pragma pack( push, 1 )
struct MatlabV4ArrayHeader {
    int32_t type; // 0 == double
    int32_t mrows;
    int32_t ncols;
    int32_t imagf;   // 0 == real, 1 == complex
    int32_t namelen; // includes the null terminator
};
#pragma pack( pop )

// Helper: reorder a [rows x cols] buffer from row-major to column-major
// so that MATLAB interprets it in the usual way.  If your data is already
// column-major, you can skip this step.
template <typename T>
std::vector<T> rowMajorToColMajor( const std::vector<T>& src, size_t rows, size_t cols ) {
    std::vector<T> dst( rows * cols );
    for ( size_t j = 0; j < cols; ++j ) {
        for ( size_t i = 0; i < rows; ++i ) {
            // Source is row-major => index = i*cols + j
            // Destination is col-major => index = j*rows + i
            dst[j * rows + i] = src[i * cols + j];
        }
    }
    return dst;
}

// save_matlab4: Real T version
template <typename T>
void save_matlab4( std::ofstream& fstream, const std::string& var_name, const std::vector<T>& data, size_t rows, size_t cols ) {
    assert( fstream.is_open() && "Could not open file for writing in save_matlab4 (real)." );

    // 1) Write the 128‑byte descriptive text header
    {
        char header[128];
        std::memset( header, 0, 128 );
        const char* text = "MATLAB 4.0 MAT-file, Created by PHOENIX::Output";
        std::memcpy( header, text, std::min<size_t>( std::strlen( text ), 127 ) );
        fstream.write( header, 128 );
    }

    // 2) Fill the array header
    MatlabV4ArrayHeader array_header;
    array_header.type = 0; // 0 => T
    array_header.mrows = static_cast<int32_t>( rows );
    array_header.ncols = static_cast<int32_t>( cols );
    array_header.imagf = 0; // real
    // var_name.size() + 1 for null terminator
    array_header.namelen = static_cast<int32_t>( var_name.size() + 1 );

    fstream.write( reinterpret_cast<const char*>( &array_header ), sizeof( array_header ) );

    // 3) Write the variable name (null‑terminated)
    fstream.write( var_name.c_str(), var_name.size() + 1 );

    // 4) Reorder the real data to column-major; write it
    std::vector<T> colMajorData = rowMajorToColMajor( data, rows, cols );
    fstream.write( reinterpret_cast<const char*>( colMajorData.data() ), colMajorData.size() * sizeof( T ) );
}

// ---------------------------------------------------------------------------
// In-memory NumPy (.npy) serialisation + parsing.
//
// save_binary() writes straight to an ofstream; the .phoenix archive needs the
// same payload as an in-memory byte range. These two helpers wrap the same
// writer/reader semantics so a file written via save_binary() and one written
// via serialize_npy() are byte-identical for the same input (and therefore a
// NumPy/Python consumer sees them the same way).
// ---------------------------------------------------------------------------

// Serialise a real or integer buffer to the full .npy byte payload (header +
// row-major data). Mirrors save_binary() (little-endian, order='C').
template <typename T>
std::vector<char> serialize_npy( const std::vector<T>& data, size_t rows, size_t cols ) {
    const std::vector<size_t> shape = { rows, cols };
    std::vector<char>         bytes = create_binary_header<T>( shape, "NUMPY" );
    const char*               p     = reinterpret_cast<const char*>( data.data() );
    bytes.insert( bytes.end(), p, p + data.size() * sizeof( T ) );
    return bytes;
}

// Complex overload: interleaved real/imag pairs, exactly the layout
// save_binary(..., interleaved=true) writes (NumPy '<c16'):
//   [re0, im0, re1, im1, ...]
inline std::vector<char> serialize_npy( const std::vector<Type::complex>& data, size_t rows, size_t cols ) {
    const std::vector<size_t> shape = { rows, cols };
    std::vector<char>         bytes = create_binary_header<Type::complex>( shape, "NUMPY" );
    const std::vector<Type::real> flat = flatten_complex_data( data, /*interleaved=*/true );
    const char*                  p    = reinterpret_cast<const char*>( flat.data() );
    bytes.insert( bytes.end(), p, p + flat.size() * sizeof( Type::real ) );
    return bytes;
}

// A parsed NumPy array (row-major). Exactly one of complex_data/real_data is
// populated; rows()/cols() describe the last two dims (N_r rows x N_c cols).
struct NumPyArray {
    std::vector<size_t>       shape;
    bool                      complex = false; // true => complex_data, else real_data
    std::vector<Type::complex> complex_data;
    std::vector<Type::real>    real_data;

    size_t rows() const { return shape.size() >= 2 ? shape[shape.size() - 2] : ( shape.empty() ? 0 : 1 ); }
    size_t cols() const { return shape.empty() ? 0 : shape.back(); }
    size_t elements() const {
        size_t n = 1;
        for ( auto s : shape ) n *= s;
        return n;
    }
};

// Read a NumPy .npy payload from a byte range (the memory form of the file
// handler's text-only loader). Handles v1.0/v2.0/v3.0 headers, little / big /
// native endianness, complex (c8/c16), real (f4/f8) and integer (i1..u8)
// dtypes, and converts Fortran-order input to row-major. Returns false and sets
// `error` on any malformed input.
//
// `accept_phoenix` additionally accepts PHOENIX's own `.ash` binary container,
// which is the same header layout under the 7-byte magic "\x93PHOENIX" (see
// create_binary_header). This is what lets the file-init layer round-trip the
// formats the solver writes (subplan 04). Default false keeps the strict .npy
// behaviour for every existing caller.
inline bool parse_numpy( const std::vector<char>& bytes, NumPyArray& out, std::string& error,
                         bool accept_phoenix = false ) {
    out = NumPyArray{};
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

    const std::string descr = read_quoted( "'descr'" );
    if ( descr.size() < 2 ) {
        error = "npy header missing descr";
        return false;
    }

    // shape: "(a, b, ...)" after "'shape'".
    bool fortran = false;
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
                if ( pos < hdr.size() && hdr[pos] == 'T' ) fortran = true;
            }
        }
    }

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

// save_matlab4: Complex version
//
// We assume the input `data` may be interleaved or not, but we flatten to
// separate real block + separate imaginary block in column-major order.
// That is how MATLAB v4 expects complex data: real block, then imag block.

inline void save_matlab4_complex( std::ofstream& fstream, const std::string& var_name, const std::vector<Type::complex>& data, size_t rows, size_t cols ) {
    assert( fstream.is_open() && "Could not open file for writing in save_matlab4 (complex)." );

    // 1) 128‑byte descriptive text header
    {
        char header[128];
        std::memset( header, 0, 128 );
        const char* text = "MATLAB 4.0 MAT-file, Created by PHOENIX::Output (complex)";
        std::memcpy( header, text, std::min<size_t>( std::strlen( text ), 127 ) );
        fstream.write( header, 128 );
    }

    // 2) Array header
    MatlabV4ArrayHeader array_header;
    array_header.type = 0; // 0 => double
    array_header.mrows = static_cast<int32_t>( rows );
    array_header.ncols = static_cast<int32_t>( cols );
    array_header.imagf = 1; // 1 => complex
    array_header.namelen = static_cast<int32_t>( var_name.size() + 1 );

    fstream.write( reinterpret_cast<const char*>( &array_header ), sizeof( array_header ) );

    // 3) Write the variable name (null‑terminated)
    fstream.write( var_name.c_str(), var_name.size() + 1 );

    // 4) Flatten real & imag parts separately, then reorder each in column-major
    //    so that MATLAB sees them as the correct shape.
    //    We'll reuse flatten_complex_data() to get real+imag as separate blocks
    //    in a single vector, then split them again for column-major reordering.
    const size_t N = rows * cols;
    const std::vector<Type::real> flat_interleaved = flatten_complex_data( data, /*interleaved=*/false );
    // The above `false` means [all reals..., all imags...].
    // Reals occupy flat_interleaved[0 .. N-1]
    // Imags occupy flat_interleaved[N .. 2N-1]

    std::vector<Type::real> real_data( N ), imag_data( N );
    for ( size_t i = 0; i < N; ++i ) {
        real_data[i] = flat_interleaved[i];
        imag_data[i] = flat_interleaved[N + i];
    }

    // Now reorder to column-major:
    std::vector<Type::real> real_col = rowMajorToColMajor( real_data, rows, cols );
    std::vector<Type::real> imag_col = rowMajorToColMajor( imag_data, rows, cols );

    // 5) Write real block
    fstream.write( reinterpret_cast<const char*>( real_col.data() ), real_col.size() * sizeof( Type::real ) );

    // 6) Write imaginary block
    fstream.write( reinterpret_cast<const char*>( imag_col.data() ), imag_col.size() * sizeof( Type::real ) );
}

} // namespace PHOENIX::simple_binary
