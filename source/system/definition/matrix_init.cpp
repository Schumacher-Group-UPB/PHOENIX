// C1 subplan 04 — layered matrix initialization + file read/interpolation.
//
// Host-only and backend-neutral. See include/system/definition/matrix_init.hpp.

#include "system/definition/matrix_init.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "misc/simple_binary.hpp"

namespace PHOENIX::System {

namespace {

std::string lowerExtension( const std::string& path ) {
    const std::size_t dot = path.find_last_of( '.' );
    if ( dot == std::string::npos ) return {};
    std::string ext = path.substr( dot + 1 );
    for ( char& c : ext ) c = (char)std::tolower( (unsigned char)c );
    return ext;
}

bool readWholeFile( const std::string& path, std::vector<char>& bytes, std::string& error ) {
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

// Text form: `# SIZE <cols> <rows> ...` then rows of real values, and (for a
// complex matrix) rows of imaginary values. Mirrors outputMatrixToFile().
bool loadTextMatrix( const std::string& path, MatrixFileData& out, std::string& error ) {
    std::ifstream in( path );
    if ( !in.is_open() ) {
        error = "unable to open '" + path + "'";
        return false;
    }
    std::string line;
    if ( !std::getline( in, line ) ) {
        error = "'" + path + "' is empty";
        return false;
    }
    // Header: "# SIZE <cols> <rows> ...". Accept a leading '#' token.
    std::istringstream header( line );
    std::string t0, t1;
    std::size_t cols = 0, rows = 0;
    if ( !( header >> t0 >> t1 >> cols >> rows ) || cols == 0 || rows == 0 ) {
        // A headerless text file is still accepted: infer the shape as one row.
        in.clear();
        in.seekg( 0, std::ios::beg );
        std::vector<Type::real> values;
        Type::real v;
        while ( in >> v ) values.push_back( v );
        if ( values.empty() ) {
            error = "text matrix '" + path + "' has no values";
            return false;
        }
        out.rows = 1;
        out.cols = values.size();
        out.complex = false;
        out.rdata = std::move( values );
        return true;
    }

    const std::size_t n = cols * rows;
    std::vector<Type::real> values;
    values.reserve( n * 2 );
    Type::real v;
    while ( in >> v ) values.push_back( v );
    if ( values.size() < n ) {
        error = "text matrix '" + path + "' is truncated";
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

} // namespace

bool loadMatrixFile( const std::string& path, MatrixFileData& out, std::string& error ) {
    out = MatrixFileData{};
    const std::string ext = lowerExtension( path );
    if ( ext == "npy" || ext == "ash" ) {
        std::vector<char> bytes;
        if ( !readWholeFile( path, bytes, error ) ) return false;
        Output::NumPyArray arr;
        if ( !Output::parse_numpy( bytes, arr, error, /*accept_phoenix=*/true ) ) return false;
        out.rows = arr.rows();
        out.cols = arr.cols();
        out.complex = arr.complex;
        out.cdata = std::move( arr.complex_data );
        out.rdata = std::move( arr.real_data );
        if ( out.rows * out.cols == 0 ) {
            error = "matrix file '" + path + "' has an empty shape";
            return false;
        }
        return true;
    }
    if ( ext == "txt" || ext.empty() ) {
        return loadTextMatrix( path, out, error );
    }
    error = "unsupported matrix file extension '." + ext + "' (expected npy, ash or txt)";
    return false;
}

void resampleBilinear( const MatrixFileData& src, MatrixBufferView dst, std::size_t dst_cols ) {
    if ( !dst.valid() || src.rows == 0 || src.cols == 0 || dst_cols == 0 ) return;
    const std::size_t dst_rows = dst.count / dst_cols;

    auto srcComplex = [&]( std::size_t r, std::size_t c ) -> Type::complex {
        return src.cdata[r * src.cols + c];
    };
    auto srcReal = [&]( std::size_t r, std::size_t c ) -> Type::real {
        return src.rdata[r * src.cols + c];
    };

    // Same shape: copy straight through (exact, no interpolation error).
    if ( src.rows == dst_rows && src.cols == dst_cols ) {
        if ( dst.complex ) {
            if ( src.complex ) {
                for ( std::size_t i = 0; i < dst.count; ++i ) dst.cptr[i] = src.cdata[i];
            } else {
                for ( std::size_t i = 0; i < dst.count; ++i )
                    dst.cptr[i] = Type::complex( src.rdata[i], Type::real( 0 ) );
            }
        } else {
            for ( std::size_t i = 0; i < dst.count; ++i )
                dst.rptr[i] = src.complex ? src.cdata[i].real() : src.rdata[i];
        }
        return;
    }

    // Map destination cell centres onto source coordinates and bilinearly blend.
    const double scale_r = ( dst_rows > 1 && src.rows > 1 ) ? (double)( src.rows - 1 ) / (double)( dst_rows - 1 ) : 0.0;
    const double scale_c = ( dst_cols > 1 && src.cols > 1 ) ? (double)( src.cols - 1 ) / (double)( dst_cols - 1 ) : 0.0;
    for ( std::size_t dr = 0; dr < dst_rows; ++dr ) {
        const double fr = (double)dr * scale_r;
        const std::size_t r0 = std::min( (std::size_t)fr, src.rows - 1 );
        const std::size_t r1 = std::min( r0 + 1, src.rows - 1 );
        const double wr = fr - (double)r0;
        for ( std::size_t dc = 0; dc < dst_cols; ++dc ) {
            const double fc = (double)dc * scale_c;
            const std::size_t c0 = std::min( (std::size_t)fc, src.cols - 1 );
            const std::size_t c1 = std::min( c0 + 1, src.cols - 1 );
            const double wc = fc - (double)c0;
            const std::size_t di = dr * dst_cols + dc;
            if ( dst.complex ) {
                Type::complex v00 = src.complex ? srcComplex( r0, c0 ) : Type::complex( srcReal( r0, c0 ), 0 );
                Type::complex v01 = src.complex ? srcComplex( r0, c1 ) : Type::complex( srcReal( r0, c1 ), 0 );
                Type::complex v10 = src.complex ? srcComplex( r1, c0 ) : Type::complex( srcReal( r1, c0 ), 0 );
                Type::complex v11 = src.complex ? srcComplex( r1, c1 ) : Type::complex( srcReal( r1, c1 ), 0 );
                const Type::complex top = v00 * ( 1.0 - wc ) + v01 * wc;
                const Type::complex bot = v10 * ( 1.0 - wc ) + v11 * wc;
                dst.cptr[di] = top * ( 1.0 - wr ) + bot * wr;
            } else {
                const Type::real v00 = src.complex ? srcComplex( r0, c0 ).real() : srcReal( r0, c0 );
                const Type::real v01 = src.complex ? srcComplex( r0, c1 ).real() : srcReal( r0, c1 );
                const Type::real v10 = src.complex ? srcComplex( r1, c0 ).real() : srcReal( r1, c0 );
                const Type::real v11 = src.complex ? srcComplex( r1, c1 ).real() : srcReal( r1, c1 );
                const Type::real top = v00 * ( 1.0 - wc ) + v01 * wc;
                const Type::real bot = v10 * ( 1.0 - wc ) + v11 * wc;
                dst.rptr[di] = top * ( 1.0 - wr ) + bot * wr;
            }
        }
    }
}

namespace {

// Deterministic splitmix64-based host RNG for `random` init layers. Reproducible
// for a given seed, independent of <random> implementation details.
struct HostRng {
    std::uint64_t state;
    explicit HostRng( std::uint64_t seed ) : state( seed + 0x9E3779B97F4A7C15ull ) {}
    std::uint64_t next() {
        std::uint64_t z = ( state += 0x9E3779B97F4A7C15ull );
        z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
        z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBull;
        return z ^ ( z >> 31 );
    }
    double uniform01() { return (double)( next() >> 11 ) * ( 1.0 / 9007199254740992.0 ); }
    double gaussian() {
        const double u1 = std::max( uniform01(), 1e-12 );
        const double u2 = uniform01();
        return std::sqrt( -2.0 * std::log( u1 ) ) * std::cos( 2.0 * 3.14159265358979323846 * u2 );
    }
};

void fillDefault( MatrixBufferView dst, const std::string& text ) {
    const Type::real value = (Type::real)std::strtod( text.c_str(), nullptr );
    if ( dst.complex ) {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.cptr[i] = Type::complex( value, 0 );
    } else {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.rptr[i] = value;
    }
}

void fillEmpty( MatrixBufferView dst ) {
    if ( dst.complex ) {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.cptr[i] = Type::complex( 0, 0 );
    } else {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.rptr[i] = Type::real( 0 );
    }
}

void fillRandom( MatrixBufferView dst, const InitLayer& layer, const InitLayerContext& ctx ) {
    const bool gaussian = ( layer.arg == "gaussian" || layer.arg == "gauss" );
    HostRng rng( (std::uint64_t)ctx.seed + (std::uint64_t)layer.line * 2654435761ull );
    const Type::real amp = ctx.random_amplitude;
    if ( dst.complex ) {
        for ( std::size_t i = 0; i < dst.count; ++i ) {
            const double re = gaussian ? rng.gaussian() : ( rng.uniform01() * 2.0 - 1.0 );
            const double im = gaussian ? rng.gaussian() : ( rng.uniform01() * 2.0 - 1.0 );
            dst.cptr[i] = Type::complex( (Type::real)( re * amp ), (Type::real)( im * amp ) );
        }
    } else {
        for ( std::size_t i = 0; i < dst.count; ++i ) {
            const double v = gaussian ? rng.gaussian() : ( rng.uniform01() * 2.0 - 1.0 );
            dst.rptr[i] = (Type::real)( v * amp );
        }
    }
}

} // namespace

bool applyInitLayers( const std::vector<InitLayer>& layers, MatrixBufferView dst,
                      const InitLayerContext& ctx, std::string& error ) {
    if ( !dst.valid() ) {
        error = "init target buffer is invalid";
        return false;
    }
    for ( const InitLayer& layer : layers ) {
        switch ( layer.kind ) {
            case InitKind::Default:
                fillDefault( dst, layer.arg );
                break;
            case InitKind::Empty:
                fillEmpty( dst );
                break;
            case InitKind::Random:
                fillRandom( dst, layer, ctx );
                break;
            case InitKind::Envelope: {
                if ( !ctx.envelope ) {
                    error = "envelope init layer '" + layer.arg + "' but no envelope evaluator is bound";
                    return false;
                }
                if ( !ctx.envelope( layer.arg, dst, error ) ) return false;
                break;
            }
            case InitKind::Copy: {
                if ( !ctx.source ) {
                    error = "copy init layer '" + layer.arg + "' but no source resolver is bound";
                    return false;
                }
                MatrixBufferView src;
                if ( !ctx.source( layer.arg, src, error ) ) return false;
                if ( !src.valid() || src.count != dst.count ) {
                    error = "copy init layer '" + layer.arg + "' size mismatch";
                    return false;
                }
                if ( dst.complex && src.complex ) {
                    std::memcpy( dst.cptr, src.cptr, dst.count * sizeof( Type::complex ) );
                } else if ( dst.complex && !src.complex ) {
                    for ( std::size_t i = 0; i < dst.count; ++i )
                        dst.cptr[i] = Type::complex( src.rptr[i], Type::real( 0 ) );
                } else if ( !dst.complex && src.complex ) {
                    for ( std::size_t i = 0; i < dst.count; ++i ) dst.rptr[i] = src.cptr[i].real();
                } else {
                    std::memcpy( dst.rptr, src.rptr, dst.count * sizeof( Type::real ) );
                }
                break;
            }
            case InitKind::File: {
                MatrixFileData file;
                if ( !loadMatrixFile( layer.arg, file, error ) ) return false;
                // The destination columns define the sim-grid shape; a same-shape
                // file is copied verbatim, anything else is bilinearly resampled.
                resampleBilinear( file, dst, ctx.N_c > 0 ? (std::size_t)ctx.N_c : file.cols );
                break;
            }
        }
    }
    return true;
}

} // namespace PHOENIX::System
