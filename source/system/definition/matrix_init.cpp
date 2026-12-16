/**
 * @file matrix_init.cpp
 * @brief Applies a matrix's declared init layers to a host buffer.
 */

#include "system/definition/matrix_init.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#include "misc/matrix_io.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::System {

bool loadMatrixFile( const std::string& path, MatrixFileData& out, std::string& error ) {
    out = MatrixFileData{};
    const std::size_t dot = path.find_last_of( '.' );
    const std::string ext = dot == std::string::npos ? std::string() : Str::toLower( path.substr( dot + 1 ) );
    if ( !ext.empty() && ext != "npy" && ext != "ash" && ext != "txt" ) {
        error = "unsupported matrix file extension '." + ext + "' (expected npy, ash or txt)";
        return false;
    }
    Output::MatrixData matrix;
    if ( !Output::readMatrixFile( path, matrix, error ) ) return false;
    out.rows    = matrix.rows;
    out.cols    = matrix.cols;
    out.complex = matrix.complex;
    out.cdata   = std::move( matrix.cdata );
    out.rdata   = std::move( matrix.rdata );
    return true;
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

/**
 * @brief Deterministic splitmix64 host RNG behind `init random`.
 * Hand-rolled rather than `<random>` so a given seed reproduces the same matrix
 * across standard libraries.
 */
struct HostRng {
    std::uint64_t state; ///< Running splitmix64 state.
    /**
     * @brief Seeds the generator; the state starts at @p seed offset by the splitmix64 increment.
     * @param[in] seed [std::uint64_t] Seed for the generator state.
     */
    explicit HostRng( std::uint64_t seed ) : state( seed + 0x9E3779B97F4A7C15ull ) {}
    /**
     * @brief Next splitmix64 output.
     * @return [std::uint64_t] 64 uniformly distributed bits.
     */
    std::uint64_t next() {
        std::uint64_t z = ( state += 0x9E3779B97F4A7C15ull );
        z = ( z ^ ( z >> 30 ) ) * 0xBF58476D1CE4E5B9ull;
        z = ( z ^ ( z >> 27 ) ) * 0x94D049BB133111EBull;
        return z ^ ( z >> 31 );
    }
    /**
     * @brief Uniform draw in [0, 1).
     * @return [double] Value in [0, 1) with 53 bits of resolution.
     */
    double uniform01() { return (double)( next() >> 11 ) * ( 1.0 / 9007199254740992.0 ); }
    /**
     * @brief Standard normal draw via the Box-Muller transform.
     * @return [double] Value with zero mean and unit variance.
     */
    double gaussian() {
        const double u1 = std::max( uniform01(), 1e-12 );
        const double u2 = uniform01();
        return std::sqrt( -2.0 * std::log( u1 ) ) * std::cos( 2.0 * 3.14159265358979323846 * u2 );
    }
};

/**
 * @brief Fills `dst` with one scalar parsed from `text`.
 * @param[in] dst [MatrixBufferView] Host buffer to fill, complex or real according to its `complex` flag.
 * @param[in] text [const std::string&] Decimal scalar text; an unparsable string reads as 0.
 */
void fillDefault( MatrixBufferView dst, const std::string& text ) {
    const Type::real value = (Type::real)std::strtod( text.c_str(), nullptr );
    if ( dst.complex ) {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.cptr[i] = Type::complex( value, 0 );
    } else {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.rptr[i] = value;
    }
}

/**
 * @brief Zero-fills `dst`.
 * @param[in] dst [MatrixBufferView] Host buffer to fill, complex or real according to its `complex` flag.
 */
void fillEmpty( MatrixBufferView dst ) {
    if ( dst.complex ) {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.cptr[i] = Type::complex( 0, 0 );
    } else {
        for ( std::size_t i = 0; i < dst.count; ++i ) dst.rptr[i] = Type::real( 0 );
    }
}

/**
 * @brief Fills `dst` from the seeded host RNG.
 * The stream is keyed on the run seed mixed with the layer's source line, so two
 * `random` layers of one matrix never share a sequence.
 * @param[in] dst [MatrixBufferView] Host buffer to fill, complex or real according to its `complex` flag.
 * @param[in] layer [const InitLayer&] Init layer; its `arg` selects the distribution and its source line keys the RNG stream.
 * @param[in] ctx [const InitLayerContext&] Run seed and random amplitude.
 */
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

}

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
                resampleBilinear( file, dst, ctx.N_c > 0 ? (std::size_t)ctx.N_c : file.cols );
                break;
            }
        }
    }
    return true;
}

}
