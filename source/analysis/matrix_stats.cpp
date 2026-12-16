/**
 * @file matrix_stats.cpp
 * @brief Strided matrix statistics scanning and envelope temporal sums.
 */

#include "analysis/matrix_stats.hpp"

#include <algorithm>
#include <cmath>

namespace PHOENIX::Analysis {

bool scanMatrixStats( const Type::complex* complex_data, const Type::real* real_data,
                      size_t n, MatrixStatsFrame& out ) {
    if ( !complex_data && !real_data ) {
        out = MatrixStatsFrame{};
        return false;
    }

    const size_t st = std::max<size_t>( 1, n / ( 128u * 128u ) );

    double max_abs = 0.0, max_abs2 = 0.0;
    double min_re = 0.0, max_re = 0.0, min_im = 0.0, max_im = 0.0, sum_abs = 0.0;
    size_t cnt = 0;
    bool   first = true;

    auto visit = [&]( double re, double im ) {
        const double a2 = re * re + im * im;
        const double a  = std::sqrt( a2 );
        if ( first ) {
            max_abs = a; max_abs2 = a2;
            min_re = max_re = re; min_im = max_im = im;
            first = false;
        } else {
            max_abs  = std::max( max_abs,  a );
            max_abs2 = std::max( max_abs2, a2 );
            min_re   = std::min( min_re, re ); max_re = std::max( max_re, re );
            min_im   = std::min( min_im, im ); max_im = std::max( max_im, im );
        }
        sum_abs += a;
        ++cnt;
    };

    if ( complex_data ) {
        for ( size_t k = 0; k < n; k += st )
            visit( (double)Math::real( complex_data[k] ), (double)Math::imag( complex_data[k] ) );
    } else {
        for ( size_t k = 0; k < n; k += st )
            visit( (double)real_data[k], 0.0 );
    }
    if ( cnt == 0 ) { out = MatrixStatsFrame{}; return false; }

    out.valid    = true;
    out.max_abs  = max_abs;
    out.max_abs2 = max_abs2;
    out.min_re   = min_re; out.max_re = max_re;
    out.min_im   = min_im; out.max_im = max_im;
    out.mean_abs = sum_abs / (double)cnt;
    return true;
}

void envelopeSums( const Type::complex* temporal, size_t n,
                   float* out_abs, float* out_re, float* out_im ) {
    float s_abs = 0.f, s_re = 0.f, s_im = 0.f;
    for ( size_t i = 0; i < n; ++i ) {
        s_abs += (float)std::sqrt( (double)Math::abs2( temporal[i] ) );
        s_re  += (float)Math::real( temporal[i] );
        s_im  += (float)Math::imag( temporal[i] );
    }
    if ( out_abs ) *out_abs = s_abs;
    if ( out_re )  *out_re  = s_re;
    if ( out_im )  *out_im  = s_im;
}

void MatrixStatsSeries::push( float t, const MatrixStatsFrame& f ) {
    if ( !f.valid ) return;
    times.push_back( t );
    max_abs.push_back( (float)f.max_abs );
    max_abs2.push_back( (float)f.max_abs2 );
    min_re.push_back( (float)f.min_re ); max_re.push_back( (float)f.max_re );
    min_im.push_back( (float)f.min_im ); max_im.push_back( (float)f.max_im );
    mean_abs.push_back( (float)f.mean_abs );
    trimTo( kMaxHist );
}

void MatrixStatsSeries::trimTo( int cap ) {
    const size_t c = (size_t)std::max( 10, cap );
    auto t = [&]( std::deque<float>& q ) { while ( q.size() > c ) q.pop_front(); };
    t( times ); t( max_abs ); t( max_abs2 ); t( min_re ); t( max_re );
    t( min_im ); t( max_im ); t( mean_abs );
}

void MatrixStatsSeries::clear() {
    times.clear(); max_abs.clear(); max_abs2.clear();
    min_re.clear(); max_re.clear(); min_im.clear(); max_im.clear(); mean_abs.clear();
}

}
