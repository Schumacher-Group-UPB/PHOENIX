/**
 * @file series.cpp
 * @brief Time-series accumulation for tracked-point and tracked-cut readouts.
 */

#include "analysis/series.hpp"

#include <algorithm>

namespace PHOENIX::Analysis {

void PointSeries::componentSamples( unsigned comp, int n, std::vector<float>& re_out,
                                    std::vector<float>& im_out, bool& complex_input ) const {
    re_out.clear();
    im_out.clear();
    complex_input = false;
    const size_t take  = std::min<size_t>( (size_t)std::max( 1, n ), times.size() );
    const int    start = (int)times.size() - (int)take;

    auto fill = [&]( const std::deque<float>& src ) {
        re_out.reserve( take );
        for ( int i = start; i < (int)times.size(); ++i ) re_out.push_back( src[i] );
    };

    if ( comp == SER_ABS2 ) {
        fill( values_abs );
        for ( float& x : re_out ) x *= x;
    } else if ( comp == SER_RE ) {
        fill( values_re );
    } else if ( comp == SER_IM ) {
        fill( values_im );
    } else if ( comp == SER_ARG ) {
        fill( values_arg );
    } else if ( comp == SER_Z ) {
        re_out.reserve( take );
        im_out.reserve( take );
        for ( int i = start; i < (int)times.size(); ++i ) {
            re_out.push_back( values_re[i] );
            im_out.push_back( values_im[i] );
        }
        complex_input = true;
    } else {
        fill( values_abs );
    }
}

float PointSeries::meanDt() const {
    if ( times.size() >= 2 )
        return ( times.back() - times.front() ) / (float)( (int)times.size() - 1 );
    return 0.f;
}

int CutSeries::windowFrames( int hist_window, int* offset ) const {
    const int n = std::min( hist_window, (int)times.size() );
    *offset     = (int)times.size() - n;
    return n;
}

}
