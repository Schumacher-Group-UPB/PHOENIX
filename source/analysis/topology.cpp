#include "analysis/topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace PHOENIX::Analysis {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;
constexpr double kTwoPi = 2.0 * kPi;

/** @brief Wrap a phase difference into (-pi, pi]. */
inline double wrapPi( double a ) {
    const double r = std::fmod( a + kPi, kTwoPi );
    return ( r < 0.0 ? r + kTwoPi : r ) - kPi;
}

/** @brief Vortex candidate before transitive clustering. */
struct Candidate {
    double x = 0.0;
    double y = 0.0;
    double amp = 0.0;
};

} // namespace

int windingNumber( const TopologyField& f, double cx, double cy, double radius ) {
    if ( !f.valid() || radius <= 0.0 ) return 0;

    double step = 0.5 * std::min( std::abs( f.dx ), std::abs( f.dy ) );
    if ( step <= 0.0 ) step = 1.0;

    const int n_pts = std::max( 64, (int)std::ceil( kTwoPi * radius / step ) );
    std::vector<Type::complex> psi( (std::size_t)n_pts );

    for ( int i = 0; i < n_pts; ++i ) {
        const double theta = kTwoPi * (double)i / (double)n_pts;
        const double xs = cx + radius * std::cos( theta );
        const double ys = cy + radius * std::sin( theta );
        long ix = std::lround( ( xs - f.x0 ) / f.dx );
        long iy = std::lround( ( ys - f.y0 ) / f.dy );
        ix = std::clamp( ix, 0L, (long)f.n_c - 1 );
        iy = std::clamp( iy, 0L, (long)f.n_r - 1 );
        psi[(std::size_t)i] = f.at( (int)ix, (int)iy );
    }

    double total = 0.0;
    for ( int i = 0; i < n_pts; ++i ) {
        const int prev = ( i == 0 ) ? n_pts - 1 : i - 1;
        total += std::arg( psi[(std::size_t)i] * std::conj( psi[(std::size_t)prev] ) );
    }
    return (int)std::llround( total / kTwoPi );
}

std::vector<Vortex> findVortices( const TopologyField& f, int min_radius, double threshold ) {
    if ( !f.valid() ) return {};

    const int nc = f.n_c;
    const int nr = f.n_r;
    const std::size_t stride = (std::size_t)nc;

    std::vector<double> phase( stride * (std::size_t)nr );
    std::vector<double> amp( stride * (std::size_t)nr );
    for ( int i = 0; i < nr; ++i ) {
        for ( int j = 0; j < nc; ++j ) {
            const Type::complex& v = f.at( j, i );
            phase[(std::size_t)i * stride + (std::size_t)j] = std::arg( v );
            amp[(std::size_t)i * stride + (std::size_t)j] = std::abs( v );
        }
    }

    const int r = std::max( 0, min_radius );
    const auto col_x = [&]( int j ) { return f.x0 + (double)j * f.dx; };
    const auto row_y = [&]( int i ) { return f.y0 + (double)i * f.dy; };

    std::vector<Candidate> candidates;

    for ( int i = 0; i + 1 < nr; ++i ) {
        for ( int j = 0; j + 1 < nc; ++j ) {
            const double d1 = wrapPi( phase[(std::size_t)i * stride + (std::size_t)( j + 1 )]
                                     - phase[(std::size_t)i * stride + (std::size_t)j] );
            const double d2 = wrapPi( phase[(std::size_t)( i + 1 ) * stride + (std::size_t)( j + 1 )]
                                     - phase[(std::size_t)i * stride + (std::size_t)( j + 1 )] );
            const double d3 = wrapPi( phase[(std::size_t)( i + 1 ) * stride + (std::size_t)j]
                                     - phase[(std::size_t)( i + 1 ) * stride + (std::size_t)( j + 1 )] );
            const double d4 = wrapPi( phase[(std::size_t)i * stride + (std::size_t)j]
                                     - phase[(std::size_t)( i + 1 ) * stride + (std::size_t)j] );
            const int q_cell = (int)std::llround( ( d1 + d2 + d3 + d4 ) / kTwoPi );
            if ( q_cell == 0 ) continue;
            if ( i < r || j < r || i > nr - 2 - r || j > nc - 2 - r ) continue;

            const double a_min = std::min(
                std::min( amp[(std::size_t)i * stride + (std::size_t)j],
                          amp[(std::size_t)i * stride + (std::size_t)( j + 1 )] ),
                std::min( amp[(std::size_t)( i + 1 ) * stride + (std::size_t)j],
                          amp[(std::size_t)( i + 1 ) * stride + (std::size_t)( j + 1 )] ) );
            if ( threshold > 0.0 && a_min >= threshold ) continue;

            candidates.push_back( Candidate{ 0.5 * ( col_x( j ) + col_x( j + 1 ) ),
                                             0.5 * ( row_y( i ) + row_y( i + 1 ) ), a_min } );
        }
    }

    if ( nr >= 3 && nc >= 3 ) {
        for ( int i = 0; i + 2 < nr; ++i ) {
            for ( int j = 0; j + 2 < nc; ++j ) {
                const double a0 = phase[(std::size_t)i * stride + (std::size_t)j];
                const double b0 = phase[(std::size_t)i * stride + (std::size_t)( j + 2 )];
                const double c0 = phase[(std::size_t)( i + 2 ) * stride + (std::size_t)( j + 2 )];
                const double d0 = phase[(std::size_t)( i + 2 ) * stride + (std::size_t)j];
                const int q_node = (int)std::llround(
                    ( wrapPi( b0 - a0 ) + wrapPi( c0 - b0 ) + wrapPi( d0 - c0 )
                      + wrapPi( a0 - d0 ) ) / kTwoPi );
                if ( q_node == 0 ) continue;
                if ( i < r || j < r || i + 1 > nr - 2 - r || j + 1 > nc - 2 - r ) continue;

                const double a_min = std::min(
                    std::min( amp[(std::size_t)i * stride + (std::size_t)j],
                              amp[(std::size_t)i * stride + (std::size_t)( j + 2 )] ),
                    std::min( amp[(std::size_t)( i + 2 ) * stride + (std::size_t)j],
                              amp[(std::size_t)( i + 2 ) * stride + (std::size_t)( j + 2 )] ) );
                if ( threshold > 0.0 && a_min >= threshold ) continue;

                candidates.push_back( Candidate{ col_x( j + 1 ), row_y( i + 1 ), a_min } );
            }
        }
    }

    if ( candidates.empty() ) return {};

    const double radius = 2.0 * std::max( std::abs( f.dx ), std::abs( f.dy ) );
    const double link = 2.5 * std::max( std::abs( f.dx ), std::abs( f.dy ) );

    const std::size_t n = candidates.size();
    std::vector<char> used( n, 0 );
    std::vector<Vortex> out;

    for ( std::size_t start = 0; start < n; ++start ) {
        if ( used[start] ) continue;

        std::vector<std::size_t> members;
        std::vector<std::size_t> stack;
        stack.push_back( start );
        used[start] = 1;
        while ( !stack.empty() ) {
            const std::size_t idx = stack.back();
            stack.pop_back();
            members.push_back( idx );

            const double cxx = candidates[idx].x;
            const double cyy = candidates[idx].y;
            for ( std::size_t k = 0; k < n; ++k ) {
                if ( used[k] ) continue;
                if ( std::hypot( candidates[k].x - cxx, candidates[k].y - cyy ) <= link ) {
                    used[k] = 1;
                    stack.push_back( k );
                }
            }
        }

        double sx = 0.0, sy = 0.0;
        double a_min = candidates[members.front()].amp;
        for ( std::size_t m : members ) {
            sx += candidates[m].x;
            sy += candidates[m].y;
            a_min = std::min( a_min, candidates[m].amp );
        }
        const double mx = sx / (double)members.size();
        const double my = sy / (double)members.size();

        const int q = windingNumber( f, mx, my, radius );
        if ( q == 0 ) continue;
        out.push_back( Vortex{ mx, my, q, a_min } );
    }

    std::sort( out.begin(), out.end(), []( const Vortex& p, const Vortex& q ) {
        const int pa = std::abs( p.charge );
        const int qa = std::abs( q.charge );
        if ( pa != qa ) return pa > qa;
        if ( p.x != q.x ) return p.x < q.x;
        return p.y < q.y;
    } );

    return out;
}

} // namespace PHOENIX::Analysis
