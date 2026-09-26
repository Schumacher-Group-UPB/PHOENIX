#include "analysis/topology.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <unordered_map>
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

    // Bilinear sample of the field at a physical point. Nearest-neighbour
    // sampling collapses many loop samples onto the same few cells for a small
    // refinement circle, which aliases the phase of a strong core (|m| > 1) and
    // reports the wrong charge; interpolating keeps the phase continuous.
    const auto sample = [&]( double x, double y ) -> Type::complex {
        const double fx = ( x - f.x0 ) / f.dx;
        const double fy = ( y - f.y0 ) / f.dy;
        const long   c0 = (long)std::floor( fx );
        const long   r0 = (long)std::floor( fy );
        const double tx = fx - (double)c0;
        const double ty = fy - (double)r0;
        const auto   get = [&]( long c, long r ) -> Type::complex {
            c = std::clamp( c, 0L, (long)f.n_c - 1 );
            r = std::clamp( r, 0L, (long)f.n_r - 1 );
            return f.data[(std::size_t)r * (std::size_t)f.n_c + (std::size_t)c];
        };
        const Type::complex v00 = get( c0, r0 );
        const Type::complex v10 = get( c0 + 1, r0 );
        const Type::complex v01 = get( c0, r0 + 1 );
        const Type::complex v11 = get( c0 + 1, r0 + 1 );
        const Type::complex a = v00 * ( 1.0 - tx ) + v10 * tx;
        const Type::complex b = v01 * ( 1.0 - tx ) + v11 * tx;
        return a * ( 1.0 - ty ) + b * ty;
    };

    for ( int i = 0; i < n_pts; ++i ) {
        const double theta = kTwoPi * (double)i / (double)n_pts;
        psi[(std::size_t)i] = sample( cx + radius * std::cos( theta ),
                                      cy + radius * std::sin( theta ) );
    }

    double total = 0.0;
    for ( int i = 0; i < n_pts; ++i ) {
        const int prev = ( i == 0 ) ? n_pts - 1 : i - 1;
        total += std::arg( psi[(std::size_t)i] * std::conj( psi[(std::size_t)prev] ) );
    }
    return (int)std::llround( total / kTwoPi );
}

std::vector<Vortex> findVortices( const TopologyField& f, int min_radius, double threshold,
                                  double min_dip, bool require_local_min, int min_size ) {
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

    // Local-minimum mask of the amplitude field: a cell is a local minimum when
    // it is no higher than any neighbour and strictly lower than at least one.
    // Flat regions have no such cell, so requiring the core corner to be one
    // rejects their phase noise while keeping every true (dipping) core.
    std::vector<char> local_min( stride * (std::size_t)nr, 0 );
    for ( int i = 0; i < nr; ++i ) {
        for ( int j = 0; j < nc; ++j ) {
            const double a = amp[(std::size_t)i * stride + (std::size_t)j];
            bool lower = false, higher = false;
            for ( int di = -1; di <= 1; ++di ) {
                for ( int dj = -1; dj <= 1; ++dj ) {
                    if ( di == 0 && dj == 0 ) continue;
                    const int ni = i + di, nj = j + dj;
                    if ( ni < 0 || nj < 0 || ni >= nr || nj >= nc ) continue;
                    const double b = amp[(std::size_t)ni * stride + (std::size_t)nj];
                    if ( b < a ) lower = true;
                    if ( b > a ) higher = true;
                }
            }
            local_min[(std::size_t)i * stride + (std::size_t)j] = ( higher && !lower ) ? 1 : 0;
        }
    }
    const auto isLocalMin = [&]( int c, int r ) {
        return local_min[(std::size_t)r * stride + (std::size_t)c] != 0;
    };

    const int r = std::max( 0, min_radius );
    const auto col_x = [&]( int j ) { return f.x0 + (double)j * f.dx; };
    const auto row_y = [&]( int i ) { return f.y0 + (double)i * f.dy; };

    // Nearest-cell amplitude lookup, used by the optional core-dip check.
    const auto ampAt = [&]( double x, double y ) {
        const long ix = std::lround( ( x - f.x0 ) / f.dx );
        const long iy = std::lround( ( y - f.y0 ) / f.dy );
        if ( ix < 0 || iy < 0 || ix >= nc || iy >= nr ) return 0.0;
        return amp[(std::size_t)iy * stride + (std::size_t)ix];
    };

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

            const double a00 = amp[(std::size_t)i * stride + (std::size_t)j];
            const double a01 = amp[(std::size_t)i * stride + (std::size_t)( j + 1 )];
            const double a10 = amp[(std::size_t)( i + 1 ) * stride + (std::size_t)j];
            const double a11 = amp[(std::size_t)( i + 1 ) * stride + (std::size_t)( j + 1 )];
            const double a_min = std::min( std::min( a00, a01 ), std::min( a10, a11 ) );
            if ( threshold > 0.0 && a_min >= threshold ) continue;
            if ( require_local_min ) {
                const bool lm = ( a00 == a_min && isLocalMin( j, i ) )
                             || ( a01 == a_min && isLocalMin( j + 1, i ) )
                             || ( a10 == a_min && isLocalMin( j, i + 1 ) )
                             || ( a11 == a_min && isLocalMin( j + 1, i + 1 ) );
                if ( !lm ) continue;
            }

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

                const double a00 = amp[(std::size_t)i * stride + (std::size_t)j];
                const double a02 = amp[(std::size_t)i * stride + (std::size_t)( j + 2 )];
                const double a20 = amp[(std::size_t)( i + 2 ) * stride + (std::size_t)j];
                const double a22 = amp[(std::size_t)( i + 2 ) * stride + (std::size_t)( j + 2 )];
                const double a_min = std::min( std::min( a00, a02 ), std::min( a20, a22 ) );
                if ( threshold > 0.0 && a_min >= threshold ) continue;
                if ( require_local_min ) {
                    const bool lm = ( a00 == a_min && isLocalMin( j, i ) )
                                 || ( a02 == a_min && isLocalMin( j + 2, i ) )
                                 || ( a20 == a_min && isLocalMin( j, i + 2 ) )
                                 || ( a22 == a_min && isLocalMin( j + 2, i + 2 ) );
                    if ( !lm ) continue;
                }

                candidates.push_back( Candidate{ col_x( j + 1 ), row_y( i + 1 ), a_min } );
            }
        }
    }

    if ( candidates.empty() ) return {};

    // Defensive cap: a degenerate field (e.g. a heavily oscillating real part)
    // can mark almost every cell as a candidate. The clustering below is linear,
    // but the per-cluster winding refinement is not free; refuse rather than
    // stall a live GUI frame.
    if ( candidates.size() > 200000 ) return {};

    const double radius = 2.0 * std::max( std::abs( f.dx ), std::abs( f.dy ) );
    const double link = 2.5 * std::max( std::abs( f.dx ), std::abs( f.dy ) );

    const std::size_t n = candidates.size();
    std::vector<Vortex> out;

    // Spatial-hash union-find clustering: bucket candidates into cells of side
    // `link` and only compare within the 3x3 neighbourhood. This is near-linear
    // for the sparse core / zero-line candidates a topology field yields, unlike
    // the all-pairs O(K^2) scan that stalled on real-component (`re`) fields.
    const auto cell_of = [&]( double v ) { return (long long)std::floor( v / link ); };
    const auto key_of  = []( long long gx, long long gy ) {
        return ( (std::uint64_t)(std::uint32_t)gx << 32 ) | (std::uint64_t)(std::uint32_t)gy;
    };
    std::unordered_map<std::uint64_t, std::vector<int>> buckets;
    buckets.reserve( n * 2 );
    for ( std::size_t i = 0; i < n; ++i )
        buckets[key_of( cell_of( candidates[i].x ), cell_of( candidates[i].y ) )].push_back( (int)i );

    std::vector<int> parent( n );
    for ( std::size_t i = 0; i < n; ++i ) parent[i] = (int)i;
    const std::function<int( int )> find = [&]( int a ) {
        while ( parent[(std::size_t)a] != a ) {
            parent[(std::size_t)a] = parent[(std::size_t)parent[(std::size_t)a]];
            a = parent[(std::size_t)a];
        }
        return a;
    };
    const auto unite = [&]( int a, int b ) {
        a = find( a ); b = find( b );
        if ( a != b ) parent[(std::size_t)b] = a;
    };

    for ( std::size_t i = 0; i < n; ++i ) {
        const long long gx = cell_of( candidates[i].x ), gy = cell_of( candidates[i].y );
        for ( long long dx = -1; dx <= 1; ++dx ) {
            for ( long long dy = -1; dy <= 1; ++dy ) {
                const auto it = buckets.find( key_of( gx + dx, gy + dy ) );
                if ( it == buckets.end() ) continue;
                for ( const int j : it->second ) {
                    if ( (std::size_t)j <= i ) continue;
                    if ( std::hypot( candidates[(std::size_t)j].x - candidates[i].x,
                                     candidates[(std::size_t)j].y - candidates[i].y ) <= link )
                        unite( (int)i, j );
                }
            }
        }
    }

    std::unordered_map<int, std::vector<int>> groups;
    for ( std::size_t i = 0; i < n; ++i ) groups[find( (int)i )].push_back( (int)i );

    for ( const auto& kv : groups ) {
        const auto& members = kv.second;
        double      sx = 0.0, sy = 0.0;
        double      a_min = candidates[(std::size_t)members.front()].amp;
        double      x_lo = candidates[(std::size_t)members.front()].x, x_hi = x_lo;
        double      y_lo = candidates[(std::size_t)members.front()].y, y_hi = y_lo;
        for ( const int m : members ) {
            const Candidate& c = candidates[(std::size_t)m];
            sx += c.x;
            sy += c.y;
            a_min = std::min( a_min, c.amp );
            x_lo = std::min( x_lo, c.x ); x_hi = std::max( x_hi, c.x );
            y_lo = std::min( y_lo, c.y ); y_hi = std::max( y_hi, c.y );
        }
        if ( min_size > 0 ) {
            const double cell = std::max( std::abs( f.dx ), std::abs( f.dy ) );
            const double span = ( cell > 0.0 )
                ? std::max( x_hi - x_lo, y_hi - y_lo ) / cell + 1.0
                : 1.0;
            if ( (int)std::floor( span ) < min_size ) continue;
        }
        const double mx = sx / (double)members.size();
        const double my = sy / (double)members.size();

        const int q = windingNumber( f, mx, my, radius );
        if ( q == 0 ) continue;

        if ( min_dip > 0.0 ) {
            // Reject flat-region phase noise: a genuine core dips well below the
            // amplitude of the ring around it; noise does not.
            const double ring_r = 6.0 * std::max( std::abs( f.dx ), std::abs( f.dy ) );
            double       sum = 0.0;
            constexpr int kRing = 16;
            for ( int k = 0; k < kRing; ++k ) {
                const double th = kTwoPi * (double)k / (double)kRing;
                sum += ampAt( mx + ring_r * std::cos( th ), my + ring_r * std::sin( th ) );
            }
            const double ring_mean = sum / (double)kRing;
            if ( ring_mean > 0.0 && a_min >= min_dip * ring_mean ) continue;
        }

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
