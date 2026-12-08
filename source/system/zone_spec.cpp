/**
 * @file zone_spec.cpp
 * @brief Level coordinates, ring and nesting widths and the resolution of `pos` and `auto` zone requests.
 */

#include <algorithm>
#include <array>
#include <cmath>

#include "system/zone_spec.hpp"

namespace PHOENIX::Zones {

namespace {

/**
 * @brief Base cell spacing along an axis (`L / (N - 1)`; `L` for a single-cell axis).
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] axis [int] 0 for x, 1 for y.
 * @return [double] Spacing [mum].
 */
double baseSpacing( const GridSpec& grid, int axis ) {
    const int n = grid.cells( axis );
    return grid.length( axis ) / double( n > 1 ? n - 1 : 1 );
}

/**
 * @brief Snaps a physical interval outward to base cells.
 * Base cell `i` spans `[x_i - dx0/2, x_i + dx0/2)`; a boundary that sits on a cell edge up to rounding is not widened.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] axis [int] 0 for x, 1 for y.
 * @param[in] lo [double] Interval start [mum].
 * @param[in] hi [double] Interval end [mum].
 * @param[out] first [int&] First base cell.
 * @param[out] last [int&] One past the last base cell.
 */
void snapOutward( const GridSpec& grid, int axis, double lo, double hi, int& first, int& last ) {
    const double dx0 = baseSpacing( grid, axis );
    const double half = grid.length( axis ) / 2.0;
    const auto toCell = []( double u ) { return std::clamp( u, -1e9, 1e9 ); };
    first = int( std::floor( toCell( ( lo + half ) / dx0 + 0.5 ) + 1e-9 ) );
    last = int( std::ceil( toCell( ( hi + half ) / dx0 + 0.5 ) - 1e-9 ) );
    if ( last <= first ) last = first + 1;
}

/**
 * @brief Integer ceiling division for positive operands.
 * @param[in] a [int] Numerator.
 * @param[in] b [int] Denominator.
 * @return [int] `ceil(a / b)`.
 */
int ceilDiv( int a, int b ) { return ( a + b - 1 ) / b; }

/**
 * @brief Half-open base-cell rectangle per axis.
 */
using Rect = std::array<std::array<int, 2>, 2>;

/**
 * @brief Whether a rectangle has no area.
 * @param[in] r [const Rect&] Rectangle `{{x0, x1}, {y0, y1}}`.
 * @return [bool] true when either axis is empty.
 */
bool emptyRect( const Rect& r ) { return r[0][1] <= r[0][0] || r[1][1] <= r[1][0]; }

/**
 * @brief Builds the nested stack around one footprint.
 * The finest zone covers `pos +- request.core * width` snapped outward, then grown to `min_cells` or cut to `max_cells` per axis
 * around its centre; every coarser level grows by the nesting reserve plus `request.margin` base cells.
 * @param[in] fp [const EnvelopeFootprint&] Envelope term.
 * @param[in] request [const ZoneRequest&] The `auto` request: finest level and the `core`, `margin`, `min` and `max` options.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] ring [int] Ring width in level cells.
 * @param[out] stack [std::vector<Zone>&] Receives levels 1..k in ascending order (k < level when the stack was cut short).
 * @param[out] message [std::string&] Receives a warning text when the stack was clipped or dropped; it names every level that
 * differs from the wanted cells and says whether the finest zone still covers the envelope.
 */
void buildStack( const EnvelopeFootprint& fp, const ZoneRequest& request, const GridSpec& grid, int ring, std::vector<Zone>& stack,
                 std::string& message ) {
    const int level = request.level;
    const int d = nestingDistance( ring );
    std::vector<Rect> want( std::size_t( level ) + 1 );

    Rect finest{};
    const double centre[2] = { fp.x, fp.y };
    const double width[2] = { fp.wx, fp.wy };
    for ( int a = 0; a < 2; ++a ) {
        const double reach = request.core * width[a];
        snapOutward( grid, a, centre[a] - reach, centre[a] + reach, finest[a][0], finest[a][1] );
        int size = finest[a][1] - finest[a][0];
        if ( request.min_cells > 0 && size < request.min_cells ) {
            finest[a][0] -= ( request.min_cells - size ) / 2;
            finest[a][1] = finest[a][0] + request.min_cells;
        } else if ( request.max_cells > 0 && size > request.max_cells ) {
            finest[a][0] += ( size - request.max_cells ) / 2;
            finest[a][1] = finest[a][0] + request.max_cells;
        }
        if ( !grid.periodic( a ) ) {
            finest[a][0] = std::max( finest[a][0], 0 );
            finest[a][1] = std::min( finest[a][1], grid.cells( a ) );
        }
    }
    want[std::size_t( level )] = finest;
    for ( int l = level - 1; l >= 1; --l ) {
        const int grow = ceilDiv( d + 2, 1 << l ) + request.margin;
        Rect r = want[std::size_t( l + 1 )];
        for ( int a = 0; a < 2; ++a ) {
            r[a][0] -= grow;
            r[a][1] += grow;
            const int n = grid.cells( a );
            if ( grid.periodic( a ) ) {
                if ( r[a][1] - r[a][0] > n ) r[a][1] = r[a][0] + n;
            } else {
                r[a][0] = std::max( r[a][0], 0 );
                r[a][1] = std::min( r[a][1], n );
            }
        }
        want[std::size_t( l )] = r;
    }

    std::vector<Rect> got = want;
    for ( int a = 0; a < 2; ++a ) {
        if ( grid.periodic( a ) ) continue;
        got[1][a][0] = std::max( got[1][a][0], d );
        got[1][a][1] = std::min( got[1][a][1], grid.cells( a ) - d );
    }
    for ( int l = 2; l <= level; ++l ) {
        for ( int a = 0; a < 2; ++a ) {
            const Rect& parent = got[std::size_t( l - 1 )];
            if ( grid.periodic( a ) && parent[a][1] - parent[a][0] >= grid.cells( a ) ) continue;
            const int margin = ceilDiv( d, 1 << ( l - 1 ) );
            got[std::size_t( l )][a][0] = std::max( got[std::size_t( l )][a][0], parent[a][0] + margin );
            got[std::size_t( l )][a][1] = std::min( got[std::size_t( l )][a][1], parent[a][1] - margin );
        }
    }

    int kept = 0;
    std::string cuts;
    for ( int l = 1; l <= level; ++l ) {
        if ( emptyRect( got[std::size_t( l )] ) ) break;
        kept = l;
        const Rect& w = want[std::size_t( l )];
        const Rect& r = got[std::size_t( l )];
        if ( r != w )
            cuts += std::string( cuts.empty() ? "" : "; " ) + "x" + std::to_string( 1 << l ) + " wanted cells " + std::to_string( w[0][0] ) + " " +
                    std::to_string( w[1][0] ) + " " + std::to_string( w[0][1] ) + " " + std::to_string( w[1][1] ) + ", kept " + std::to_string( r[0][0] ) +
                    " " + std::to_string( r[1][0] ) + " " + std::to_string( r[0][1] ) + " " + std::to_string( r[1][1] );
    }
    for ( int l = 1; l <= kept; ++l ) {
        const Rect& r = got[std::size_t( l )];
        stack.push_back( Zone{ l, r[0][0], r[1][0], r[0][1], r[1][1] } );
    }

    const std::string who = "--zone auto: envelope '" + fp.slot + "'";
    const std::string wall = "non-periodic walls need " + std::to_string( d ) + " base cells of distance";
    if ( kept == 0 )
        message = who + " lies too close to a wall for any zone; no zone created (" + wall + ").";
    else if ( kept < level )
        message = who + ": levels above x" + std::to_string( 1 << kept ) + " do not fit next to the wall and were dropped (" + wall + ")" +
                  ( cuts.empty() ? "." : "; " + cuts + "." );
    else if ( !cuts.empty() )
        message = who + ": " + ( got[std::size_t( level )] != want[std::size_t( level )]
                                     ? "the x" + std::to_string( 1 << level ) + " zone no longer covers the whole envelope"
                                     : "the coarser zones were cut, the x" + std::to_string( 1 << level ) + " zone still covers the whole envelope" ) +
                  " (" + wall + "): " + cuts + ".";
}

}

long levelCells( const GridSpec& grid, int axis, int level ) { return long( grid.cells( axis ) ) << level; }

double cellSpacing( const GridSpec& grid, int axis, int level ) { return baseSpacing( grid, axis ) / double( 1L << level ); }

double cellCentre( const GridSpec& grid, int axis, int level, long g ) {
    const double dx0 = baseSpacing( grid, axis );
    return -grid.length( axis ) / 2.0 - dx0 / 2.0 + ( double( g ) + 0.5 ) * dx0 / double( 1L << level );
}

int ringWidth( int k_max, int stencil_radius ) { return 4 * k_max * stencil_radius + 2; }

int nestingDistance( int ring ) { return ( ring + 1 ) / 2 + 2; }

RestrictionKind restrictionFor( bool stochastic ) { return stochastic ? RestrictionKind::Mean : RestrictionKind::Order4; }

ZoneResolution resolveZones( const std::vector<ZoneRequest>& requests, const std::vector<EnvelopeFootprint>& footprints,
                             const GridSpec& grid, int ring ) {
    ZoneResolution out;
    for ( const ZoneRequest& r : requests ) {
        if ( r.form == ZoneForm::Cells ) {
            out.zones.push_back( Zone{ r.level, r.x0, r.y0, r.x1, r.y1 } );
        } else if ( r.form == ZoneForm::Pos ) {
            if ( !( r.W > 0 ) || !( r.H > 0 ) )
                throw ZoneError( "--zone x" + std::to_string( 1 << r.level ) + " pos: width and height must be positive." );
            Zone z;
            z.level = r.level;
            snapOutward( grid, 0, r.X - r.W / 2, r.X + r.W / 2, z.x0, z.x1 );
            snapOutward( grid, 1, r.Y - r.H / 2, r.Y + r.H / 2, z.y0, z.y1 );
            out.zones.push_back( z );
        } else {
            for ( const EnvelopeFootprint& fp : footprints ) {
                if ( 2 * fp.wx > grid.Lx / 2 || 2 * fp.wy > grid.Ly / 2 ) {
                    out.notes.push_back( "--zone auto: envelope '" + fp.slot + "' covers more than half of the domain; no zone." );
                    continue;
                }
                if ( !( fp.wx > 0 ) && !( fp.wy > 0 ) ) {
                    out.notes.push_back( "--zone auto: envelope '" + fp.slot + "' has no width; no zone." );
                    continue;
                }
                std::vector<Zone> stack;
                std::string message;
                buildStack( fp, r, grid, ring, stack, message );
                if ( !message.empty() ) out.warnings.push_back( message );
                for ( const Zone& z : stack )
                    if ( std::find( out.zones.begin(), out.zones.end(), z ) == out.zones.end() ) out.zones.push_back( z );
            }
        }
    }
    return out;
}

}
