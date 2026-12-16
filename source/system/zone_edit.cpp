/**
 * @file zone_edit.cpp
 * @brief Text form, physical extents and the allowed region of an editable zone list.
 */

#include "system/zone_edit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <sstream>

namespace PHOENIX::Zones {

namespace {

/**
 * @brief A half-open range of cells inside `[0, n)`.
 */
struct Span {
    int a = 0; ///< First cell.
    int b = 0; ///< One past the last cell.
};

/**
 * @brief Splits a cell range of one axis into ranges inside the domain.
 * @param[in] lo [int] First cell.
 * @param[in] hi [int] One past the last cell.
 * @param[in] n [int] Cells of the axis.
 * @param[in] periodic [bool] Whether the axis wraps.
 * @param[out] out [Span[2]] Receives the ranges.
 * @return [int] Number of ranges (1 or 2), or 0 when the range is empty, leaves a non-periodic domain or exceeds one period.
 */
int splitAxis( int lo, int hi, int n, bool periodic, Span out[2] ) {
    if ( hi <= lo || n <= 0 ) return 0;
    if ( !periodic ) {
        if ( lo < 0 || hi > n ) return 0;
        out[0] = { lo, hi };
        return 1;
    }
    if ( hi - lo > n ) return 0;
    const int a = ( ( lo % n ) + n ) % n;
    const int len = hi - lo;
    if ( a + len <= n ) {
        out[0] = { a, a + len };
        return 1;
    }
    out[0] = { a, n };
    out[1] = { 0, a + len - n };
    return 2;
}

/**
 * @brief Integer ceiling division for positive operands.
 * @param[in] a [int] Numerator.
 * @param[in] b [int] Denominator.
 * @return [int] `ceil(a / b)`.
 */
int ceilDiv( int a, int b ) { return ( a + b - 1 ) / b; }

/**
 * @brief Cell of a grid axis after wrapping, or -1 when it lies outside a non-periodic axis.
 * @param[in] g [int] Cell index.
 * @param[in] n [int] Cells of the axis.
 * @param[in] periodic [bool] Whether the axis wraps.
 * @return [int] Index in `[0, n)` or -1.
 */
int wrapCell( int g, int n, bool periodic ) {
    if ( periodic ) return ( ( g % n ) + n ) % n;
    return g >= 0 && g < n ? g : -1;
}

}

std::string formatZoneLines( const std::vector<Zone>& zones ) {
    std::string out;
    for ( const Zone& z : zones ) {
        if ( !out.empty() ) out += '\n';
        out += describeZone( z );
    }
    return out;
}

std::vector<Zone> parseZoneLines( const std::string& text ) {
    std::vector<Zone> zones;
    std::istringstream lines( text );
    for ( std::string line; std::getline( lines, line ); ) {
        std::istringstream words( line );
        std::vector<std::string> tokens;
        for ( std::string word; words >> word; ) tokens.push_back( word );
        if ( tokens.empty() ) continue;
        const ZoneRequest request = parseZoneTokens( tokens );
        if ( request.form != ZoneForm::Cells ) throw ZoneError( "A staged zone must be a `cells` clause: " + line );
        zones.push_back( Zone{ request.level, request.x0, request.y0, request.x1, request.y1 } );
    }
    return zones;
}

ZoneExtent zoneExtent( const GridSpec& grid, const Zone& zone ) {
    const double dx = cellSpacing( grid, 0, 0 ), dy = cellSpacing( grid, 1, 0 );
    ZoneExtent e;
    e.w = double( zone.x1 - zone.x0 ) * dx;
    e.h = double( zone.y1 - zone.y0 ) * dy;
    e.x = -grid.Lx / 2.0 - dx / 2.0 + 0.5 * double( zone.x0 + zone.x1 ) * dx;
    e.y = -grid.Ly / 2.0 - dy / 2.0 + 0.5 * double( zone.y0 + zone.y1 ) * dy;
    return e;
}

Zone zoneFromExtent( const GridSpec& grid, int level, const ZoneExtent& extent ) {
    ZoneRequest request;
    request.form = ZoneForm::Pos;
    request.level = level;
    request.X = extent.x;
    request.Y = extent.y;
    request.W = extent.w;
    request.H = extent.h;
    return resolveZones( { request }, {}, grid, 0 ).zones.front();
}

namespace {

/**
 * @brief Whether a range of one axis lies inside another range, modulo the period on a periodic axis.
 * @param[in] lo [int] First cell of the inner range.
 * @param[in] hi [int] One past the last cell of the inner range.
 * @param[in] outer_lo [int] First cell of the outer range.
 * @param[in] outer_hi [int] One past the last cell of the outer range.
 * @param[in] n [int] Cells of the axis.
 * @param[in] periodic [bool] Whether the axis wraps.
 * @return [bool] true when the inner range is contained.
 */
bool rangeInside( int lo, int hi, int outer_lo, int outer_hi, int n, bool periodic ) {
    if ( !periodic ) return lo >= outer_lo && hi <= outer_hi;
    if ( outer_hi - outer_lo >= n ) return hi - lo <= n;
    const int start = outer_lo + ( ( ( lo - outer_lo ) % n ) + n ) % n;
    return start + ( hi - lo ) <= outer_hi;
}

}

bool zoneContains( const Zone& outer, const Zone& inner, const GridSpec& grid ) {
    return rangeInside( inner.x0, inner.x1, outer.x0, outer.x1, grid.nx, grid.periodic_x ) &&
           rangeInside( inner.y0, inner.y1, outer.y0, outer.y1, grid.ny, grid.periodic_y );
}

std::vector<Zone> mergeContainedZones( const std::vector<Zone>& zones, const GridSpec& grid ) {
    const auto nonEmpty = []( const Zone& z ) { return z.x1 > z.x0 && z.y1 > z.y0; };
    if ( grid.nx <= 0 || grid.ny <= 0 ) return zones;
    std::vector<Zone> kept;
    for ( std::size_t i = 0; i < zones.size(); ++i ) {
        bool absorbed = false;
        for ( std::size_t j = 0; j < zones.size() && !absorbed; ++j ) {
            if ( j == i || zones[j].level != zones[i].level || !nonEmpty( zones[i] ) || !nonEmpty( zones[j] ) || !zoneContains( zones[j], zones[i], grid ) ) continue;
            absorbed = j < i || !zoneContains( zones[i], zones[j], grid );
        }
        if ( !absorbed ) kept.push_back( zones[i] );
    }
    return kept;
}

int snapToBaseCells( const GridSpec& grid, int axis, double distance ) {
    return int( std::lround( distance / cellSpacing( grid, axis, 0 ) ) );
}

std::vector<Zone> moveZone( const std::vector<Zone>& zones, int index, int dx, int dy, const GridSpec& grid, const ZoneRules& rules ) {
    if ( index < 0 || index >= int( zones.size() ) ) throw ZoneError( "There is no zone " + std::to_string( index ) + " to move." );
    if ( dx == 0 && dy == 0 ) return zones;

    std::vector<bool> moved( zones.size(), false );
    moved[std::size_t( index )] = true;
    for ( bool grew = true; grew; ) {
        grew = false;
        for ( std::size_t p = 0; p < zones.size(); ++p ) {
            if ( !moved[p] ) continue;
            for ( std::size_t c = 0; c < zones.size(); ++c )
                if ( !moved[c] && zones[c].level == zones[p].level + 1 && zoneContains( zones[p], zones[c], grid ) ) moved[c] = grew = true;
        }
    }

    std::vector<Zone> result = zones;
    const auto shift = [&]( int& lo, int& hi, int by, int axis ) {
        lo += by;
        hi += by;
        if ( grid.periodic( axis ) ) {
            const int n = grid.cells( axis );
            const int wrap = ( ( lo % n ) + n ) % n - lo;
            lo += wrap;
            hi += wrap;
        }
    };
    for ( std::size_t i = 0; i < result.size(); ++i ) {
        if ( !moved[i] ) continue;
        shift( result[i].x0, result[i].x1, dx, 0 );
        shift( result[i].y0, result[i].y1, dy, 1 );
    }
    result = mergeContainedZones( result, grid );
    try {
        validateZones( result, grid, rules );
    } catch ( const ZoneError& e ) {
        throw ZoneError( "Cannot move zone " + describeZone( zones[std::size_t( index )] ) + " by (" + std::to_string( dx ) + ", " + std::to_string( dy ) +
                             ") base cells: " + e.what(),
                         e.zone );
    }
    return result;
}

long zoneBlockCells( const Zone& zone, int ring ) {
    const long s = 1L << zone.level;
    return ( long( zone.x1 - zone.x0 ) * s + 2L * ring ) * ( long( zone.y1 - zone.y0 ) * s + 2L * ring );
}

AllowedRegion::AllowedRegion( const std::vector<Zone>& zones, const GridSpec& grid, int ring, int level ) : grid_( grid ), level_( level ) {
    const int nx = grid.nx, ny = grid.ny;
    sat_.assign( std::size_t( nx + 1 ) * std::size_t( ny + 1 ), 0 );
    if ( nx <= 0 || ny <= 0 || level < 1 ) return;

    std::vector<uint8_t> parent( std::size_t( nx ) * std::size_t( ny ), level == 1 ? 1 : 0 );
    if ( level > 1 ) {
        for ( const Zone& z : zones ) {
            if ( z.level != level - 1 ) continue;
            Span sx[2], sy[2];
            const int cx = splitAxis( z.x0, z.x1, nx, grid.periodic_x, sx );
            const int cy = splitAxis( z.y0, z.y1, ny, grid.periodic_y, sy );
            for ( int i = 0; i < cx; ++i )
                for ( int j = 0; j < cy; ++j )
                    for ( int y = sy[j].a; y < sy[j].b; ++y )
                        std::fill( parent.begin() + std::ptrdiff_t( y ) * nx + sx[i].a, parent.begin() + std::ptrdiff_t( y ) * nx + sx[i].b, uint8_t( 1 ) );
        }
    }

    const int reach = ceilDiv( nestingDistance( ring ), 1 << ( level - 1 ) );
    const int px = nx + 2 * reach, py = ny + 2 * reach;
    std::vector<int32_t> pad( std::size_t( px + 1 ) * std::size_t( py + 1 ), 0 );
    const auto at = [&]( int i, int j ) -> int32_t& { return pad[std::size_t( j ) * std::size_t( px + 1 ) + std::size_t( i )]; };
    for ( int j = 0; j < py; ++j ) {
        const int gy = wrapCell( j - reach, ny, grid.periodic_y );
        for ( int i = 0; i < px; ++i ) {
            const int gx = wrapCell( i - reach, nx, grid.periodic_x );
            const int v = gx >= 0 && gy >= 0 ? parent[std::size_t( gy ) * std::size_t( nx ) + std::size_t( gx )] : 0;
            at( i + 1, j + 1 ) = v + at( i, j + 1 ) + at( i + 1, j ) - at( i, j );
        }
    }
    const int full = ( 2 * reach + 1 ) * ( 2 * reach + 1 );
    const auto satAt = [&]( int i, int j ) -> int32_t& { return sat_[std::size_t( j ) * std::size_t( nx + 1 ) + std::size_t( i )]; };
    for ( int y = 0; y < ny; ++y )
        for ( int x = 0; x < nx; ++x ) {
            const int sum = at( x + 2 * reach + 1, y + 2 * reach + 1 ) - at( x, y + 2 * reach + 1 ) - at( x + 2 * reach + 1, y ) + at( x, y );
            const int ok = sum == full ? 1 : 0;
            satAt( x + 1, y + 1 ) = ok + satAt( x, y + 1 ) + satAt( x + 1, y ) - satAt( x, y );
            if ( ok ) empty_ = false;
        }
}

long AllowedRegion::count( int x0, int y0, int x1, int y1, long& area ) const {
    Span sx[2], sy[2];
    const int cx = splitAxis( x0, x1, grid_.nx, grid_.periodic_x, sx );
    const int cy = splitAxis( y0, y1, grid_.ny, grid_.periodic_y, sy );
    area = 0;
    if ( cx == 0 || cy == 0 ) return 0;
    long sum = 0;
    const auto satAt = [&]( int i, int j ) { return long( sat_[std::size_t( j ) * std::size_t( grid_.nx + 1 ) + std::size_t( i )] ); };
    for ( int i = 0; i < cx; ++i )
        for ( int j = 0; j < cy; ++j ) {
            sum += satAt( sx[i].b, sy[j].b ) - satAt( sx[i].a, sy[j].b ) - satAt( sx[i].b, sy[j].a ) + satAt( sx[i].a, sy[j].a );
            area += long( sx[i].b - sx[i].a ) * long( sy[j].b - sy[j].a );
        }
    return sum;
}

bool AllowedRegion::allows( int x, int y ) const { return allowsRect( x, y, x + 1, y + 1 ); }

bool AllowedRegion::allowsRect( int x0, int y0, int x1, int y1 ) const {
    long area = 0;
    const long sum = count( x0, y0, x1, y1, area );
    return area > 0 && sum == area;
}

const std::vector<Zone>& AllowedRegion::rectangles() const {
    if ( rects_ready_ ) return rects_;
    rects_ready_ = true;
    rects_.clear();
    std::vector<Zone> open;
    for ( int y = 0; y <= grid_.ny; ++y ) {
        std::vector<Zone> runs;
        if ( y < grid_.ny ) {
            for ( int x = 0; x < grid_.nx; ++x ) {
                if ( !allows( x, y ) ) continue;
                int e = x;
                while ( e < grid_.nx && allows( e, y ) ) ++e;
                runs.push_back( Zone{ level_, x, y, e, y + 1 } );
                x = e;
            }
        }
        std::vector<Zone> next;
        for ( Zone& o : open ) {
            const auto same = std::find_if( runs.begin(), runs.end(), [&]( const Zone& r ) { return r.x0 == o.x0 && r.x1 == o.x1; } );
            if ( same != runs.end() ) {
                o.y1 = y + 1;
                next.push_back( o );
                runs.erase( same );
            } else {
                rects_.push_back( o );
            }
        }
        for ( const Zone& r : runs ) next.push_back( r );
        open = std::move( next );
    }
    for ( const Zone& o : open ) rects_.push_back( o );
    return rects_;
}

bool AllowedRegion::nearestCell( int x, int y, int& found_x, int& found_y ) const {
    if ( empty_ ) return false;
    x = std::clamp( x, 0, grid_.nx - 1 );
    y = std::clamp( y, 0, grid_.ny - 1 );
    const int far = std::max( grid_.nx, grid_.ny );
    for ( int r = 0; r <= far; ++r )
        for ( int dy = -r; dy <= r; ++dy )
            for ( int dx = -r; dx <= r; ++dx ) {
                if ( std::max( std::abs( dx ), std::abs( dy ) ) != r ) continue;
                const int cx = x + dx, cy = y + dy;
                if ( cx < 0 || cy < 0 || cx >= grid_.nx || cy >= grid_.ny || !allows( cx, cy ) ) continue;
                found_x = cx;
                found_y = cy;
                return true;
            }
    return false;
}

Zone AllowedRegion::fit( const Zone& from, int x0, int y0, int x1, int y1 ) const {
    Zone z = from;
    const auto step = [&]( int Zone::*lo, int Zone::*hi, bool move_lo, int target ) {
        int Zone::*edge = move_lo ? lo : hi;
        while ( z.*edge != target ) {
            const int dir = target > z.*edge ? 1 : -1;
            Zone t = z;
            t.*edge += dir;
            if ( t.*hi - t.*lo < 1 ) break;
            const bool grows = move_lo ? dir < 0 : dir > 0;
            if ( grows && !allowsRect( t.x0, t.y0, t.x1, t.y1 ) ) break;
            z = t;
        }
    };
    step( &Zone::x0, &Zone::x1, true, x0 );
    step( &Zone::x0, &Zone::x1, false, x1 );
    step( &Zone::y0, &Zone::y1, true, y0 );
    step( &Zone::y0, &Zone::y1, false, y1 );
    return z;
}

Zone AllowedRegion::shift( const Zone& from, int dx, int dy ) const {
    Zone z = from;
    for ( int k = std::abs( dx ); k > 0; --k ) {
        Zone t = z;
        t.x0 += dx < 0 ? -k : k;
        t.x1 += dx < 0 ? -k : k;
        if ( allowsRect( t.x0, t.y0, t.x1, t.y1 ) ) {
            z = t;
            break;
        }
    }
    for ( int k = std::abs( dy ); k > 0; --k ) {
        Zone t = z;
        t.y0 += dy < 0 ? -k : k;
        t.y1 += dy < 0 ? -k : k;
        if ( allowsRect( t.x0, t.y0, t.x1, t.y1 ) ) {
            z = t;
            break;
        }
    }
    return z;
}

}
