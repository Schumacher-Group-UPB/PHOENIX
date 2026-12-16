/**
 * @file patch_hierarchy.cpp
 * @brief Atlas packing, transfer tables and nesting checks of the refinement zones; zone validation.
 *
 * Port of `Hierarchy._layout`, `_interp_src`, `_check` and `_tables` of
 * tests/zones/multilevel.py. The dense global owner arrays of the prototype are
 * replaced by a coordinate-compressed OwnerMap so that deep levels (`N * 2^l` cells per axis) cost
 * memory only in proportion to the zones.
 */

#include <algorithm>
#include <climits>
#include <cstdio>
#include <memory>
#include <sstream>
#include <stdexcept>

#include "system/patch_hierarchy.hpp"

namespace PHOENIX::Zones {

namespace {

/**
 * @brief Mathematical modulo.
 * @param[in] a [long] Dividend.
 * @param[in] n [long] Positive divisor.
 * @return [long] `a mod n` in `[0, n)`.
 */
long floorMod( long a, long n ) {
    const long r = a % n;
    return r < 0 ? r + n : r;
}

/**
 * @brief Maps a global level cell onto the lattice.
 * @param[in] g [long] Cell index, possibly outside `[0, n)`.
 * @param[in] n [long] Lattice size.
 * @param[in] periodic [bool] Whether the axis wraps.
 * @param[out] out [long&] Normalized index.
 * @return [bool] false when the axis is not periodic and @p g lies outside the lattice.
 */
bool normalize( long g, long n, bool periodic, long& out ) {
    if ( periodic ) {
        out = floorMod( g, n );
        return true;
    }
    out = g;
    return g >= 0 && g < n;
}

/**
 * @brief Rounds up to a multiple.
 * @param[in] v [int] Value.
 * @param[in] m [int] Multiple.
 * @return [int] Smallest multiple of @p m that is >= @p v.
 */
int roundUp( int v, int m ) { return ( v + m - 1 ) / m * m; }

/**
 * @brief Owner lookup of one level: which block owns a global cell.
 * The union of the (possibly wrapping) core rectangles is stored on the grid spanned by the sorted core
 * edges; each compressed cell holds the first block covering it.
 */
class OwnerMap {
   public:
    /**
     * @brief Builds the map from the blocks of a level.
     * @param[in] level [const LevelAtlas&] Level whose blocks (and lattice size) are mapped.
     * @param[in] ring [int] Ring width, the atlas offset of the core.
     */
    OwnerMap( const LevelAtlas& level, int ring ) : level_( &level ), ring_( ring ) {
        std::vector<std::vector<std::array<long, 2>>> px( level.blocks.size() ), py( level.blocks.size() );
        xs_ = { 0, level.nx };
        ys_ = { 0, level.ny };
        for ( std::size_t b = 0; b < level.blocks.size(); ++b ) {
            const AtlasBlock& blk = level.blocks[b];
            pieces( blk.gx0, blk.w, level.nx, px[b], xs_ );
            pieces( blk.gy0, blk.h, level.ny, py[b], ys_ );
        }
        for ( auto* v : { &xs_, &ys_ } ) {
            std::sort( v->begin(), v->end() );
            v->erase( std::unique( v->begin(), v->end() ), v->end() );
        }
        const std::size_t cy = ys_.size() - 1;
        cell_.assign( ( xs_.size() - 1 ) * cy, -1 );
        for ( std::size_t b = 0; b < level.blocks.size(); ++b )
            for ( const auto& xp : px[b] )
                for ( const auto& yp : py[b] ) {
                    const std::size_t i0 = index( xs_, xp[0] ), i1 = index( xs_, xp[1] );
                    const std::size_t j0 = index( ys_, yp[0] ), j1 = index( ys_, yp[1] );
                    for ( std::size_t i = i0; i < i1; ++i )
                        for ( std::size_t j = j0; j < j1; ++j )
                            if ( cell_[i * cy + j] < 0 ) cell_[i * cy + j] = int( b );
                }
    }

    /**
     * @brief Block that owns a lattice cell.
     * @param[in] gx [long] Normalized column.
     * @param[in] gy [long] Normalized row.
     * @return [int] Index into the level's blocks, or -1 when no core covers the cell.
     */
    int block( long gx, long gy ) const {
        const std::size_t i = std::size_t( std::upper_bound( xs_.begin(), xs_.end(), gx ) - xs_.begin() ) - 1;
        const std::size_t j = std::size_t( std::upper_bound( ys_.begin(), ys_.end(), gy ) - ys_.begin() ) - 1;
        return cell_[i * ( ys_.size() - 1 ) + j];
    }

    /**
     * @brief Atlas position of the owner copy of a lattice cell.
     * @param[in] gx [long] Normalized column.
     * @param[in] gy [long] Normalized row.
     * @param[out] x [int&] Atlas column.
     * @param[out] y [int&] Atlas row.
     * @return [int] Owner block index, or -1 (x and y untouched) when no core covers the cell.
     */
    int position( long gx, long gy, int& x, int& y ) const {
        const int b = block( gx, gy );
        if ( b < 0 ) return -1;
        const AtlasBlock& blk = level_->blocks[std::size_t( b )];
        x = int( ring_ + floorMod( gx - blk.gx0, level_->nx ) );
        y = int( blk.oy + ring_ + floorMod( gy - blk.gy0, level_->ny ) );
        return b;
    }

   private:
    /**
     * @brief Splits a wrapping interval into lattice pieces and records their edges.
     * @param[in] start [long] Unwrapped first cell.
     * @param[in] length [int] Number of cells (<= n).
     * @param[in] n [long] Lattice size.
     * @param[out] out [std::vector<std::array<long, 2>>&] Receives one or two half-open pieces.
     * @param[in,out] edges [std::vector<long>&] Receives the piece edges.
     */
    static void pieces( long start, int length, long n, std::vector<std::array<long, 2>>& out, std::vector<long>& edges ) {
        const long s = floorMod( start, n );
        const long e = s + length;
        if ( e <= n ) {
            out.push_back( { s, e } );
        } else {
            out.push_back( { s, n } );
            out.push_back( { 0, e - n } );
        }
        for ( const auto& p : out ) {
            edges.push_back( p[0] );
            edges.push_back( p[1] );
        }
    }

    /**
     * @brief Index of an edge in a sorted edge list.
     * @param[in] edges [const std::vector<long>&] Sorted unique edges.
     * @param[in] value [long] Edge to find.
     * @return [std::size_t] Position of @p value.
     */
    static std::size_t index( const std::vector<long>& edges, long value ) {
        return std::size_t( std::lower_bound( edges.begin(), edges.end(), value ) - edges.begin() );
    }

    const LevelAtlas* level_;       ///< Level whose blocks are mapped.
    int ring_;                      ///< Ring width in level cells.
    std::vector<long> xs_, ys_;     ///< Sorted unique core edges along x and y, including 0 and n.
    std::vector<int> cell_;         ///< Owning block per compressed cell (row-major over xs_ x ys_), -1 when uncovered.
};

/**
 * @brief Block of a level whose atlas rows contain row @p y.
 * @param[in] level [const LevelAtlas&] Level.
 * @param[in] ring [int] Ring width.
 * @param[in] y [int] Atlas row.
 * @return [int] Block index, or -1 for a padding row.
 */
int blockOfRow( const LevelAtlas& level, int ring, int y ) {
    for ( std::size_t b = 0; b < level.blocks.size(); ++b )
        if ( y >= level.blocks[b].oy && y < level.blocks[b].oy + level.blocks[b].h + 2 * ring ) return int( b );
    return -1;
}


/**
 * @brief The 16 parent cells of the bicubic interpolation of one child cell.
 * @param[in] grid [const GridSpec&] Base grid (periodicity of the parent lattice).
 * @param[in] parent [const LevelAtlas&] Parent level (lattice size and flat indexing).
 * @param[in] parent_owner [const OwnerMap*] Owner lookup of the parent level, null when the parent is the base grid.
 * @param[in] gx [long] Normalized child column on the level lattice.
 * @param[in] gy [long] Normalized child row.
 * @param[out] src [std::array<int32_t, 16>&] Flat parent indices ordered `jy * 4 + ix` over ascending parent offsets (right
 * child `-1..2`, left child `-2..1`); -1 for a cell outside the domain or outside every parent core.
 * @return [bool] true when every source exists.
 */
bool interpolationSources( const GridSpec& grid, const LevelAtlas& parent, const OwnerMap* parent_owner, long gx, long gy,
                           std::array<int32_t, 16>& src ) {
    const int parx = int( gx & 1 ), pary = int( gy & 1 );
    const long cx = gx >> 1, cy = gy >> 1;
    bool ok = true;
    for ( int jy = 0; jy < 4; ++jy )
        for ( int ix = 0; ix < 4; ++ix ) {
            const int offx = ( parx ? -1 : -2 ) + ix, offy = ( pary ? -1 : -2 ) + jy;
            long nx = 0, ny = 0;
            int32_t f = -1;
            if ( normalize( cx + offx, parent.nx, grid.periodic_x, nx ) && normalize( cy + offy, parent.ny, grid.periodic_y, ny ) ) {
                if ( !parent_owner ) {
                    f = parent.flat( int( nx ), int( ny ) );
                } else {
                    int x = 0, y = 0;
                    if ( parent_owner->position( nx, ny, x, y ) >= 0 ) f = parent.flat( x, y );
                }
            }
            src[std::size_t( jy * 4 + ix )] = f;
            ok = ok && f >= 0;
        }
    return ok;
}

}

PatchHierarchy::PatchHierarchy( const HierarchyConfig& config, const std::vector<Zone>& zones )
    : config_( config ), zones_( zones ) {
    const GridSpec& grid = config_.grid;
    const int ring = config_.ring;

    {
        static const double w1[4] = { -7.0 / 128, 105.0 / 128, 35.0 / 128, -5.0 / 128 };
        for ( int type = 0; type < 4; ++type ) {
            const bool right_x = ( type & 1 ) != 0, right_y = ( type & 2 ) != 0;
            for ( int jy = 0; jy < 4; ++jy )
                for ( int ix = 0; ix < 4; ++ix )
                    interp_weights_[std::size_t( type )][std::size_t( jy * 4 + ix )] =
                        w1[right_y ? jy : 3 - jy] * w1[right_x ? ix : 3 - ix];
        }
        if ( config_.restriction == RestrictionKind::Mean ) {
            restrict_offsets_ = { 0, 1 };
            restrict_weights_ = { 0.25, 0.25, 0.25, 0.25 };
        } else {
            restrict_offsets_ = { -1, 0, 1, 2 };
            const double r[4] = { -1.0 / 16, 9.0 / 16, 9.0 / 16, -1.0 / 16 };
            for ( int jy = 0; jy < 4; ++jy )
                for ( int ix = 0; ix < 4; ++ix ) restrict_weights_.push_back( r[jy] * r[ix] );
        }
    }

    int max_level = 0;
    for ( const Zone& z : zones_ ) max_level = std::max( max_level, z.level );
    levels_.resize( std::size_t( max_level ) + 1 );

    for ( int l = 0; l <= max_level; ++l ) {
        LevelAtlas& lev = levels_[std::size_t( l )];
        lev.level = l;
        lev.nx = levelCells( grid, 0, l );
        lev.ny = levelCells( grid, 1, l );
        lev.dx = cellSpacing( grid, 0, l );
        lev.dy = cellSpacing( grid, 1, l );
        lev.substeps = 1 << ( 2 * l );
    }
    LevelAtlas& base = levels_[0];
    base.width = grid.nx;
    base.height = grid.ny;
    base.halo = config_.base_halo;

    std::vector<std::vector<int>> members( std::size_t( max_level ) + 1 );
    for ( std::size_t i = 0; i < zones_.size(); ++i ) members[std::size_t( zones_[i].level )].push_back( int( i ) );
    for ( int l = 1; l <= max_level; ++l )
        if ( members[std::size_t( l )].empty() ) {
            const auto above = std::find_if( zones_.begin(), zones_.end(), [&]( const Zone& z ) { return z.level > l; } );
            throw ZoneError( "There is no x" + std::to_string( 1 << l ) + " zone, but x" + std::to_string( 1 << max_level ) +
                                 " zones need one: every x2^l zone must lie inside x2^(l-1) zones.",
                             int( above - zones_.begin() ) );
        }

    const auto wallMessage = [&]( const Zone& z, int l ) {
        const int s = 1 << l;
        std::string walls;
        const auto add = [&]( bool crossed, const char* name ) {
            if ( crossed ) walls += ( walls.empty() ? "" : ", " ) + std::string( name );
        };
        add( !grid.periodic_x && long( z.x0 ) * s - ring < 0, "x-min (left)" );
        add( !grid.periodic_x && long( z.x1 ) * s + ring > levels_[std::size_t( l )].nx, "x-max (right)" );
        add( !grid.periodic_y && long( z.y0 ) * s - ring < 0, "y-min (first row)" );
        add( !grid.periodic_y && long( z.y1 ) * s + ring > levels_[std::size_t( l )].ny, "y-max (last row)" );
        return "Zone " + describeZone( z ) + ": its ring (" + std::to_string( ring ) + " cells of x" + std::to_string( s ) +
               ") crosses the " + walls + " wall" + ( walls.find( ',' ) == std::string::npos ? "" : "s" ) + " of the domain. On non-periodic axes " +
               ( l == 1 ? std::string( "a zone keeps " ) + std::to_string( nestingDistance( ring ) ) + " base cells away from the wall"
                        : "the x" + std::to_string( 1 << ( l - 1 ) ) + " zones around it must keep " + std::to_string( nestingDistance( ring ) ) +
                              " base cells away from the wall and the zone must lie well inside them" ) +
               " (ring " + std::to_string( ring ) + " = 4 * stages * stencil radius + 2).";
    };

    for ( int l = 1; l <= max_level; ++l ) {
        LevelAtlas& lev = levels_[std::size_t( l )];
        lev.halo = config_.atlas_halo;
        const int s = 1 << l;
        int ax = 0, ay = 0;
        for ( int zi : members[std::size_t( l )] ) {
            const Zone& z = zones_[std::size_t( zi )];
            AtlasBlock blk;
            blk.zone = zi;
            blk.oy = ay;
            blk.w = ( z.x1 - z.x0 ) * s;
            blk.h = ( z.y1 - z.y0 ) * s;
            blk.gx0 = long( z.x0 ) * s;
            blk.gy0 = long( z.y0 ) * s;
            lev.blocks.push_back( blk );
            ax = std::max( ax, blk.w + 2 * ring );
            ay += blk.h + 2 * ring;
        }
        lev.width = roundUp( ax, kAtlasPad );
        lev.height = roundUp( ay, kAtlasPad );
        if ( double( lev.width + 2 * lev.halo ) * double( lev.height + 2 * lev.halo ) > double( INT_MAX ) )
            throw ZoneError( "The x" + std::to_string( s ) + " atlas (" + std::to_string( lev.width ) + " x " + std::to_string( lev.height ) +
                             " cells) is too large to index; use fewer or smaller zones." );

        const std::size_t cells = std::size_t( lev.width ) * std::size_t( lev.height );
        lev.cell_gx.assign( cells, -1 );
        lev.cell_gy.assign( cells, -1 );
        for ( const AtlasBlock& blk : lev.blocks ) {
            const Zone& z = zones_[std::size_t( blk.zone )];
            for ( int yy = 0; yy < blk.h + 2 * ring; ++yy ) {
                long gy = 0;
                if ( !normalize( blk.gy0 - ring + yy, lev.ny, grid.periodic_y, gy ) )
                    throw ZoneError( wallMessage( z, l ), blk.zone );
                for ( int xx = 0; xx < blk.w + 2 * ring; ++xx ) {
                    long gx = 0;
                    if ( !normalize( blk.gx0 - ring + xx, lev.nx, grid.periodic_x, gx ) )
                        throw ZoneError( wallMessage( z, l ), blk.zone );
                    const std::size_t at = std::size_t( blk.oy + yy ) * std::size_t( lev.width ) + std::size_t( xx );
                    lev.cell_gx[at] = int32_t( gx );
                    lev.cell_gy[at] = int32_t( gy );
                }
            }
        }
    }

    std::vector<OwnerMap> maps;
    maps.reserve( std::size_t( max_level ) + 1 );
    maps.emplace_back( base, 0 );
    for ( int l = 1; l <= max_level; ++l )
        maps.emplace_back( levels_[std::size_t( l )], ring );

    const int taps = int( restrict_offsets_.size() );
    for ( int l = 1; l <= max_level; ++l ) {
        LevelAtlas& lev = levels_[std::size_t( l )];
        const LevelAtlas& par = levels_[std::size_t( l - 1 )];
        const OwnerMap& own = maps[std::size_t( l )];
        const OwnerMap& pown = maps[std::size_t( l - 1 )];

        std::vector<long> bad_interp( lev.blocks.size(), 0 ), bad_restrict( lev.blocks.size(), 0 );

        for ( int y = 0; y < lev.height; ++y )
            for ( int x = 0; x < lev.width; ++x ) {
                const std::size_t at = std::size_t( y ) * std::size_t( lev.width ) + std::size_t( x );
                const long gx = lev.cell_gx[at], gy = lev.cell_gy[at];
                if ( gx < 0 ) {
                    lev.zero_dst.push_back( lev.flat( x, y ) );
                    continue;
                }
                int ox = 0, oy = 0;
                if ( own.position( gx, gy, ox, oy ) >= 0 ) {
                    if ( ox != x || oy != y ) {
                        lev.copy_dst.push_back( lev.flat( x, y ) );
                        lev.copy_src.push_back( lev.flat( ox, oy ) );
                    }
                    continue;
                }
                std::array<int32_t, 16> src{};
                if ( !interpolationSources( grid, par, l == 1 ? nullptr : &pown, gx, gy, src ) ) {
                    const int b = blockOfRow( lev, ring, y );
                    if ( b >= 0 ) ++bad_interp[std::size_t( b )];
                    continue;
                }
                lev.interp_dst.push_back( lev.flat( x, y ) );
                lev.interp_src.insert( lev.interp_src.end(), src.begin(), src.end() );
                lev.interp_type.push_back( uint8_t( ( gx & 1 ) + 2 * ( gy & 1 ) ) );
            }

        for ( std::size_t b = 0; b < lev.blocks.size(); ++b ) {
            if ( bad_interp[b] == 0 ) continue;
            const Zone& z = zones_[std::size_t( lev.blocks[b].zone )];
            const int d = nestingDistance( ring );
            std::string where = l == 1 ? "outside the domain" : "outside every x" + std::to_string( 1 << ( l - 1 ) ) + " zone";
            throw ZoneError( "Nesting violated: " + std::to_string( bad_interp[b] ) + " ring cells of zone " + describeZone( z ) +
                             " read parent cells " + where + ". The ring needs " + std::to_string( d ) + " cells of x" +
                             std::to_string( 1 << ( l - 1 ) ) + " resolution (" + std::to_string( ( d + ( 1 << ( l - 1 ) ) - 1 ) / ( 1 << ( l - 1 ) ) ) +
                             " base cells) of " + ( l == 1 ? "domain" : "parent zone" ) + " around the zone" +
                             ( l == 1 ? " on non-periodic axes" : "; enlarge the x" + std::to_string( 1 << ( l - 1 ) ) + " zones that carry it" ) + ".",
                             lev.blocks[b].zone );
        }

        const auto emitRestriction = [&]( int32_t dst, int bx, int by, const AtlasBlock& blk, long cgx, long cgy ) {
            std::array<int32_t, 16> src{};
            for ( int jy = 0; jy < taps; ++jy )
                for ( int ix = 0; ix < taps; ++ix ) {
                    const int sx = bx + restrict_offsets_[std::size_t( ix )], sy = by + restrict_offsets_[std::size_t( jy )];
                    bool in = sx >= 0 && sx < lev.width && sy >= 0 && sy < lev.height;
                    if ( in ) {
                        const std::size_t at = std::size_t( sy ) * std::size_t( lev.width ) + std::size_t( sx );
                        long ex = cgx + restrict_offsets_[std::size_t( ix )], ey = cgy + restrict_offsets_[std::size_t( jy )];
                        ex += ex < 0 ? lev.nx : ex >= lev.nx ? -lev.nx : 0;
                        ey += ey < 0 ? lev.ny : ey >= lev.ny ? -lev.ny : 0;
                        in = lev.cell_gx[at] == ex && lev.cell_gy[at] == ey;
                    }
                    if ( !in )
                        throw ZoneError( "Zone " + describeZone( zones_[std::size_t( blk.zone )] ) + ": the " + std::to_string( taps ) + "x" +
                                         std::to_string( taps ) + " restriction stencil leaves its atlas block; the ring is too narrow.",
                                         blk.zone );
                    src[std::size_t( jy * taps + ix )] = lev.flat( sx, sy );
                }
            lev.restrict_dst.push_back( dst );
            lev.restrict_src.insert( lev.restrict_src.end(), src.begin(), src.begin() + taps * taps );
        };

        for ( std::size_t b = 0; b < lev.blocks.size(); ++b ) {
            const AtlasBlock& blk = lev.blocks[b];
            for ( int ly = 0; ly < blk.h; ly += 2 )
                for ( int lx = 0; lx < blk.w; lx += 2 ) {
                    long pgx = 0, pgy = 0;
                    normalize( ( blk.gx0 + lx ) / 2, par.nx, true, pgx );
                    normalize( ( blk.gy0 + ly ) / 2, par.ny, true, pgy );
                    if ( l > 1 && pown.block( pgx, pgy ) < 0 ) {
                        ++bad_restrict[b];
                        continue;
                    }
                    if ( l == 1 ) {
                        long cx = 0, cy = 0;
                        normalize( blk.gx0 + lx, lev.nx, true, cx );
                        normalize( blk.gy0 + ly, lev.ny, true, cy );
                        if ( own.block( cx, cy ) != int( b ) ) continue;
                        emitRestriction( par.flat( int( pgx ), int( pgy ) ), ring + lx, blk.oy + ring + ly, blk, blk.gx0 + lx, blk.gy0 + ly );
                    }
                }
        }
        for ( std::size_t b = 0; b < lev.blocks.size(); ++b ) {
            if ( bad_restrict[b] == 0 ) continue;
            throw ZoneError( "Nesting violated: zone " + describeZone( zones_[std::size_t( lev.blocks[b].zone )] ) + " covers " +
                             std::to_string( bad_restrict[b] ) + " cells of the x" + std::to_string( 1 << ( l - 1 ) ) +
                             " grid that lie outside every x" + std::to_string( 1 << ( l - 1 ) ) + " zone; the restriction has nowhere to write.",
                             lev.blocks[b].zone );
        }

        if ( l > 1 ) {
            for ( int y = 0; y < par.height; ++y )
                for ( int x = 0; x < par.width; ++x ) {
                    const std::size_t at = std::size_t( y ) * std::size_t( par.width ) + std::size_t( x );
                    const long pgx = par.cell_gx[at], pgy = par.cell_gy[at];
                    if ( pgx < 0 ) continue;
                    int bx = 0, by = 0;
                    const int ob = own.position( 2 * pgx, 2 * pgy, bx, by );
                    if ( ob < 0 ) continue;
                    emitRestriction( par.flat( x, y ), bx, by, lev.blocks[std::size_t( ob )], 2 * pgx, 2 * pgy );
                }
        }
    }
}

InterpolationTable PatchHierarchy::coreInterpolation( int level ) const {
    return coreTransfer( level, nullptr ).interpolate;
}

CoreTransfer PatchHierarchy::coreTransfer( int level, const PatchHierarchy* previous ) const {
    if ( level < 1 || level >= int( levels_.size() ) )
        throw std::out_of_range( "PatchHierarchy::coreTransfer: level " + std::to_string( level ) + " has no atlas" );
    const LevelAtlas& lev = levels_[std::size_t( level )];
    const LevelAtlas& par = levels_[std::size_t( level - 1 )];
    const OwnerMap own( lev, config_.ring );
    std::unique_ptr<OwnerMap> pown;
    if ( level > 1 ) pown = std::make_unique<OwnerMap>( par, config_.ring );

    const LevelAtlas* before = nullptr;
    std::unique_ptr<OwnerMap> before_owner;
    if ( previous && level < int( previous->levels_.size() ) ) {
        const HierarchyConfig& a = config_;
        const HierarchyConfig& b = previous->config_;
        if ( a.ring != b.ring || a.restriction != b.restriction || a.grid.nx != b.grid.nx || a.grid.ny != b.grid.ny ||
             a.grid.periodic_x != b.grid.periodic_x || a.grid.periodic_y != b.grid.periodic_y )
            throw std::invalid_argument( "PatchHierarchy::coreTransfer: the previous hierarchy has another grid, ring or restriction" );
        before = &previous->levels_[std::size_t( level )];
        if ( !before->blocks.empty() ) before_owner = std::make_unique<OwnerMap>( *before, previous->config_.ring );
    }

    CoreTransfer table;
    for ( const AtlasBlock& blk : lev.blocks ) {
        for ( int y = 0; y < blk.h; ++y )
            for ( int x = 0; x < blk.w; ++x ) {
                long gx = 0, gy = 0;
                normalize( blk.gx0 + x, lev.nx, true, gx );
                normalize( blk.gy0 + y, lev.ny, true, gy );
                int ox = 0, oy = 0;
                own.position( gx, gy, ox, oy );
                if ( ox != config_.ring + x || oy != blk.oy + config_.ring + y ) continue;
                int px = 0, py = 0;
                if ( before_owner && before_owner->position( gx, gy, px, py ) >= 0 ) {
                    table.copy_dst.push_back( lev.flat( ox, oy ) );
                    table.copy_src.push_back( before->flat( px, py ) );
                    continue;
                }
                std::array<int32_t, 16> src{};
                if ( !interpolationSources( config_.grid, par, pown.get(), gx, gy, src ) )
                    throw ZoneError( "Zone " + describeZone( zones_[std::size_t( blk.zone )] ) +
                                     ": the core initialization reads parent cells outside every parent core.",
                                     blk.zone );
                table.interpolate.dst.push_back( lev.flat( ox, oy ) );
                table.interpolate.src.insert( table.interpolate.src.end(), src.begin(), src.end() );
                table.interpolate.type.push_back( uint8_t( ( gx & 1 ) + 2 * ( gy & 1 ) ) );
            }
    }
    return table;
}

std::size_t PatchHierarchy::tableBytes() const {
    std::size_t bytes = 0;
    for ( const LevelAtlas& lev : levels_ )
        bytes += sizeof( int32_t ) * ( lev.copy_dst.size() + lev.copy_src.size() + lev.interp_dst.size() + lev.interp_src.size() +
                                       lev.restrict_dst.size() + lev.restrict_src.size() + lev.zero_dst.size() ) +
                 lev.interp_type.size();
    return bytes;
}

std::size_t PatchHierarchy::cellMapBytes() const {
    std::size_t bytes = 0;
    for ( const LevelAtlas& lev : levels_ ) bytes += sizeof( int32_t ) * ( lev.cell_gx.size() + lev.cell_gy.size() );
    return bytes;
}

std::size_t PatchHierarchy::coreInterpolationBytes( int level ) const {
    std::size_t cells = 0;
    for ( const AtlasBlock& blk : levels_.at( std::size_t( level ) ).blocks ) cells += std::size_t( blk.w ) * std::size_t( blk.h );
    return cells * ( 17 * sizeof( int32_t ) + 1 );
}

std::string PatchHierarchy::describe( double bytes_per_cell ) const {
    const auto mib = []( double bytes ) {
        char buf[32];
        std::snprintf( buf, sizeof buf, "%.1f MiB", bytes / ( 1024.0 * 1024.0 ) );
        return std::string( buf );
    };
    std::ostringstream ss;
    double total = 0;
    long steps = 0;
    for ( const LevelAtlas& lev : levels_ ) {
        const double bytes = double( lev.allocatedCells() ) * bytes_per_cell;
        total += bytes;
        steps += lev.substeps;
        if ( lev.level == 0 ) {
            ss << "  x1 base   " << lev.width << " x " << lev.height << " cells, " << mib( bytes ) << ", 1 step per base step\n";
        } else {
            ss << "  x" << ( 1 << lev.level ) << " zones  " << lev.blocks.size() << " zone(s), atlas " << lev.width << " x " << lev.height
               << " cells, " << mib( bytes ) << ", " << lev.substeps << " steps per base step\n";
        }
    }
    std::size_t core_peak = 0;
    for ( int l = 1; l < int( levels_.size() ); ++l ) core_peak = std::max( core_peak, coreInterpolationBytes( l ) );
    ss << "  total " << mib( total ) << ", " << steps << " level steps per base step, ring " << config_.ring << " cells\n";
    ss << "  transfer tables " << mib( double( tableBytes() ) ) << " (host and device each), level cell maps " << mib( double( cellMapBytes() ) )
       << " (host and device each), initialization peak +" << mib( double( core_peak ) ) << " (core interpolation table, host and device each)";
    return ss.str();
}

std::shared_ptr<const PatchHierarchy> validateZones( const std::vector<Zone>& zones, const GridSpec& grid, const ZoneRules& rules ) {
    if ( zones.empty() ) return nullptr;
    if ( rules.ssfm )
        throw ZoneError( "--zone is not supported with the SSFM scheme (its global FFT step cannot run on refinement zones); choose a Runge-Kutta scheme." );
    for ( std::size_t zi = 0; zi < zones.size(); ++zi ) {
        const Zone& z = zones[zi];
        const int index = int( zi );
        const std::string who = "Zone " + describeZone( z );
        if ( z.level < 1 || z.level > kMaxZoneLevel )
            throw ZoneError( who + ": the level must lie between x2 and x" + std::to_string( 1 << kMaxZoneLevel ) + ".", index );
        if ( z.x1 <= z.x0 || z.y1 <= z.y0 )
            throw ZoneError( who + " is empty: the end must be larger than the start on both axes (end exclusive).", index );
        for ( int a = 0; a < 2; ++a ) {
            const int lo = a == 0 ? z.x0 : z.y0, hi = a == 0 ? z.x1 : z.y1, n = grid.cells( a );
            const char* name = a == 0 ? "x" : "y";
            if ( grid.periodic( a ) ) {
                if ( hi - lo > n )
                    throw ZoneError( who + " is longer than one period along " + name + " (" + std::to_string( n ) + " base cells).", index );
            } else if ( lo < 0 || hi > n ) {
                throw ZoneError( who + " leaves the domain along " + name + " (valid base cells 0.." + std::to_string( n ) + ", end exclusive).", index );
            }
        }
    }
    HierarchyConfig config;
    config.grid = grid;
    config.ring = ringWidth( rules.k_max, rules.stencil_radius );
    config.restriction = rules.restriction;
    return std::make_shared<const PatchHierarchy>( config, zones );
}

}
