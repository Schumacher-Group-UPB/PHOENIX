/**
 * @file zone_view.cpp
 * @brief Block pieces and core ranges of the refinement zones for the 2D matrix view.
 */

#ifdef SFML_RENDER

#include "gui/render/zone_view.hpp"

#include <algorithm>

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Splits the cells `[start, start + size)` of a periodic or bounded axis into runs that stay inside `[0, n)`.
 * @param[in] start [long] First global cell, unwrapped (may be negative).
 * @param[in] size [int] Number of cells.
 * @param[in] n [long] Cells of the lattice along the axis.
 * @param[in] periodic [bool] Whether the axis wraps.
 * @return [std::vector<std::pair<long, int>>] Wrapped first cell and length of each run, in block order; the sum of lengths is @p size.
 */
std::vector<std::pair<long, int>> splitAxis( long start, int size, long n, bool periodic ) {
    if ( !periodic ) return { { start, size } };
    const long first = ( ( start % n ) + n ) % n;
    if ( first + size <= n ) return { { first, size } };
    const int head = int( n - first );
    return { { first, head }, { 0, size - head } };
}

}

std::vector<ZonePiece> zonePieces( const Zones::PatchHierarchy& hierarchy ) {
    std::vector<ZonePiece> pieces;
    const int  ring = hierarchy.config().ring;
    const auto& grid = hierarchy.config().grid;
    for ( const Zones::LevelAtlas& atlas : hierarchy.levels() ) {
        if ( atlas.level < 1 ) continue;
        for ( const Zones::AtlasBlock& block : atlas.blocks ) {
            const auto xs = splitAxis( block.gx0, block.w, atlas.nx, grid.periodic( 0 ) );
            const auto ys = splitAxis( block.gy0, block.h, atlas.ny, grid.periodic( 1 ) );
            int ay = block.oy + ring;
            for ( const auto& [gy, h] : ys ) {
                int ax = block.ox + ring;
                for ( const auto& [gx, w] : xs ) {
                    pieces.push_back( { atlas.level, block.zone, ax, ay, w, h, gx, gy, atlas.nx, atlas.ny } );
                    ax += w;
                }
                ay += h;
            }
        }
    }
    return pieces;
}

const ZonePiece* findZonePiece( const std::vector<ZonePiece>& pieces, int level, long gx, long gy ) {
    for ( const ZonePiece& p : pieces )
        if ( p.level == level && gx >= p.gx0 && gx < p.gx0 + p.w && gy >= p.gy0 && gy < p.gy0 + p.h ) return &p;
    return nullptr;
}

bool levelCoreRange( const Zones::PatchHierarchy& hierarchy, const std::vector<std::vector<Type::complex>>& atlases,
                     DisplayMode mode, double& lo, double& hi ) {
    bool any = false;
    const int ring = hierarchy.config().ring;
    for ( const Zones::LevelAtlas& atlas : hierarchy.levels() ) {
        if ( atlas.level < 1 || std::size_t( atlas.level ) > atlases.size() ) continue;
        const auto& cells = atlases[std::size_t( atlas.level - 1 )];
        if ( cells.size() < std::size_t( atlas.width ) * std::size_t( atlas.height ) ) continue;
        for ( const Zones::AtlasBlock& block : atlas.blocks )
            for ( int y = block.oy + ring; y < block.oy + ring + block.h; ++y )
                for ( int x = block.ox + ring; x < block.ox + ring + block.w; ++x ) {
                    const double v = complexComponent( cells[std::size_t( y ) * std::size_t( atlas.width ) + std::size_t( x )], mode );
                    if ( !any ) lo = hi = v;
                    lo = std::min( lo, v );
                    hi = std::max( hi, v );
                    any = true;
                }
    }
    return any;
}

}

#endif
