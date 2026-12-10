#pragma once

/**
 * @file zone_edit.hpp
 * @brief Host-only helpers for editing a zone list: its text form, physical extents, and the region a new zone may occupy.
 *
 * The GUI stages the zone list as text (one `x<2^l> cells x0 y0 x1 y1` clause per line) and edits it through these
 * functions. They add no rules of their own: AllowedRegion is the geometric reading of the nesting and wall
 * rules that validateZones() enforces (every parent cell the ring fill reads lies in a parent core, a level-1 zone keeps
 * `nestingDistance` base cells from a non-periodic wall) and is cross-checked against it in the zone test. validateZones() stays the authority.
 */

#include <cstdint>
#include <string>
#include <vector>

#include "system/zone_spec.hpp"

namespace PHOENIX::Zones {

/**
 * @brief Writes zones as clause bodies, one per line, in list order.
 * @param[in] zones [const std::vector<Zone>&] Zones to write.
 * @return [std::string] `x<2^l> cells x0 y0 x1 y1` lines separated by `\n` (no `--zone` prefix, no trailing newline); empty for an empty list.
 */
std::string formatZoneLines( const std::vector<Zone>& zones );

/**
 * @brief Reads the text written by formatZoneLines().
 * @param[in] text [const std::string&] Clause bodies, one per line; blank lines are skipped.
 * @throws ZoneError When a line is not a valid `cells` clause (`pos` and `auto` are resolved before they are staged).
 * @return [std::vector<Zone>] The zones in text order.
 */
std::vector<Zone> parseZoneLines( const std::string& text );

/**
 * @brief Physical extent of a zone's base-cell rectangle.
 */
struct ZoneExtent {
    double x = 0; ///< Centre along x [mum].
    double y = 0; ///< Centre along y [mum].
    double w = 0; ///< Full width along x [mum].
    double h = 0; ///< Full height along y [mum].
};

/**
 * @brief The physical rectangle covered by a zone.
 * Base cell `i` spans `[-L/2 - dx0/2 + i dx0, -L/2 - dx0/2 + (i+1) dx0)`.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] zone [const Zone&] Zone.
 * @return [ZoneExtent] Centre and size [mum].
 */
ZoneExtent zoneExtent( const GridSpec& grid, const Zone& zone );

/**
 * @brief The zone a `pos ... width ...` clause would resolve to (snapped outward to base cells).
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] level [int] Refinement level of the zone.
 * @param[in] extent [const ZoneExtent&] Centre and size [mum].
 * @throws ZoneError When the width or height is not positive.
 * @return [Zone] The snapped zone.
 */
Zone zoneFromExtent( const GridSpec& grid, int level, const ZoneExtent& extent );

/**
 * @brief Whether a zone lies completely inside another one (periodic axes compare modulo the period).
 * @param[in] outer [const Zone&] Candidate parent.
 * @param[in] inner [const Zone&] Candidate child; its level is not compared.
 * @param[in] grid [const GridSpec&] Base grid.
 * @return [bool] true when every base cell of @p inner is a base cell of @p outer.
 */
bool zoneContains( const Zone& outer, const Zone& inner, const GridSpec& grid );

/**
 * @brief Removes every zone that lies completely inside another zone of the same level.
 * A refinement of a factor inside a zone of the same factor changes nothing, so the inner zone is absorbed by the outer one (zoneContains(), periodic axes compare
 * modulo the period). Of exactly equal zones the first is kept; the others keep their order. Partially overlapping zones, zones of different levels and empty zones
 * (left to validateZones() to reject) are untouched.
 * @param[in] zones [const std::vector<Zone>&] Zone list in priority order.
 * @param[in] grid [const GridSpec&] Base grid.
 * @return [std::vector<Zone>] The remaining zones in their original order; equal to @p zones when nothing is absorbed or the grid is empty.
 */
std::vector<Zone> mergeContainedZones( const std::vector<Zone>& zones, const GridSpec& grid );

/**
 * @brief Rounds a physical displacement to whole base cells.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] axis [int] 0 for x, 1 for y.
 * @param[in] distance [double] Displacement [mum].
 * @return [int] `round(distance / dx0)`: zones move in base cells, so a drag is snapped before it is applied.
 */
int snapToBaseCells( const GridSpec& grid, int axis, double distance );

/**
 * @brief The zone list after moving one zone, together with the zones that lie completely inside it, by a whole number of base cells.
 * The moved set is the zone and, recursively, every zone of the next finer level that lies completely inside a moved zone (zoneContains()), so
 * a refined stack keeps its nesting when its coarse zone is dragged. A moved zone that ends up inside another zone of its level is absorbed (mergeContainedZones()). On a periodic axis a moved range is shifted by a multiple of the period so that it starts in `[0, N)`.
 * @param[in] zones [const std::vector<Zone>&] Current list, in priority order; the order is kept.
 * @param[in] index [int] Index of the zone to move.
 * @param[in] dx [int] Displacement along x in base cells.
 * @param[in] dy [int] Displacement along y in base cells.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] rules [const ZoneRules&] Scheme-dependent rules.
 * @throws ZoneError When @p index does not name a zone, or the moved list violates a zone rule (a collision with the domain wall, a nesting distance, a ring crossing a wall, ...):
 * the message starts with "Cannot move zone ..." and carries the rule's message, `ZoneError::zone` names the offending zone of the moved list. Nothing is modified.
 * @return [std::vector<Zone>] The merged, validated list (validateZones() has accepted it); equal to @p zones for a zero displacement.
 */
std::vector<Zone> moveZone( const std::vector<Zone>& zones, int index, int dx, int dy, const GridSpec& grid, const ZoneRules& rules );

/**
 * @brief Cells of a zone's block in its atlas: core plus ring on every side, in level cells.
 * @param[in] zone [const Zone&] Zone.
 * @param[in] ring [int] Ring width in level cells (ringWidth()).
 * @return [long] `(w 2^l + 2 ring) (h 2^l + 2 ring)`.
 */
long zoneBlockCells( const Zone& zone, int ring );

/**
 * @brief The set of base cells a zone of one level may cover, and the rectangle operations that stay inside it.
 *
 * A level-1 zone may cover the cells that keep `nestingDistance(ring)` base cells from every non-periodic wall; a level-`l`
 * zone the cells that keep `ceil(nestingDistance(ring) / 2^(l-1))` base cells from the edge of the union of the level-`l-1` zones.
 * The union of several parent zones counts as one region, so a zone may span two touching parents. Periodic axes wrap.
 * Without a zone on level `l-1` the region of level `l > 1` is empty.
 */
class AllowedRegion {
   public:
    /**
     * @brief Computes the region.
     * @param[in] zones [const std::vector<Zone>&] The zone list; only the zones of level `level - 1` matter.
     * @param[in] grid [const GridSpec&] Base grid.
     * @param[in] ring [int] Ring width in level cells (ringWidth()).
     * @param[in] level [int] Level of the zone that is placed, `>= 1`.
     */
    AllowedRegion( const std::vector<Zone>& zones, const GridSpec& grid, int ring, int level );

    /**
     * @brief Level the region was computed for.
     * @return [int] The level.
     */
    int level() const { return level_; }

    /**
     * @brief Whether no cell is allowed.
     * @return [bool] true when the region is empty.
     */
    bool empty() const { return empty_; }

    /**
     * @brief Whether one base cell is allowed.
     * @param[in] x [int] Column; wraps on a periodic axis.
     * @param[in] y [int] Row; wraps on a periodic axis.
     * @return [bool] true when the cell is allowed; false outside the domain on a non-periodic axis.
     */
    bool allows( int x, int y ) const;

    /**
     * @brief Whether every cell of a rectangle is allowed.
     * @param[in] x0 [int] First column.
     * @param[in] y0 [int] First row.
     * @param[in] x1 [int] One past the last column.
     * @param[in] y1 [int] One past the last row.
     * @return [bool] true for a non-empty rectangle whose cells are all allowed (wrapping on periodic axes, at most one period long).
     */
    bool allowsRect( int x0, int y0, int x1, int y1 ) const;

    /**
     * @brief The allowed cell closest to a position (Chebyshev distance).
     * @param[in] x [int] Column of the position, clamped into the domain.
     * @param[in] y [int] Row of the position, clamped into the domain.
     * @param[out] found_x [int&] Column of the allowed cell.
     * @param[out] found_y [int&] Row of the allowed cell.
     * @return [bool] false when the region is empty (outputs untouched).
     */
    bool nearestCell( int x, int y, int& found_x, int& found_y ) const;

    /**
     * @brief The region as disjoint rectangles of base cells (row runs merged vertically); `level` of every rectangle is the region's level.
     * Computed on first use. Periodic wrap is not split: the rectangles lie inside `[0, nx) x [0, ny)`.
     * @return [const std::vector<Zone>&] The rectangles; empty for an empty region.
     */
    const std::vector<Zone>& rectangles() const;

    /**
     * @brief Moves the four edges of a rectangle towards a target, each as far as the rectangle stays allowed.
     * Edges move one cell at a time in the order x0, x1, y0, y1; shrinking never stops at the region, and the rectangle keeps at least one cell.
     * Starting from a one-cell rectangle this grows a rectangle from an anchor; starting from an existing zone it resizes it.
     * @param[in] from [const Zone&] Starting zone; its level is kept. Should itself be allowed, otherwise the edges that would have to cross a hole stay put.
     * @param[in] x0 [int] Target first column.
     * @param[in] y0 [int] Target first row.
     * @param[in] x1 [int] Target end column (exclusive).
     * @param[in] y1 [int] Target end row (exclusive).
     * @return [Zone] The reached zone.
     */
    Zone fit( const Zone& from, int x0, int y0, int x1, int y1 ) const;

    /**
     * @brief Translates a zone as far towards a displacement as the zone stays allowed; x is moved first, then y.
     * @param[in] from [const Zone&] Zone to move.
     * @param[in] dx [int] Wanted column displacement.
     * @param[in] dy [int] Wanted row displacement.
     * @return [Zone] The moved zone (unchanged when it cannot move at all).
     */
    Zone shift( const Zone& from, int dx, int dy ) const;

   private:
    /**
     * @brief Sum of the allowed flags over a rectangle that may wrap on periodic axes.
     * @param[in] x0 [int] First column.
     * @param[in] y0 [int] First row.
     * @param[in] x1 [int] One past the last column.
     * @param[in] y1 [int] One past the last row.
     * @param[out] area [long&] Number of cells of the rectangle (0 when it leaves a non-periodic domain or exceeds one period).
     * @return [long] Allowed cells in the rectangle.
     */
    long count( int x0, int y0, int x1, int y1, long& area ) const;

    GridSpec grid_;                ///< Base grid.
    int level_ = 1;                ///< Level the region belongs to.
    bool empty_ = true;            ///< No cell is allowed.
    std::vector<int32_t> sat_;     ///< Summed-area table of the allowed flags, `(nx + 1) (ny + 1)` entries.
    mutable std::vector<Zone> rects_; ///< Cache of rectangles().
    mutable bool rects_ready_ = false; ///< Whether `rects_` is computed.
};

}
