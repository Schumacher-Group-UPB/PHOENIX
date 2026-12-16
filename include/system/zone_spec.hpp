#pragma once

/**
 * @file zone_spec.hpp
 * @brief Refinement zones: spec, `--zone` text grammar, level coordinates, `auto` stacks and validation rules.
 *
 * A zone is a rectangle of base cells refined to the resolution `2^level`. Zones of one level are
 * packed into one atlas (see patch_hierarchy.hpp). This header is host-only and free of solver,
 * envelope and backend dependencies so it can be unit-tested on its own; the adapter that reads the
 * run's grid, solver and envelopes is source/system/cli/parse_zone.cpp.
 *
 * Coordinates. The base grid is node-centred: node `i` sits at `x_i = -L/2 + i*dx0` with
 * `dx0 = L/(N-1)`. A base node is treated as a cell of width `dx0` centred on the node; its 2x2
 * children are centred at `x_i +- dx0/4`. Level-`l` cell `g` (`0 <= g < N*2^l`) is centred at
 * `x = -L/2 - dx0/2 + (g + 1/2) * dx0 / 2^l`. Periodic axes have period `N` cells on level 0 and
 * `N*2^l` on level `l`. The first axis (x) is the column / first `--N` value, the second (y) the row.
 */

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHOENIX::Zones {

/// Highest supported refinement level (`x64`).
inline constexpr int kMaxZoneLevel = 6;

/// Atlas dimensions are rounded up to a multiple of this many cells.
inline constexpr int kAtlasPad = 32;

/**
 * @brief Error raised for an invalid zone request; the message is meant for the user.
 */
class ZoneError : public std::runtime_error {
   public:
    /**
     * @brief Error that concerns the zone list as a whole.
     * @param[in] message [const std::string&] User-facing message.
     */
    explicit ZoneError( const std::string& message ) : std::runtime_error( message ) {}
    /**
     * @brief Error caused by one zone of the list.
     * @param[in] message [const std::string&] User-facing message.
     * @param[in] zone_index [int] Index of the offending zone in the list handed to validateZones().
     */
    ZoneError( const std::string& message, int zone_index ) : std::runtime_error( message ), zone( zone_index ) {}

    int zone = -1; ///< Index of the offending zone in the validated list, or -1 when the error concerns the list as a whole or no zone list.
};

/**
 * @brief A resolved zone: base cells `[x0, x1) x [y0, y1)` refined to `2^level`.
 * @note On a periodic axis the range may start below 0 or end above `N` (the zone wraps over the edge) and is
 * kept as written; on a non-periodic axis it lies inside `[0, N]`.
 */
struct Zone {
    int level = 1; ///< Refinement level `l`, resolution `x2^l`.
    int x0 = 0;    ///< First base column.
    int y0 = 0;    ///< First base row.
    int x1 = 0;    ///< One past the last base column.
    int y1 = 0;    ///< One past the last base row.

    /**
     * @brief Member-wise equality.
     * @param[in] o [const Zone&] Zone to compare with.
     * @return [bool] true when level and rectangle agree.
     */
    bool operator==( const Zone& o ) const { return level == o.level && x0 == o.x0 && y0 == o.y0 && x1 == o.x1 && y1 == o.y1; }
};

/**
 * @brief Base grid geometry the zones refine.
 */
struct GridSpec {
    int nx = 0;                ///< Base cells along x (columns, first `--N` value).
    int ny = 0;                ///< Base cells along y (rows, second `--N` value).
    double Lx = 0;             ///< Domain size along x [mum].
    double Ly = 0;             ///< Domain size along y [mum].
    bool periodic_x = false;   ///< Periodic boundary along x.
    bool periodic_y = false;   ///< Periodic boundary along y.

    /**
     * @brief Number of base cells along an axis.
     * @param[in] axis [int] 0 for x, 1 for y.
     * @return [int] `nx` or `ny`.
     */
    int cells( int axis ) const { return axis == 0 ? nx : ny; }
    /**
     * @brief Domain size along an axis.
     * @param[in] axis [int] 0 for x, 1 for y.
     * @return [double] `Lx` or `Ly` [mum].
     */
    double length( int axis ) const { return axis == 0 ? Lx : Ly; }
    /**
     * @brief Periodicity of an axis.
     * @param[in] axis [int] 0 for x, 1 for y.
     * @return [bool] true when the axis is periodic.
     */
    bool periodic( int axis ) const { return axis == 0 ? periodic_x : periodic_y; }
};

/**
 * @brief Number of cells of a level along an axis.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] axis [int] 0 for x, 1 for y.
 * @param[in] level [int] Refinement level.
 * @return [long] `N * 2^level`.
 */
long levelCells( const GridSpec& grid, int axis, int level );

/**
 * @brief Cell spacing of a level along an axis.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] axis [int] 0 for x, 1 for y.
 * @param[in] level [int] Refinement level.
 * @return [double] `L / (N-1) / 2^level` [mum].
 */
double cellSpacing( const GridSpec& grid, int axis, int level );

/**
 * @brief Physical centre of a level cell.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] axis [int] 0 for x, 1 for y.
 * @param[in] level [int] Refinement level.
 * @param[in] g [long] Global cell index on the level lattice, `0 <= g < N*2^level`; periodic axes accept any integer.
 * @return [double] `-L/2 - dx0/2 + (g + 1/2) * dx0/2^level` [mum].
 */
double cellCentre( const GridSpec& grid, int axis, int level, long g );

/**
 * @brief How a fine block is averaged back onto its parent level.
 */
enum class RestrictionKind {
    Mean,   ///< 2x2 block mean; keeps the variance law of white noise (stochastic runs).
    Order4  ///< Fourth order, `(-1, 9, 9, -1)/16` per axis over 4x4 children (deterministic runs).
};

/**
 * @brief Scheme-dependent inputs of the zone rules.
 */
struct ZoneRules {
    int k_max = 4;                                  ///< Runge-Kutta stage count of the selected scheme.
    int stencil_radius = 1;                         ///< Neighbour radius of the hamilton stencil (5cell/9cell: 1, 9cell4th: 2).
    RestrictionKind restriction = RestrictionKind::Order4; ///< Restriction kind (Mean when the run is stochastic).
    bool ssfm = false;                              ///< The selected scheme is SSFM, which zones do not support.
};

/**
 * @brief Ring width of an atlas block in level cells.
 * @param[in] k_max [int] Runge-Kutta stage count.
 * @param[in] stencil_radius [int] Stencil radius.
 * @return [int] `4 * k_max * stencil_radius + 2`: four substeps of `k_max * radius` cells plus the restriction margin.
 */
int ringWidth( int k_max, int stencil_radius );

/**
 * @brief Parent cells a child core must keep from the edge of every parent core (and from a non-periodic wall).
 * @param[in] ring [int] Ring width in level cells.
 * @return [int] `ceil(ring/2) + 2`: the ring in parent cells plus the reach of the bicubic stencil.
 */
int nestingDistance( int ring );

/**
 * @brief Restriction kind of a run.
 * @param[in] stochastic [bool] true when `stochastic_amplitude > 0` (noise enabled).
 * @return [RestrictionKind] Mean for stochastic runs, Order4 otherwise.
 */
RestrictionKind restrictionFor( bool stochastic );

/**
 * @brief The three spellings of a `--zone` clause.
 */
enum class ZoneForm { Cells, Pos, Auto };

/**
 * @brief One parsed `--zone` clause before it is resolved against the grid.
 */
struct ZoneRequest {
    ZoneForm form = ZoneForm::Cells; ///< Spelling used.
    int level = 1;                   ///< Target level (for `Auto`: the finest level of the stacks).
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0; ///< `Cells`: base cells, end exclusive.
    double X = 0, Y = 0;             ///< `Pos`: centre [mum].
    double W = 0, H = 0;             ///< `Pos`: full width and height [mum].
    double core = 1.0;               ///< `Auto`: half-width of the finest zone as a multiple of the envelope width (`pos +- core * width`).
    int margin = 0;                  ///< `Auto`: extra base cells on every side of each coarser zone, on top of the nesting reserve.
    int min_cells = 0;               ///< `Auto`: the finest zone spans at least this many base cells per axis (0: no limit).
    int max_cells = 0;               ///< `Auto`: the finest zone spans at most this many base cells per axis (0: no limit).
};

/**
 * @brief The footprint of one spatially localized envelope term, in physical units.
 */
struct EnvelopeFootprint {
    std::string slot; ///< Envelope slot name (for messages).
    double x = 0, y = 0;   ///< Centre of the term at t = 0 [mum].
    double wx = 0, wy = 0; ///< Width of the term [mum].
};

/**
 * @brief Converts one quantity token to mum.
 * Receives a name for messages and the token; may accept unit suffixes.
 */
using QuantityReader = std::function<double( const std::string& what, const std::string& token )>;

/**
 * @brief Parses the tokens after one `--zone` into a request.
 * Grammar: `x<2^l> cells <x0> <y0> <x1> <y1>`, `x<2^l> pos <X> <Y> width <W> <H>` or
 * `auto x<2^l> [core <f>] [margin <cells>] [min <cells>] [max <cells>]` (options in any order, each at most once).
 * @param[in] tokens [const std::vector<std::string>&] Tokens following `--zone`.
 * @param[in] reader [const QuantityReader&] Reads `pos`/`width` values in mum; an empty function parses plain numbers.
 * @throws ZoneError When the factor is not a power of two >= 2 (or exceeds `x64`), a keyword or value is missing or malformed, an `auto`
 * option is unknown, repeated or out of range (`core > 0`, `margin >= 0`, `min >= 1`, `max >= max(min, 1)`).
 * @return [ZoneRequest] The request.
 */
ZoneRequest parseZoneTokens( const std::vector<std::string>& tokens, const QuantityReader& reader = {} );

/**
 * @brief Writes a resolved zone as a `--zone` clause line.
 * @param[in] zone [const Zone&] Zone to write.
 * @return [std::string] `--zone x<2^l> cells x0 y0 x1 y1` without a trailing newline.
 */
std::string formatZone( const Zone& zone );

/**
 * @brief Writes zones as `--zone` clause lines, one per zone, in list order.
 * @param[in] zones [const std::vector<Zone>&] Zones to write.
 * @return [std::string] Newline-terminated lines; empty for an empty list.
 */
std::string formatZones( const std::vector<Zone>& zones );

/**
 * @brief Short human description of a zone, e.g. `x4 cells 10 10 20 20`.
 * @param[in] zone [const Zone&] Zone to describe.
 * @return [std::string] Description without the `--zone` prefix.
 */
std::string describeZone( const Zone& zone );

class PatchHierarchy;

/**
 * @brief Result of resolving requests into zones.
 */
struct ZoneResolution {
    std::vector<Zone> zones;            ///< Resolved zones in request order; each `auto` expands in place, per envelope, coarse to fine.
    std::vector<std::string> notes;     ///< Informational lines (envelopes skipped for covering over half the domain).
    std::vector<std::string> warnings;  ///< Warnings (stacks clipped, cut short or dropped at a wall).
};

/**
 * @brief Resolves `cells`, `pos` and `auto` requests into base-cell zones.
 *
 * `pos` is snapped outward to base cells. `auto x<2^L>` builds, around every footprint, a nested stack of
 * levels 1..L: the finest zone covers `pos +- core * width` per axis snapped outward (then grown to `min` or cut to `max` cells
 * per axis around its centre), every coarser level grows by `nestingDistance(ring) + 2` cells of the coarser level (converted to
 * base cells, rounded up) plus `margin` base cells. Footprints
 * with `2*width > L/2` on either axis get no zone. On non-periodic axes the level-1 zone is clipped to keep
 * `nestingDistance` base cells from the walls and every finer zone to keep its parent distance; a level that
 * becomes empty is dropped together with all finer levels, with a warning; a level that is cut at a wall is reported with its
 * wanted and kept cells, and whether the finest zone still covers the envelope. Footprints with no extent on both
 * axes are skipped. Identical zones produced by several footprints are kept once.
 * @param[in] requests [const std::vector<ZoneRequest>&] Parsed clauses.
 * @param[in] footprints [const std::vector<EnvelopeFootprint>&] Localized envelope terms, in slot and term order.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] ring [int] Ring width in level cells (see ringWidth()).
 * @throws ZoneError When a `pos` request has non-positive size.
 * @return [ZoneResolution] Zones plus notes and warnings. Explicit zones are not range-checked here (see validateZones()).
 */
ZoneResolution resolveZones( const std::vector<ZoneRequest>& requests, const std::vector<EnvelopeFootprint>& footprints,
                             const GridSpec& grid, int ring );

/**
 * @brief Checks a resolved zone list against every zone rule.
 *
 * Rules: SSFM is refused; levels lie in `[1, kMaxZoneLevel]`; rectangles are non-empty and inside the domain
 * (periodic axes: at most one period long); every level `l > 1` that has zones needs a zone on level `l-1`;
 * the ring of every zone stays inside the domain on non-periodic axes; every parent cell read by the
 * bicubic ring fill and by the restriction stencil (2x2 or 4x4 children) lies in a parent core.
 * The nesting rules are checked by PatchHierarchy while it builds its tables.
 * @param[in] zones [const std::vector<Zone>&] Zones in priority order.
 * @param[in] grid [const GridSpec&] Base grid.
 * @param[in] rules [const ZoneRules&] Scheme-dependent rules.
 * @throws ZoneError With a message that names the offending zone and what to change.
 * @return [std::shared_ptr<const PatchHierarchy>] The hierarchy built during the check (halos 0), null for an empty zone list.
 */
std::shared_ptr<const PatchHierarchy> validateZones( const std::vector<Zone>& zones, const GridSpec& grid, const ZoneRules& rules );

}
