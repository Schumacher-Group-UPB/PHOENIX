#pragma once

/**
 * @file patch_hierarchy.hpp
 * @brief Atlas packing and transfer tables of the nested refinement zones (host only).
 *
 * Mirrors `Hierarchy` of tests/zones/multilevel.py: all zones of one level are packed
 * into one dense atlas, one block (core plus ring) per zone, and four index tables describe how the
 * transfer kernel fills the atlas from the parent level and restricts it back.
 *
 * Memory layout. Every atlas (and the base grid, level 0) is one row-major subgrid with a halo of `h`
 * cells on each side: atlas cell `(x, y)` (x = column, y = row, `0 <= x < width`, `0 <= y < height`) lives
 * at flat index `(y + h) * (width + 2h) + (x + h)`, which is the `i` the DSL kernels use for a single
 * subgrid (`row_offset = N_c + 2h`). All tables hold these flat indices as `int32`.
 *
 * Blocks are stacked along y: block `j` starts at row `oy_j` (column 0), has the size
 * `(w + 2R) x (h + 2R)` for a core of `w x h` level cells and ring `R`. Atlas width and height are the
 * block extents rounded up to a multiple of kAtlasPad. Atlas cells outside every block are unused.
 *
 * Semantics of the tables of level `l >= 1` (the parent is level `l-1`; the base grid for `l = 1`):
 *  - ownership: a global cell covered by several cores is owned by the first zone of the list; the other
 *    copies are plain atlas cells;
 *  - copy: every used cell that is not the owner copy of its global cell, but whose global cell is owned by
 *    some core of this level, is copied from that owner;
 *  - interpolation: all other used cells (ring cells outside every core) read 16 parent cells (bicubic),
 *    from the parent's owner copies; the weights depend on the parity of the child (4 types);
 *  - restriction: every atlas copy of a parent cell covered by a core of this level is overwritten with a
 *    weighted sum of the children of that cell, read next to the owner copy of the cell's first child;
 *  - zero: every atlas cell outside every block (including the padding) is cleared.
 */

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "system/zone_spec.hpp"

namespace PHOENIX::Zones {

/**
 * @brief Parameters of a hierarchy build.
 */
struct HierarchyConfig {
    GridSpec grid;                                       ///< Base grid.
    int ring = 18;                                       ///< Ring width R in level cells (ringWidth()).
    RestrictionKind restriction = RestrictionKind::Order4; ///< Restriction kind.
    int base_halo = 0;                                   ///< Halo of the base matrices (flat indices of level 0).
    int atlas_halo = 0;                                  ///< Halo of the atlas matrices (flat indices of levels >= 1).
};

/**
 * @brief Where one zone sits inside its level's atlas.
 */
struct AtlasBlock {
    int zone = 0;   ///< Index of the zone in the hierarchy's zone list.
    int ox = 0;     ///< First atlas column of the block (always 0).
    int oy = 0;     ///< First atlas row of the block.
    int w = 0;      ///< Core width in level cells.
    int h = 0;      ///< Core height in level cells.
    long gx0 = 0;   ///< Global level cell of the first core column (unwrapped, may be negative on a periodic axis).
    long gy0 = 0;   ///< Global level cell of the first core row.
};

/**
 * @brief Atlas, tables and sizes of one level.
 */
struct LevelAtlas {
    int level = 0;           ///< Refinement level.
    long nx = 0;             ///< Cells of the level lattice along x (`N * 2^level`).
    long ny = 0;             ///< Cells of the level lattice along y.
    double dx = 0;           ///< Cell spacing along x [mum].
    double dy = 0;           ///< Cell spacing along y [mum].
    int substeps = 1;        ///< Level steps per base step (`4^level`).
    int width = 0;           ///< Atlas width in cells (multiple of kAtlasPad); level 0: `N` columns.
    int height = 0;          ///< Atlas height in cells; level 0: `N` rows.
    int halo = 0;            ///< Halo of the atlas matrices.
    std::vector<AtlasBlock> blocks; ///< One block per zone of this level, in list order.

    std::vector<int32_t> cell_gx; ///< Per atlas cell (`y*width + x`, no halo): normalized global column, -1 when unused. Empty on level 0.
    std::vector<int32_t> cell_gy; ///< Per atlas cell: normalized global row, -1 when unused.

    std::vector<int32_t> copy_dst; ///< Flat atlas indices of cells filled by copying.
    std::vector<int32_t> copy_src; ///< Flat atlas index of the owner copy, parallel to copy_dst.
    std::vector<int32_t> interp_dst;  ///< Flat atlas indices of cells filled by interpolation.
    std::vector<int32_t> interp_src;  ///< 16 flat parent indices per entry, ordered `jy * 4 + ix` over ascending parent offsets.
    std::vector<uint8_t> interp_type; ///< Per entry: `parity_x + 2 * parity_y` of the child (1 = right/upper child); selects the weight set.
    std::vector<int32_t> restrict_dst; ///< Flat parent indices of every restricted atlas copy.
    std::vector<int32_t> restrict_src; ///< `restrict_taps^2` flat indices of this level per entry, ordered `jy * taps + ix`.
    std::vector<int32_t> zero_dst;     ///< Flat atlas indices of unused cells.

    /**
     * @brief Flat memory index of an atlas cell.
     * @param[in] x [int] Column.
     * @param[in] y [int] Row.
     * @return [int32_t] `(y + halo) * (width + 2 * halo) + x + halo`.
     */
    int32_t flat( int x, int y ) const { return int32_t( ( y + halo ) * ( width + 2 * halo ) + x + halo ); }

    /**
     * @brief Inverse of flat().
     * @param[in] index [int32_t] Flat memory index of an in-grid cell.
     * @param[out] x [int&] Column.
     * @param[out] y [int&] Row.
     */
    void unflat( int32_t index, int& x, int& y ) const {
        const int stride = width + 2 * halo;
        y = index / stride - halo;
        x = index % stride - halo;
    }

    /**
     * @brief Allocated cells including the halo.
     * @return [long] `(width + 2 halo) * (height + 2 halo)`.
     */
    long allocatedCells() const { return long( width + 2 * halo ) * long( height + 2 * halo ); }
};

/**
 * @brief An interpolation table: destination cells, their 16 parent cells and the weight set.
 */
struct InterpolationTable {
    std::vector<int32_t> dst;  ///< Flat atlas indices of the destination cells.
    std::vector<int32_t> src;  ///< 16 flat parent indices per entry, ordered `jy * 4 + ix` over ascending parent offsets.
    std::vector<uint8_t> type; ///< Per entry: `parity_x + 2 * parity_y` of the child; selects the weight set.
};

/**
 * @brief How the core cells of one level of a new hierarchy get their values when the zone set of a running simulation changes.
 */
struct CoreTransfer {
    InterpolationTable interpolate; ///< Owner core cells that did not exist in the previous hierarchy: interpolated from the parent level of the new hierarchy.
    std::vector<int32_t> copy_dst;  ///< Flat atlas indices (new hierarchy) of owner core cells that were owner core cells of the same level before.
    std::vector<int32_t> copy_src;  ///< Flat atlas index of the same global cell in the previous hierarchy's atlas of that level, parallel to copy_dst.
};

/**
 * @brief The base grid plus the packed levels of a validated zone list.
 */
class PatchHierarchy {
   public:
    /**
     * @brief Packs the zones and builds every table.
     * @param[in] config [const HierarchyConfig&] Grid, ring, restriction kind and halos.
     * @param[in] zones [const std::vector<Zone>&] Zones in priority order. Their ranges must already satisfy the basic
     * rules of validateZones() (non-empty, in the domain, every level populated).
     * @throws ZoneError When a ring crosses a non-periodic wall, or a parent cell read by the ring fill or the
     * restriction (2x2 or 4x4 children) lies outside every parent core; the message names the zone.
     */
    PatchHierarchy( const HierarchyConfig& config, const std::vector<Zone>& zones );

    /**
     * @brief Configuration the hierarchy was built with.
     * @return [const HierarchyConfig&] Grid, ring and halos.
     */
    const HierarchyConfig& config() const { return config_; }

    /**
     * @brief Zones in priority order.
     * @return [const std::vector<Zone>&] The zone list.
     */
    const std::vector<Zone>& zones() const { return zones_; }

    /**
     * @brief Levels, index 0 being the base grid.
     * @return [const std::vector<LevelAtlas>&] One entry per level `0..max`.
     */
    const std::vector<LevelAtlas>& levels() const { return levels_; }

    /**
     * @brief Weights of the bicubic interpolation by child parity type.
     * @return [const std::array<std::array<double, 16>, 4>&] `weights[type][jy * 4 + ix]`.
     */
    const std::array<std::array<double, 16>, 4>& interpolationWeights() const { return interp_weights_; }

    /**
     * @brief Weights of the restriction, indexed `jy * taps + ix`.
     * @return [const std::vector<double>&] `taps^2` weights.
     */
    const std::vector<double>& restrictionWeights() const { return restrict_weights_; }

    /**
     * @brief Child offsets of the restriction taps relative to the first child of a parent cell.
     * @return [const std::vector<int>&] `{0, 1}` for the mean, `{-1, 0, 1, 2}` for the fourth-order kernel.
     */
    const std::vector<int>& restrictionOffsets() const { return restrict_offsets_; }

    /**
     * @brief Interpolation table that fills every owner copy of a level's core cells from the parent level.
     * Same stencil, ordering and weight types as `LevelAtlas::interp_*`; used once to initialize a level from its
     * parent. Built on demand because it has an entry per core cell, which is far larger than the ring tables.
     * @param[in] level [int] Level `>= 1`.
     * @return [InterpolationTable] One entry per core cell whose atlas copy is the owner copy.
     * @throws std::out_of_range When @p level has no atlas.
     * @throws ZoneError When a core cell reads a parent cell outside every parent core.
     */
    InterpolationTable coreInterpolation( int level ) const;

    /**
     * @brief Splits the core cells of a level into the ones that keep the value they had in a previous hierarchy and the ones that are new.
     * An owner core cell whose global cell was an owner core cell of the same level in @p previous is copied from there; every other owner core cell is
     * interpolated from the parent level exactly like coreInterpolation(). Ring cells and non-owner copies are not covered: the fill of the level provides them.
     * @param[in] level [int] Level `>= 1` of this hierarchy.
     * @param[in] previous [const PatchHierarchy*] Hierarchy the running state lives in, or null (everything is interpolated).
     * @return [CoreTransfer] The two tables; their union is the table coreInterpolation() builds.
     * @throws std::out_of_range When @p level has no atlas.
     * @throws std::invalid_argument When @p previous has another grid, ring or restriction.
     * @throws ZoneError When a core cell reads a parent cell outside every parent core.
     * @note A level that @p previous does not have is interpolated entirely. Cost: the table is the size of coreInterpolation().
     */
    CoreTransfer coreTransfer( int level, const PatchHierarchy* previous ) const;

    /**
     * @brief Bytes of the transfer tables (copy, interpolation, restriction and zero lists) of every level.
     * The solver uploads exactly these vectors, so the figure holds for the host copy in the hierarchy and for the device copy alike.
     * @return [std::size_t] Sum of the table sizes in bytes.
     */
    std::size_t tableBytes() const;

    /**
     * @brief Bytes of the per-cell global (column, row) maps of every atlas, `2 * int32` per atlas cell.
     * Held on the host by the hierarchy; the solver uploads a halo-padded copy for the envelope helpers.
     * @return [std::size_t] Sum of the map sizes in bytes (without halo).
     */
    std::size_t cellMapBytes() const;

    /**
     * @brief Bytes of the table `coreInterpolation()` builds for one level, the transient peak of the initialization.
     * @param[in] level [int] Level `>= 1`.
     * @return [std::size_t] `69` bytes (16 sources, destination, type) per core cell of the level.
     */
    std::size_t coreInterpolationBytes( int level ) const;

    /**
     * @brief Multi-line startup summary: per level zones, atlas size, memory, substeps and the memory of the transfer tables.
     * @param[in] bytes_per_cell [double] Bytes of the state components per cell at the run precision.
     * @return [std::string] Text without trailing newline.
     */
    std::string describe( double bytes_per_cell ) const;

   private:
    HierarchyConfig config_;                                 ///< Build parameters.
    std::vector<Zone> zones_;                                ///< Zones in priority order.
    std::vector<LevelAtlas> levels_;                         ///< Level 0 and the packed levels.
    std::array<std::array<double, 16>, 4> interp_weights_{}; ///< See interpolationWeights().
    std::vector<double> restrict_weights_;                   ///< See restrictionWeights().
    std::vector<int> restrict_offsets_;                      ///< See restrictionOffsets().
};

}
