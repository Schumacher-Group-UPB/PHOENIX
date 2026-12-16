#pragma once

#ifdef SFML_RENDER

/**
 * @file zone_view.hpp
 * @brief Where the blocks of the refinement zones lie on the displayed image, shared by the 2D matrix view's outlines, fine-level overlay and hover readout.
 *
 * Coordinates follow the GUI convention of grid_sampling.hpp: the image is the N base cells drawn around the N nodes, and a cell of level `l`
 * (global index `g` on the lattice of `N * 2^l` cells) spans the image fractions `[g / (N 2^l), (g + 1) / (N 2^l))`, which is imageFrac() of its edge coordinates.
 */

#include <vector>
#include "imgui.h"
#include "core/types.hpp"
#include "gui/render/value_transform.hpp"
#include "system/patch_hierarchy.hpp"

namespace PHOENIX::Gui {

/**
 * @brief One rectangle of a zone block's core on the level lattice, after splitting a block that wraps over a periodic edge.
 */
struct ZonePiece {
    int  level = 0;  ///< Refinement level of the block.
    int  zone = 0;   ///< Index of the zone in the hierarchy's zone list.
    int  ax = 0;     ///< Atlas column of the piece's first cell.
    int  ay = 0;     ///< Atlas row of the piece's first cell.
    int  w = 0;      ///< Width in level cells.
    int  h = 0;      ///< Height in level cells.
    long gx0 = 0;    ///< Global level column of the first cell, wrapped into `[0, N 2^level)`.
    long gy0 = 0;    ///< Global level row of the first cell, wrapped into `[0, N 2^level)`.
    long nx = 1;     ///< Cells of the level lattice along x.
    long ny = 1;     ///< Cells of the level lattice along y.
};

/**
 * @brief Draws a dashed rectangle outline.
 * @param[in,out] dl [ImDrawList*] Draw list.
 * @param[in] p0 [ImVec2] Top-left corner.
 * @param[in] p1 [ImVec2] Bottom-right corner.
 * @param[in] col [ImU32] Line colour.
 * @param[in] thickness [float] Line width in pixels.
 * @param[in] dash [float] Dash length in pixels.
 * @param[in] gap [float] Gap length in pixels.
 */
void addDashedRect( ImDrawList* dl, ImVec2 p0, ImVec2 p1, ImU32 col, float thickness, float dash, float gap );

/**
 * @brief Splits every block core of the hierarchy into pieces that lie inside the domain.
 * A block of a periodic axis that crosses the domain edge becomes two pieces per crossed axis (up to four); every other block is one piece.
 * @param[in] hierarchy [const Zones::PatchHierarchy&] Atlas layout of the run's refinement levels.
 * @return [std::vector<ZonePiece>] Pieces ordered by level, then block (coarse levels first, so drawing in order puts fine levels on top).
 */
std::vector<ZonePiece> zonePieces( const Zones::PatchHierarchy& hierarchy );

/**
 * @brief The piece of a level that contains a global cell.
 * @param[in] pieces [const std::vector<ZonePiece>&] Result of zonePieces().
 * @param[in] level [int] Refinement level to search.
 * @param[in] gx [long] Global column on the level lattice.
 * @param[in] gy [long] Global row on the level lattice.
 * @return [const ZonePiece*] The first piece covering the cell, or nullptr when no core of the level does.
 */
const ZonePiece* findZonePiece( const std::vector<ZonePiece>& pieces, int level, long gx, long gy );

/**
 * @brief Range of a display component over the block cores of every refined level.
 * @param[in] hierarchy [const Zones::PatchHierarchy&] Atlas layout of the run's refinement levels.
 * @param[in] atlases [const std::vector<std::vector<Type::complex>>&] Host atlas of every refined level (index `level - 1`), `width * height` cells each; a level with an empty atlas is skipped.
 * @param[in] mode [DisplayMode] Component reduced from each complex value.
 * @param[out] lo [double&] Smallest raw (pre-log) component value over the cores.
 * @param[out] hi [double&] Largest raw component value over the cores.
 * @return [bool] true when at least one core cell was read.
 */
bool levelCoreRange( const Zones::PatchHierarchy& hierarchy, const std::vector<std::vector<Type::complex>>& atlases,
                     DisplayMode mode, double& lo, double& hi );

}

#endif
