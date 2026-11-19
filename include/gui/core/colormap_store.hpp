#pragma once

#ifdef SFML_RENDER

/**
 * @file colormap_store.hpp
 * @brief Compiled-in color palettes and their registration with the plot libs.
 */

#include <string>
#include <vector>
#include "misc/colormap.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Owns the compiled-in color palettes and their registration with ImPlot
 * (2D heatmaps) and ImPlot3D (surface plots).
 *
 * Palette index convention used everywhere in the GUI:
 *   -1   = "auto"  → vik (index 0) for amplitude, viko (index 1) for phase
 *   >= 0 = explicit palette index
 */
class ColormapStore {
   public:
    /**
     * @brief One palette and its display name.
     */
    struct Entry {
        std::string  name;    ///< palette display name.
        ColorPalette palette; ///< the compiled-in palette.
    };

    /**
     * @brief Load the compiled-in palettes (vik first, viko second — auto relies on this).
     */
    void build();

    /**
     * @brief Adds every palette to the plot libraries of the current context.
     * Called once per render surface, because colormap ids are per-context. Every
     * context starts from the same builtins and registers the same palettes in the
     * same order, so the resulting base indices agree and one stored id stays valid
     * everywhere; the assert guards that invariant.
     */
    void registerWithPlotLibs();

    /**
     * @brief Number of loaded palettes.
     * @return [int] Count of entries in the store.
     */
    int          count() const { return (int)entries_.size(); }

    /**
     * @brief Access the entry at @p i (must be < count()).
     * @param[in] i [int] Entry index, in [0, count()).
     * @return [const Entry&] Entry at @p i.
     */
    const Entry& entry( int i ) const { return entries_[i]; }

    /**
     * @brief Returns the palette for an index, falling back to the auto palette when out of range.
     * @param[in] colormap_idx [int] Palette index; out-of-range values select the auto palette.
     * @param[in] is_phase [bool] True for phase data, which selects the phase-specific auto palette.
     * @return [ColorPalette&] Resolved palette; never null-equivalent.
     */
    ColorPalette& resolve( int colormap_idx, bool is_phase );

    /**
     * @brief ImPlot colormap id for heatmaps; auto maps to vik. Returns -1 before registration.
     * @param[in] colormap_idx [int] Palette index; auto (or out of range) maps to vik.
     * @return [int] ImPlot colormap id, or -1 before registration.
     */
    int implotColormap( int colormap_idx ) const;

    /**
     * @brief Offsets a clamped palette index by the base ImPlot3D reported, resolving auto per phase.
     * @param[in] colormap_idx [int] Palette index; clamped into range before use.
     * @param[in] is_phase [bool] True for phase data, which selects the phase-specific auto palette.
     * @return [int] ImPlot3D colormap id (base id plus palette offset).
     */
    int implot3dColormap( int colormap_idx, bool is_phase ) const;

    /**
     * @brief "auto / vik / viko / ..." selector combo. Width must be set by caller.
     * @param[in] id [const char*] ImGui widget id of the combo.
     * @param[in,out] colormap_idx [int&] Selected palette index; updated on selection.
     * @return [bool] true when the selection changed.
     */
    bool combo( const char* id, int& colormap_idx ) const;

   private:
    std::vector<Entry> entries_; ///< loaded palettes (vik first, viko second).
    int                implot_base_   = -1; ///< index of first custom colormap in ImPlot
    int                implot3d_base_ = -1; ///< index of first custom colormap in ImPlot3D
};

}

#endif
