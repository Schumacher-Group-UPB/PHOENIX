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
    /** @brief One palette and its display name. */
    struct Entry {
        std::string  name;    ///< palette display name.
        ColorPalette palette; ///< the compiled-in palette.
    };

    /** @brief Load the compiled-in palettes (vik first, viko second — auto relies on this). */
    void build();

    /** @brief Register all palettes with ImPlot and ImPlot3D. Requires live contexts. */
    void registerWithPlotLibs();

    /** @brief Number of loaded palettes. */
    int          count() const { return (int)entries_.size(); }

    /** @brief Access the entry at @p i (must be < count()). */
    const Entry& entry( int i ) const { return entries_[i]; }

    /** @brief Palette for direct pixel colorization. */
    ColorPalette& resolve( int colormap_idx, bool is_phase );

    /** @brief ImPlot colormap id for heatmaps; auto maps to vik. Returns -1 before registration. */
    int implotColormap( int colormap_idx ) const;

    /** @brief ImPlot3D colormap id for surfaces. Returns -1 before registration. */
    int implot3dColormap( int colormap_idx, bool is_phase ) const;

    /**
     * @brief "auto / vik / viko / ..." selector combo. Width must be set by caller.
     * @return true when the selection changed.
     */
    bool combo( const char* id, int& colormap_idx ) const;

   private:
    std::vector<Entry> entries_; ///< loaded palettes (vik first, viko second).
    int                implot_base_   = -1; ///< index of first custom colormap in ImPlot
    int                implot3d_base_ = -1; ///< index of first custom colormap in ImPlot3D
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
