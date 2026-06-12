#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "misc/colormap.hpp"

namespace PHOENIX::Gui {

// Owns the compiled-in color palettes and their registration with ImPlot
// (2D heatmaps) and ImPlot3D (surface plots).
//
// Palette index convention used everywhere in the GUI:
//   -1   = "auto"  → vik (index 0) for amplitude, viko (index 1) for phase
//   >= 0 = explicit palette index
class ColormapStore {
   public:
    struct Entry {
        std::string  name;
        ColorPalette palette;
    };

    // Load the compiled-in palettes (vik first, viko second — auto relies on this).
    void build();

    // Register all palettes with ImPlot and ImPlot3D. Requires live contexts.
    void registerWithPlotLibs();

    int          count() const { return (int)entries_.size(); }
    const Entry& entry( int i ) const { return entries_[i]; }

    // Palette for direct pixel colorization.
    ColorPalette& resolve( int colormap_idx, bool is_phase );

    // ImPlot colormap id for heatmaps; auto maps to vik. Returns -1 before registration.
    int implotColormap( int colormap_idx ) const;

    // ImPlot3D colormap id for surfaces. Returns -1 before registration.
    int implot3dColormap( int colormap_idx, bool is_phase ) const;

    // "auto / vik / viko / ..." selector combo. Width must be set by caller.
    // Returns true when the selection changed.
    bool combo( const char* id, int& colormap_idx ) const;

   private:
    std::vector<Entry> entries_;
    int                implot_base_   = -1; // index of first custom colormap in ImPlot
    int                implot3d_base_ = -1; // index of first custom colormap in ImPlot3D
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
