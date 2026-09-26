#pragma once

/**
 * @file topology_window.hpp
 * @brief Topological-charge / vortex tracker window (replaces the old
 *        radial-profile tracker).
 *
 * Renders the AnalysisEngine's topology series: add controls that register a
 * runtime `TopologyTrackSpec`, a track list, the charge/count/winding plots,
 * the latest-vortex table and the per-track trajectory scatter. Also owns the
 * matrix-panel vortex-overlay toggle.
 */

#ifdef SFML_RENDER

#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kTopologyWindowId = "Topology##topo";

class TopologyWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    int   matrix_     = 0;      ///< selected matrix registry row for the add controls
    float center_x_   = 0.f;    ///< add-controls region centre x
    float center_y_   = 0.f;    ///< add-controls region centre y
    float radius_     = 0.f;    ///< add-controls region radius (0 = whole grid)
    int   min_radius_ = 1;      ///< add-controls boundary exclusion (cells)
    float threshold_  = 0.1f;   ///< add-controls min corner amplitude
    char  tag_[64]    = "";     ///< add-controls output label
    int   selected_   = 0;      ///< selected engine topology row
    bool  show_tracks_ = true;  ///< whether the trajectory scatter is shown

    std::string status_;             ///< last add-track status text
    std::string export_status_;      ///< last export status text
    float       export_status_age_ = 0.f; ///< seconds since the export message
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
