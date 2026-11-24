#pragma once

/**
 * @file topology_window.hpp
 * @brief Topological-charge / vortex tracker window.
 *
 * Renders the AnalysisEngine's topology series: add controls that register a runtime
 * `TopologyTrackSpec`, a track list, the charge/count/winding plots, the latest-vortex
 * table and the per-track trajectory scatter. Also owns the matrix-panel vortex-overlay
 * toggle.
 */

#ifdef SFML_RENDER

#include <string>

#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

constexpr const char* kTopologyWindowId = "Topology##topo"; ///< ImGui window id of the Topology window.

/**
 * @brief Window that adds topological tracks and plots the derived series.
 */
class TopologyWindow {
   public:
    bool open = false; ///< whether the window is shown

    /**
     * @brief Draws the track form, the track list and the derived plots.
     * Selecting a different track copies its spec into the form, so "Apply to
     * selected" edits that track in place while "Add" clones the form into a new
     * one. Removing a row sets loaded_selected_ to a value no index can match,
     * which forces the form to reload from the new selection on the next frame.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    int   matrix_     = 0;      ///< selected matrix registry row for the add controls
    int   scope_      = 0;      ///< 0 = whole matrix, 1 = circle region
    float center_x_   = 0.f;    ///< circle: region centre x
    float center_y_   = 0.f;    ///< circle: region centre y
    float radius_     = 0.f;    ///< circle: region radius
    int   min_radius_ = 1;      ///< vortex: boundary exclusion (cells)
    int   min_size_   = 0;      ///< vortex: reject clusters smaller than N cells (0/1 = off)
    float threshold_  = 0.1f;   ///< vortex: core amplitude must be below this
    float min_dip_    = 0.0f;   ///< vortex: core-dip fraction (0 = off)
    bool  local_min_  = true;   ///< vortex: require the core to be a local amplitude minimum
    int   comp_       = 0;      ///< vortex: processing (complex|abs|abs2|re|im|arg)
    char  tag_[64]    = "";     ///< output label
    int   every_      = 1;      ///< `every`: sample every N cadence hits.
    char  out_[64]    = "topology"; ///< `out`: file-name suffix of the track's CSV.
    int   selected_   = 0;      ///< selected engine topology row
    int   loaded_selected_ = -2; ///< selection whose spec is currently in the form
    bool  show_tracks_ = true;  ///< whether the trajectory scatter is shown

    AxisFollow charge_follow_;  ///< charge/count plot autoscale
    AxisFollow winding_follow_; ///< winding plot autoscale
    AxisFollow traj_follow_;    ///< trajectory plot autoscale

    std::string status_;             ///< last add-track status text
    std::string export_status_;      ///< last export status text
    float       export_status_age_ = 0.f; ///< seconds since the export message
};

}

#endif
