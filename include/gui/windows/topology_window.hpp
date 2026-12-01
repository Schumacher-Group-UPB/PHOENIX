#pragma once

/**
 * @file topology_window.hpp
 * @brief Topological-charge / vortex tracker window.
 *
 * Results come first: the track list, then the charge/count and winding plots, the optional
 * trajectory scatter and a bounded latest-vortex table. The track form (source, scope, vortex
 * definition, labels) lives in a toolbar popover that registers a runtime `TopologyTrackSpec`.
 * The toolbar also owns the matrix-panel vortex-overlay toggle.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

#include "analysis/analysis_specs.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Analysis {
class AnalysisEngine;
}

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
     * @brief Draws the toolbar, the track list and the derived plots and table.
     * Selecting a different track copies its spec into the track form, so "Apply to
     * selected" edits that track in place while "Add track" clones the form into a new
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
    bool  show_tracks_ = false;  ///< whether the trajectory scatter is shown

    AxisFollow charge_follow_;  ///< charge/count plot autoscale
    AxisFollow winding_follow_; ///< winding plot autoscale
    AxisFollow traj_follow_;    ///< trajectory plot autoscale

    std::string status_;             ///< last add-track status text
    ExportStatus export_status_; ///< Message from the last export, shown for about 5 s.

    /**
     * @brief The selected track's series, copied under the display lock.
     */
    struct SeriesData {
        bool                                              have = false;       ///< Whether the engine returned a series for the selected track.
        bool                                              has_region = false; ///< Whether the track is restricted to a circle.
        std::vector<double>                               times, total_charge, vortex_count, winding; ///< Newest samples of each series.
        std::vector<PHOENIX::Analysis::Vortex>            latest_vortices;    ///< Vortices of the newest sample.
        std::vector<PHOENIX::Analysis::VortexTrack>       tracks;             ///< Vortex trajectories.
    };

    /**
     * @brief Copies the selected track's spec into the form when the selection changed.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine holding the tracks.
     */
    void loadSelectedSpec( PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief The track spec described by the form.
     * @param[in] ctx [GuiContext&] Supplies the matrix registry; matrix_ must index it.
     * @param[in] tag [const std::string&] Tag of the track.
     * @return [PHOENIX::Analysis::TopologyTrackSpec] Spec built from the form fields.
     */
    PHOENIX::Analysis::TopologyTrackSpec makeSpec( GuiContext& ctx, const std::string& tag ) const;

    /**
     * @brief Registers a new track from the form, selects it and turns on the stats output channel.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine the track is added to.
     */
    void addTrack( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Rewrites the selected track from the form.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine holding the track.
     */
    void applyToSelected( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Draws the compact toolbar: track settings, vortex overlay, view and export.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine holding the tracks.
     */
    void renderToolbar( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Draws the track form: source and scope, vortex definition, labels and the Add/Apply buttons.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine holding the tracks.
     */
    void renderTrackForm( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Draws the vortex-definition rows of the track form.
     */
    void renderVortexDefinition();

    /**
     * @brief Draws the View popover: trajectory plot toggle and per-plot autoscale.
     */
    void renderViewMenu();

    /**
     * @brief Draws the Export popover body: the selected track's CSV through the engine.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine writing the files.
     */
    void renderExport( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Draws the track list, at most three rows high, with a remove button per row.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] eng [PHOENIX::Analysis::AnalysisEngine&] Engine holding the tracks.
     * @return [bool] True when a track was removed this frame, so the caller skips the rest of the frame.
     */
    bool renderTrackList( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng );

    /**
     * @brief Copies the selected track's newest series under the display lock.
     * @param[in] ctx [GuiContext&] Supplies the display lock.
     * @param[in] eng [PHOENIX::Analysis::AnalysisEngine&] Engine holding the tracks.
     * @return [SeriesData] The copied series; `have` is false when the track has none.
     */
    SeriesData fetchSeries( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) const;

    /**
     * @brief Draws the summary line (time of the last sample, vortex count, net charge, sample count) and divides the remaining height between the plots and the table.
     * @param[in] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] data [const SeriesData&] Series to show.
     */
    void renderResults( GuiContext& ctx, const SeriesData& data );

    /**
     * @brief Draws the net charge and vortex count over time; a single sample is drawn as a marker on an axis spanning 0 to twice its time, and the legend sits beside the plot.
     * @param[in] data [const SeriesData&] Series to plot.
     * @param[in] height [float] Plot height in pixels.
     */
    void renderChargePlot( const SeriesData& data, float height );

    /**
     * @brief Draws the winding number over time.
     * @param[in] data [const SeriesData&] Series to plot.
     * @param[in] height [float] Plot height in pixels.
     */
    void renderWindingPlot( const SeriesData& data, float height );

    /**
     * @brief Draws every vortex trajectory in the system extent.
     * @param[in] ctx [GuiContext&] Supplies the system extent.
     * @param[in] data [const SeriesData&] Trajectories to plot.
     * @param[in] height [float] Plot height in pixels.
     */
    void renderTrajectories( GuiContext& ctx, const SeriesData& data, float height );

    /**
     * @brief Draws the scrollable table of the newest sample's vortices.
     * @param[in] data [const SeriesData&] Vortices to list.
     * @param[in] height [float] Height of the table with its caption, in pixels.
     */
    void renderVortexTable( const SeriesData& data, float height );
};

}

#endif
