#pragma once

/**
 * @file snapshot_compare_window.hpp
 * @brief Side-by-side + difference comparison of snapshots and live state.
 */

#ifdef SFML_RENDER

#include <cstddef>
#include <string>
#include <vector>
#include "imgui.h"
#include "gui/widgets/plot_controls.hpp"
#include "analysis/snapshot_compare.hpp"
#include "gui/render/pixel_blit.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/windows/snapshot_manager.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Side-by-side + difference comparison of in-memory state.
 *
 * Two linked 2D field views (A and B), a computed difference/phase panel, and a scalar
 * metric readout. Every side picks its own source: a stored snapshot, the live solver
 * state, or a loaded `.phoenix` snapshot.
 * @note READ-ONLY: probing live state happens under a ScopedSolverPause (a consistent
 * host copy is captured, never a GPU pointer); nothing here mutates solver state or the
 * snapshot list.
 */
class SnapshotCompareWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the source row, the toolbar, the three canvases and the metrics table.
     * Every control only marks the state dirty; one rebuild runs at the end of the
     * frame, so a frame with several edits still blits once. The window carries
     * NoScrollWithMouse because the canvases consume the wheel for zoom, and a wheel
     * over a plot must zoom rather than scroll the panel. The live-refresh cadence is
     * an independent background timer: it fires even while its group is collapsed.
     * The plot area is captured before the canvases are laid out, because
     * GetContentRegionAvail shrinks as widgets consume space and would starve a
     * later column.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief Open the window comparing the given snapshot (left side) against the live
     * state (when a solver exists), else against an empty right side. @p snapshot_index
     * is a snapshot-list index.
     * The right side defaults to the live state when a solver exists, otherwise it
     * stays empty so the user has to pick on purpose. An empty field name means the
     * first declared state component.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and snapshot manager.
     * @param[in] snapshot_index [int] Snapshot-list index placed on the left side.
     */
    void openCompareSnapshot( GuiContext& ctx, int snapshot_index );

   private:
    /**
     * @brief The source of one side.
     */
    enum class SourceType {
        None,     ///< no source selected.
        Snapshot, ///< a stored snapshot from the snapshot list.
        Live,     ///< the live solver state.
        Project,  ///< a loaded `.phoenix` snapshot.
    };
    /**
     * @brief Which source a side is showing and its index within that source.
     */
    struct Side {
        SourceType type  = SourceType::None; ///< source kind
        int        index = -1;               ///< snapshot-list / project-snapshot index
    };

    /**
     * @brief One selectable field: a declared state-component name + display label.
     */
    struct FieldEntry {
        std::string name;  ///< declared state-component name (the snapshot key)
        std::string label; ///< display label
    };

    /**
     * @brief Build the field list from the active system document's declared `state`
     * matrices, keyed by declared name so any component count works.
     * @return [std::vector<FieldEntry>] Declared state components, each with its display label.
     */
    std::vector<FieldEntry> buildFieldEntries() const;

    /**
     * @brief Resolve one side's host field data, grid and human label.
     * A Live side is probed under a solver pause (a no-op when none drove it), so the
     * download is one consistent state rather than a torn mid-iteration copy.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and snapshot manager.
     * @param[in] s [const Side&] Side whose source is resolved.
     * @param[in] field [const std::string&] Declared state-component name to fetch; empty selects the first component.
     * @param[in,out] out [Type::host_vector<Type::complex>&] Receives the field values, row-major.
     * @param[in,out] N_c [std::size_t&] Receives the grid width in cells.
     * @param[in,out] N_r [std::size_t&] Receives the grid height in cells.
     * @param[in,out] label [std::string&] Receives the human-readable name of the source.
     * @return [bool] false when the side has no data: no solver for a Live side, an empty
     *         stored snapshot, or a field that source does not carry.
     */
    bool resolveSide( GuiContext& ctx, const Side& s, const std::string& field,
                      Type::host_vector<Type::complex>& out,
                      std::size_t& N_c, std::size_t& N_r, std::string& label );

    /**
     * @brief Rebuild the A/B/difference images and the metric table. Called only when
     * dirty_.
     * The difference image is built from the downsampled display fields, which share
     * one downsample so their indices align, while the metrics always compare the
     * full fields. Normalising divides by the larger amplitude, not its square, so
     * the delta reads as a relative change while the colorbar still shows scaled
     * values. The energy metric is a Gross-Pitaevskii functional, so it is only
     * computed when the active system declares h_bar_s, m_eff and g_c; those are the
     * scaled values the kernels integrate with, deliberately not the SI `h_bar`.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and snapshot manager.
     */
    void rebuild( GuiContext& ctx );

    /**
     * @brief Display mode used to colorize the difference field.
     * @return [DisplayMode] Abs, Abs² or Re for a complex delta, and a fixed mode for the scalar
     *         deltas that have only one sensible rendering.
     */
    DisplayMode deltaDisplayMode() const;

    /**
     * @brief Downsample @p full (N_c×N_r) to a capped display grid for rendering, so a
     * huge lattice never allocates a full-res vertex grid.
     * A grid larger than kMaxDim_ on either axis keeps its aspect ratio and is capped
     * there, so three canvases never hold full-resolution vertex grids; the metrics
     * keep using the full field.
     * @param[in] full [const Type::host_vector<Type::complex>&] Full-resolution field, row-major.
     * @param[in] N_c [std::size_t] Field width in cells.
     * @param[in] N_r [std::size_t] Field height in cells.
     * @param[in,out] ds_c [int&] Receives the display width.
     * @param[in,out] ds_r [int&] Receives the display height.
     * @return [Type::host_vector<Type::complex>] The field resampled to the display grid.
     * @note Nearest-neighbour sampling; metrics always use the FULL field.
     */
    Type::host_vector<Type::complex> makeDisplayField( const Type::host_vector<Type::complex>& full,
                                                       std::size_t N_c, std::size_t N_r,
                                                       int& ds_c, int& ds_r ) const;

    /**
     * @brief Draws one field canvas with the shared overlays and pick readout.
     * The item is forced to at least one pixel wide because ImGui asserts on a
     * zero-size item and a squeezed pane can report an available width of zero.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps and tracked series.
     * @param[in,out] img [PixelImage&] Image the field is colorized into.
     * @param[in] avail [ImVec2] Region available to the canvas, in pixels.
     * @param[in] interactive [bool] Whether this canvas drives the shared zoom/pan state.
     * @param[in] data [const Type::host_vector<Type::complex>&] Display-grid field values, row-major.
     * @param[in] vmin [double] Lower colormap bound.
     * @param[in] vmax [double] Upper colormap bound.
     * @param[in] mode [DisplayMode] Component of the complex values that is shown.
     */
    void renderFieldCanvas( GuiContext& ctx, PixelImage& img, ImVec2 avail, bool interactive,
                            const Type::host_vector<Type::complex>& data,
                            double vmin, double vmax, DisplayMode mode );

    /**
     * @brief Side source selector + view controls. Returns true on change.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot list and solver.
     * @param[in] id [const char*] ImGui id prefix of the combos.
     * @param[in,out] side [Side&] Side whose source and index are edited.
     * @return [bool] true when the selection changed.
     */
    bool renderSourceCombo( GuiContext& ctx, const char* id, Side& side );

    /**
     * @brief Draws the labelled source row: side A, side B and the compared field.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot list and solver.
     * @return [bool] true when a source or the field changed.
     */
    bool renderSourceRow( GuiContext& ctx );

    /**
     * @brief Draws the View popover body: colormap, component, log scale, FFT shift, colorbar, axes, aspect and zoom reset.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps.
     * @return [bool] true when a setting that needs a rebuild changed.
     */
    bool renderViewBody( GuiContext& ctx );

    /**
     * @brief Draws the Difference popover body: how A and B are subtracted and displayed.
     * @return [bool] true when a setting that needs a rebuild changed.
     */
    bool renderDifferenceBody();

    /**
     * @brief Draws the Live popover body: follow a live source automatically, its cadence and a manual refresh.
     * @param[in] has_solver [bool] A solver exists; without one the controls are disabled.
     * @param[in] has_live [bool] One of the sides is the live state; only then the spinner runs.
     */
    void renderLiveBody( bool has_solver, bool has_live );

    /**
     * @brief Draws the A, B and difference canvases with their captions and the splitter below them.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps.
     * @param[in] plot_region [ImVec2] Region available to the row, captured before layout.
     */
    void renderCanvases( GuiContext& ctx, ImVec2 plot_region );

    /**
     * @brief Draws the metrics table of the full fields, when they were compared.
     */
    void renderMetrics() const;

    Side             side_a_, side_b_;        ///< source of the A and B sides
    std::string      field_;                  ///< compared state-component name (empty => first)

    int  colormap_idx_ = -1;     ///< -1 == auto
    int  display_mode_ = 0;      ///< DisplayMode int (Abs2/../Phase)
    bool square_aspect_ = true;  ///< keep a square aspect ratio
    bool fft_shift_     = false; ///< apply an FFT shift to the display
    bool log_scale_     = false; ///< use a log color scale
    bool show_colorbar_   = true;  ///< draw the colorbar
    bool show_axis_ticks_ = false; ///< draw axis ticks

    float zoom_ = 1.0f, pan_u_ = 0.0f, pan_v_ = 0.0f; ///< Shared zoom/pan (the "linked" part of side-by-side).

    float plot_split_ = 0.42f; ///< Plot-region fraction of the available height, adjusted by the draggable divider between the plots and the metrics table.

    bool         live_refresh_   = false; ///< Live-source auto-refresh (mirrors the FFT recompute cadence pattern).
    FftCadence   refresh_cadence_;       ///< every_frame + interval_s
    FftTimePoint refresh_last_{};        ///< time of the last live refresh
    float        spinner_nextdot_ = 0.f; ///< spinner dot phase
    float        spinner_phase_   = 0.f; ///< accumulated spinner rotation

    int  delta_kind_    = 0;     ///< Difference config.
    int  delta_display_ = 0;     ///< for Complex delta: 0=|.|, 1=|.|², 2=Re
    bool normalize_     = false; ///< normalize the difference field

    Type::host_vector<Type::complex> a_data_, b_data_; ///< Resolved A/B field data (full grid, for metrics) and their capped display versions (for rendering).
    Type::host_vector<Type::complex> a_disp_, b_disp_, delta_disp_; ///< Capped display versions of the A and B fields and of their difference.
    int   a_dw_ = 0, a_dh_ = 0, b_dw_ = 0, b_dh_ = 0, delta_dw_ = 0, delta_dh_ = 0; ///< display grid sizes
    std::size_t a_N_ = 0, a_Nr_ = 0, b_N_ = 0, b_Nr_ = 0; ///< full grid sizes
    std::string a_label_, b_label_;                        ///< side labels
    double      a_raw_min_ = 0.0, a_raw_max_ = 1.0;        ///< side A raw range
    double      b_raw_min_ = 0.0, b_raw_max_ = 1.0;        ///< side B raw range
    double      delta_raw_min_ = 0.0, delta_raw_max_ = 1.0; ///< difference raw range

    PixelImage img_a_, img_b_, img_delta_; ///< cached display images
    bool       dirty_ = true;              ///< whether a rebuild is pending
    bool       has_a_ = false, has_b_ = false, has_delta_ = false; ///< which images are valid
    Analysis::FieldComparison metrics_;    ///< last computed comparison metrics
    bool                      metrics_valid_ = false; ///< whether metrics_ is valid

    static constexpr std::size_t kMaxDim_ = 512; ///< Display images cap their resolution to this so a huge grid never allocates a full-res vertex grid: the field is nearest-neighbour downsampled to a kMaxDim_×kMaxDim_ display grid, while metrics still use the full field. @note The matrix-panel path keeps the full WxH image and uses a stride; this tool pins the image size because it holds three of them.
};

}

#endif
