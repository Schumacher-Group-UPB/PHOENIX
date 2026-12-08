#pragma once

#ifdef SFML_RENDER

/**
 * @file matrix_panel_state.hpp
 * @brief State of one independent matrix viewer window.
 */

#include <cstddef>
#include <deque>
#include <string>
#include <vector>
#include "imgui.h"
#include "core/types.hpp"
#include "gui/panels/zone_tool.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Everything that feeds the transform and colormap pipeline.
 * A result panel re-renders from its retained host buffer, a full pass over N² values, so that pass
 * is repeated only when one of these changed since the previous frame (edits are made in the header and sidebar).
 */
struct MatrixColorizeKey {
    int    mode = 0, cmap = 0, stride = 0; ///< Display mode, colormap index and subsample stride.
    bool   log = false, manual = false, shift = false, fine = false; ///< Log-scale, manual-range, fft-shift and fine-level flags.
    double mn = 0.0, mx = 0.0; ///< Manual range minimum and maximum.
    /**
     * @brief Member-wise equality over every field.
     * @return [bool] true when every field matches.
     */
    bool operator==( const MatrixColorizeKey& ) const = default;
};

/**
 * @brief State of one independent matrix viewer window.
 */
struct MatrixPanel {
    MatrixColorizeKey colorize_key; ///< Display settings of the previous frame; a difference triggers a re-colorize.
    int     selected      = 0; ///< index into the matrix registry
    int     panel_id      = 0; ///< stable unique ID (never changes)
    ImGuiID saved_dock_id = 0; ///< last known dock node - restored on title change

    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    MatrixPanel() = default;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    MatrixPanel( const MatrixPanel& ) = delete;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    MatrixPanel& operator=( const MatrixPanel& ) = delete;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    MatrixPanel( MatrixPanel&& ) noexcept = default;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     * @return [MatrixPanel&] Reference to this panel.
     */
    MatrixPanel& operator=( MatrixPanel&& ) noexcept = default;
    /**
     * @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
     */
    ~MatrixPanel() = default;

    PixelImage  image;        ///< colorized panel texture.
    bool        open = true;  ///< whether the panel window is open.
    std::string title;        ///< ImGui window ID: "Label###view_N"; the visible part is renumbered by PanelManager::disambiguateTitles()

    std::deque<float> hist_max, hist_min; ///< min/max history for the embedded mini-plot
    static constexpr int kMaxHist = 512;  ///< history ring-buffer capacity.
    int hist_window = kMaxHist; ///< how many samples to show (slider-controlled)

    bool   use_manual_range = false; ///< whether to use the fixed range below.
    double manual_min = 0.0, manual_max = 1.0; ///< fixed colormap range.

    bool log_scale = false; ///< logarithmic display.

    /**
     * @brief View mode: 2D heatmap, 1D line cut, or 3D surface.
     */
    enum class ViewMode { Image2D = 0, LineCut, Surface3D };
    ViewMode view_mode   = ViewMode::Image2D; ///< the selected view mode.
    int      slice_axis  = 0; ///< 0 = X (select column, plot along Y), 1 = Y (select row, plot along X)
    int      slice_index = 0; ///< which column/row index

    int subsample_3d = 4; ///< 3D surface: render every Nth point per axis (stride)

    int download_every   = 1; ///< blit every N published frames (see mirror_serial)
    int download_counter = 0; ///< published-frame counter for the cadence above.

    std::size_t last_mirror_serial = 0; ///< Host display-mirror serial this panel's texture was built from. update() compares it against GuiContext::frame.mirror_serial, since the solver publishes host pixels at its output cadence while the GUI renders at vsync: re-colorizing an unchanged large grid dominated the frame time.

    int colormap_idx = -1; ///< Per-panel colormap: -1 = auto (viko for phase, vik for amplitude).

    DisplayMode display_mode = DisplayMode::Abs2; ///< Display mode for complex matrices.

    bool show_abs_curve = true;  ///< line-cut |z| curve visibility.
    bool show_re_curve  = true;  ///< line-cut Re curve visibility.
    bool show_im_curve  = true;  ///< line-cut Im curve visibility.
    bool show_arg_curve = false; ///< line-cut arg(Z) visibility (hidden by default).
    unsigned linecut_comp_mask = 0; ///< A VIEW over the show_*_curve bools. Layout persistence stores the bools, so the mask is rebuilt from them before componentToggleRow and written back afterwards; the two can never diverge.

    AxisFollow linecut_follow;         ///< per-axis autoscale ("Auto X" / "Auto Y")
    bool       linecut_minimap = true; ///< corner minimap showing the picked cut

    std::vector<float> minimap_thumb; ///< Whole-matrix downsample for the line-cut minimap, rebuilt while the cut samples its data with the same display transform as the 2D blit. Row-major, minimap_h rows by minimap_w cols.
    int                minimap_w = 0, minimap_h = 0; ///< minimap thumbnail dimensions.
    int                minimap_tick = -1; ///< last p.download_counter when built

    /**
     * @brief Line-cut freeze cache: the last sampled slice, re-plotted while frozen.
     *
     * Freeze pins the DATA, not the cut selection: the key includes
     * slice_axis/slice_index, so moving the slider while frozen takes one fresh
     * sample at the new position. Live panels only; a result panel reads its
     * retained buffer directly and never caches.
     */
    struct LineCutKey {
        int  selected = -1, slice_axis = 0, slice_index = 0; ///< selected/slice_axis/slice_index identify the sampled cut.
        bool fft_shift = false; ///< whether the source was FFT-shifted.
        int  N_c = 0, N_r = 0;  ///< grid dimensions the cut was sampled on.
        /**
         * @brief Defaulted equality comparison.
         * @return [bool] True when both keys compare equal member-wise.
         */
        bool operator==( const LineCutKey& ) const = default;
    };
    std::vector<float> frozen_abs, frozen_re, frozen_im, frozen_arg; ///< cached cut components.
    int                frozen_slice_len = 0;   ///< number of samples in the cached cut.
    double             frozen_L_along   = 0.0; ///< physical length along the cut.
    LineCutKey         linecut_cache_key;      ///< key of the cached cut.

    /**
     * @brief 3D surface freeze cache; freeze pins the DATA, as for the line cut.
     *
     * xs/ys are pure geometry and are recomputed every frame from the cached
     * cols/rows. Live panels only.
     */
    struct Surface3DKey {
        int  selected = -1;    ///< registry index of the sampled matrix.
        int  subsample_3d = 0; ///< surface stride.
        int  display_mode = 0; ///< DisplayMode as int.
        bool log_scale = false, fft_shift = false; ///< display transforms.
        int  W = 0, H = 0;     ///< grid dimensions.
        /**
         * @brief Defaulted equality comparison.
         * @return [bool] True when both keys compare equal member-wise.
         */
        bool operator==( const Surface3DKey& ) const = default;
    };
    std::vector<double> frozen_zs;                              ///< cached surface heights.
    int                 frozen_cols_3d = 0, frozen_rows_3d = 0; ///< cached surface dimensions.
    double              frozen_zmin = 0.0, frozen_zmax = 1.0;   ///< cached height range.
    Surface3DKey        surface3d_cache_key;                    ///< key of the cached surface.

    bool request_3d_reset = false; ///< Set by the toolbar Reset view button, consumed (and cleared) by the next Surface3D frame. Harmless while another view mode is active.

    float zoom_scale    = 1.0f;  ///< 2D image zoom: 1.0 = fully zoomed out; max 64.0
    float pan_u         = 0.0f;  ///< horizontal pan in logical UV space [0, 1 - 1/zoom]
    float pan_v         = 0.0f;  ///< vertical pan in logical UV space [0, 1 - 1/zoom]
    bool  square_aspect = true;  ///< letterbox so grid pixels appear square

    bool fft_shift = false; ///< fftshift: remap indices so DC (k=0) is at the centre instead of the corners

    bool frozen = false; ///< Freeze: stop updating this panel while others continue. Disabled for result panels, and that stays true: a result panel owns a retained buffer with no solver attached, so it is frozen for good by construction.

    std::vector<Type::complex> scratch_complex; ///< Host copy of the displayed matrix taken under the display lock, so the colourising runs outside it.
    std::vector<Type::real>    scratch_real;    ///< Real-matrix counterpart of scratch_complex.
    bool visible = true; ///< Whether the window body was drawn last frame; false while collapsed or in a hidden dock tab. PanelManager skips the live blit of an invisible panel and marks it for redraw instead.
    bool needs_redraw = false; ///< One-shot re-blit request for a live panel. The frame loop only calls PanelManager::updateAll() while the solver runs, so a source or colorize change made while paused would never refresh the texture. The toolbar sets this on such a change and the frame loop consumes it through PanelManager::updateDirty().

    bool  is_result  = false; ///< Result panel: the run this panel showed has been stopped. Set by GuiApp::onSessionStopped(). The panel is frozen for good, its registry binding is cleared (selected = -1, so nothing dereferences a detached descriptor) and it renders only from state it owns: its PixelImage, its hist_max/hist_min, the retained source buffer below and the physical extent captured with it. That is what lets a result panel outlive a relaunch at a different --N: nothing on its render path reads the live grid, the registry or live SystemParameters.
    float result_L_x = 0.f, result_L_y = 0.f; ///< L_x/L_y of the run it came from
    double result_t = 0.0; ///< Simulation time when the panel was frozen; the Save-to-PNG filename stamps this for a result panel instead of the live sys.p.t.

    std::vector<Type::complex> result_complex; ///< Retained source data, copied out of the descriptor's host mirror at stop. Keeping only the rendered image would bake the display mode in; the raw values let a result panel keep switching |z|^2, |z|, Re, Im and Phase and its colormap. Exactly one of the two vectors is filled, since real-valued matrices (pump, potential) have no complex host mirror. The host side is always fp64 regardless of device precision.
    std::vector<Type::real>    result_real; ///< Retained real-valued source data of a result panel, used when the matrix has no complex mirror.
    int         result_N_c = 0, result_N_r = 0; ///< grid the buffer was sampled on
    std::string result_label;                   ///< matrix label at capture time
    bool        result_is_complex = false;      ///< which of the two vectors is live

    bool result_dirty = false; ///< Set by any control that changes how the retained buffer is colorized. The re-transform is a full pass over N^2 host values, so it runs only when this is set, never once per frame.

    double result_vmin = 0.0, result_vmax = 0.0; ///< Value range of the retained buffer under the current display mode. Filled by the re-render. hist_max/hist_min stay exactly as the run left them, since they are the time series behind the mini-plot, so the range readout and colorbar of a result panel read these instead.
    bool   result_range_valid = false;           ///< whether the range above is valid.

    /**
     * @brief Host memory this panel holds hostage after a stop.
     * @return [std::size_t] Size in bytes of the retained complex and real result buffers.
     */
    [[nodiscard]] std::size_t retainedBytes() const {
        return result_complex.size() * sizeof( Type::complex )
             + result_real.size() * sizeof( Type::real );
    }

    bool linked_zoom = false; ///< Linked zoom/pan: propagate view changes to other linked panels.

    bool  history_region_pick = false;    ///< History-matrix region selection (sets the global SystemParameters history_matrix_* region; drawn on every 2D panel).
    bool  show_history_region = true;     ///< toolbar: overlay visibility
    bool  show_max_history    = false;    ///< View popover: draw the mini plot of the running maximum over the image corner.
    bool  region_dragging      = false;   ///< left button currently drawing a rectangle
    ImVec2 region_anchor{ 0, 0 };         ///< drag start (screen space)
    ImVec2 region_current{ 0, 0 };        ///< drag current (screen space)

    bool   topology_tool     = false; ///< Topology picker: a click tracks the whole matrix, a drag places a circle whose enclosed charge is tracked.
    bool   topology_dragging = false; ///< left button currently drawing the circle
    ImVec2 topology_anchor{ 0, 0 };   ///< drag start = circle centre (screen space)
    ImVec2 topology_current{ 0, 0 };  ///< drag current (screen space)

    bool line_tool = false; ///< Line-cut picker: hover previews the cut, click starts tracking it.
    int  line_axis = 0;     ///< 0 = fixed col (vertical line), 1 = fixed row (horizontal)

    bool point_tool = false; ///< Point picker: hover previews the crosshair, click starts tracking it.

    bool          zone_tool = false; ///< Zone tool: draw, select, move, resize and delete the staged refinement zones.
    ZoneToolState zone;              ///< State of the Zone tool (picked level, selection, drag in progress).

    bool show_zones       = true; ///< View toggle "Zones": outline every refinement zone block with its level label. Only drawn while the run has zones.
    bool show_fine_levels = true; ///< View toggle "Fine levels": draw the block cores of every refined level at native resolution over the base image, on the base's colour scale.
    std::vector<PixelImage> level_images; ///< Colorized atlas texture of every refined level (index `level - 1`), rebuilt with the base texture while fine levels are shown; empty otherwise.
    std::vector<std::vector<Type::complex>> scratch_levels; ///< Host copy of the displayed matrix's level atlases taken under the display lock, so the colourising runs outside it.

    bool show_colorbar   = true;  ///< draw a thin colorbar on the right edge
    bool show_axis_ticks = true; ///< draw physical coordinate tick marks

    std::string save_status_msg; ///< Save-to-PNG status feedback (shown as tooltip on the Save button)

    bool        env_enabled   = false; ///< Opt-in recompute of a device-computed envelope matrix. A slot whose envelope is computed inside the physics kernel is not materialized on the host matrix, so the panel shows a zeroed matrix until the user enables this. When enabled, the matrix is host-evaluated at `env_time` (or the live sim time) and uploaded on demand, never automatically.
    bool        env_follow_sim = true; ///< evaluate at the live simulation time.
    float       env_time       = 0.f;  ///< evaluation time when not following the sim.
    bool        env_dirty      = false;///< force a recompute on the next frame.
    float       env_last_time  = -1e30f; ///< last time recomputed (change gate).
    std::string env_status;            ///< last recompute status message.
};

}

#endif
