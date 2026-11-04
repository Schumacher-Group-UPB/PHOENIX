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
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

/** @brief State of one independent matrix viewer window. */
struct MatrixPanel {
    int     selected      = 0; ///< index into the matrix registry
    int     panel_id      = 0; ///< stable unique ID (never changes)
    ImGuiID saved_dock_id = 0; ///< last known dock node - restored on title change

    /** @brief Move-only (owns a PixelImage). Lives in std::vector, so move must stay. */
    MatrixPanel() = default;
    MatrixPanel( const MatrixPanel& ) = delete;
    MatrixPanel& operator=( const MatrixPanel& ) = delete;
    MatrixPanel( MatrixPanel&& ) noexcept = default;
    MatrixPanel& operator=( MatrixPanel&& ) noexcept = default;
    ~MatrixPanel() = default;

    PixelImage  image;        ///< colorized panel texture.
    bool        open = true;  ///< whether the panel window is open.
    std::string title;        ///< ImGui window ID: "Label##view_N"

    std::deque<float> hist_max, hist_min; ///< min/max history for the embedded mini-plot
    static constexpr int kMaxHist = 512;  ///< history ring-buffer capacity.
    int hist_window = kMaxHist; ///< how many samples to show (slider-controlled)

    bool   use_manual_range = false; ///< whether to use the fixed range below.
    double manual_min = 0.0, manual_max = 1.0; ///< fixed colormap range.

    bool log_scale = false; ///< logarithmic display.

    /** @brief View mode: 2D heatmap, 1D line cut, or 3D surface. */
    enum class ViewMode { Image2D = 0, LineCut, Surface3D };
    ViewMode view_mode   = ViewMode::Image2D; ///< the selected view mode.
    int      slice_axis  = 0; ///< 0 = X (select column, plot along Y), 1 = Y (select row, plot along X)
    int      slice_index = 0; ///< which column/row index

    int subsample_3d = 4; ///< 3D surface: render every Nth point per axis (stride)

    int download_every   = 1; ///< blit every N published frames (see mirror_serial)
    int download_counter = 0; ///< published-frame counter for the cadence above.

    /**
     * @brief Host display-mirror serial this panel's texture was built from.
     *
     * update() compares it against GuiContext::frame.mirror_serial: the solver
     * publishes new host pixels at its output cadence (≥ 100 ms), while the GUI
     * renders at vsync. Re-colorizing and re-uploading the texture on every
     * rendered frame was pure waste and dominated the frame time of large
     * grids, so the texture is rebuilt only when the data behind it changed.
     */
    std::size_t last_mirror_serial = 0;

    /** @brief Per-panel colormap: -1 = auto (viko for phase, vik for amplitude). */
    int colormap_idx = -1;

    /** @brief Display mode for complex matrices. */
    DisplayMode display_mode = DisplayMode::Abs2;

    bool show_abs_curve = true;  ///< line-cut |z| curve visibility.
    bool show_re_curve  = true;  ///< line-cut Re curve visibility.
    bool show_im_curve  = true;  ///< line-cut Im curve visibility.
    bool show_arg_curve = false; ///< line-cut arg(Z) visibility (hidden by default).
    /**
     * @brief linecut_comp_mask is a VIEW over the show_*_curve bools: layout
     * persistence (layout_io.cpp) stores the bools, so the mask is rebuilt from
     * them before componentToggleRow and written back afterwards — the two can
     * never diverge.
     */
    unsigned linecut_comp_mask = 0;

    /** @brief Line-cut (1D) view state. */
    AxisFollow linecut_follow;         ///< per-axis autoscale ("Auto X" / "Auto Y")
    bool       linecut_minimap = true; ///< corner minimap showing the picked cut

    /**
     * @brief Whole-matrix downsample for the line-cut minimap, rebuilt while the line
     * cut samples its data (same display transform as the 2D blit). Row-major
     * with minimap_h rows × minimap_w cols.
     */
    std::vector<float> minimap_thumb;
    int                minimap_w = 0, minimap_h = 0; ///< minimap thumbnail dimensions.
    int                minimap_tick = -1; ///< last p.download_counter when built

    /**
     * @brief Line-cut freeze cache. The last sampled slice, re-plotted while frozen.
     * Freeze pins the DATA, not the cut selection: the key includes
     * slice_axis/slice_index, so moving the slider while frozen takes one fresh
     * sample at the new position. Live panels only — result panels read their
     * retained buffer directly and never cache.
     */
    struct LineCutKey {
        /** @brief selected/slice_axis/slice_index identify the sampled cut. */
        int  selected = -1, slice_axis = 0, slice_index = 0;
        bool fft_shift = false; ///< whether the source was FFT-shifted.
        int  N_c = 0, N_r = 0;  ///< grid dimensions the cut was sampled on.
        /** @brief Defaulted equality comparison. */
        bool operator==( const LineCutKey& ) const = default;
    };
    std::vector<float> frozen_abs, frozen_re, frozen_im, frozen_arg; ///< cached cut components.
    int                frozen_slice_len = 0;   ///< number of samples in the cached cut.
    double             frozen_L_along   = 0.0; ///< physical length along the cut.
    LineCutKey         linecut_cache_key;      ///< key of the cached cut.

    /**
     * @brief 3D surface freeze cache. Same rule as the line cut: freeze pins the DATA.
     * xs/ys are pure geometry and are recomputed every frame from the cached
     * cols/rows. Live panels only.
     */
    struct Surface3DKey {
        int  selected = -1;    ///< registry index of the sampled matrix.
        int  subsample_3d = 0; ///< surface stride.
        int  display_mode = 0; ///< DisplayMode as int.
        bool log_scale = false, fft_shift = false; ///< display transforms.
        int  W = 0, H = 0;     ///< grid dimensions.
        /** @brief Defaulted equality comparison. */
        bool operator==( const Surface3DKey& ) const = default;
    };
    std::vector<double> frozen_zs;                              ///< cached surface heights.
    int                 frozen_cols_3d = 0, frozen_rows_3d = 0; ///< cached surface dimensions.
    double              frozen_zmin = 0.0, frozen_zmax = 1.0;   ///< cached height range.
    Surface3DKey        surface3d_cache_key;                    ///< key of the cached surface.

    /**
     * @brief Set by the toolbar Reset view button, consumed (and cleared) by the next
     * Surface3D frame. Harmless while another view mode is active.
     */
    bool request_3d_reset = false;

    float zoom_scale    = 1.0f;  ///< 2D image zoom: 1.0 = fully zoomed out; max 64.0
    float pan_u         = 0.0f;  ///< horizontal pan in logical UV space [0, 1 - 1/zoom]
    float pan_v         = 0.0f;  ///< vertical   pan in logical UV space [0, 1 - 1/zoom]
    bool  square_aspect = true;  ///< letterbox so grid pixels appear square

    /** @brief fftshift: remap indices so DC (k=0) is at the centre instead of the corners */
    bool fft_shift = false;

    /**
     * @brief Freeze: stop updating this panel while others continue. Freeze is disabled
     * for result panels (matrix_panel_window.cpp) and that stays true: a result
     * panel is frozen for good by construction (it owns a retained buffer and
     * renders from it, no solver attached).
     */
    bool frozen = false;

    /**
     * @brief One-shot re-blit request for a LIVE panel.
     *
     * The frame loop only calls PanelManager::updateAll() while the solver runs,
     * so a source or colorize change made while paused/stopped would never
     * refresh the texture. The toolbar sets this on such a change; the frame loop
     * consumes it (even when paused) through PanelManager::updateDirty().
     */
    bool needs_redraw = false;

    /**
     * @brief Result panel: the run this panel showed has been stopped.
     *
     * Set by GuiApp::onSessionStopped(). A result panel is frozen for good, its
     * registry binding is cleared (selected = -1, so nothing can dereference a
     * detached descriptor) and it renders exclusively from state it OWNS: its
     * PixelImage, its hist_max/hist_min, the retained source buffer below and
     * the physical extent captured with it. That is what lets a result panel
     * outlive a relaunch at a different --N: nothing on its render path reads
     * the live grid, the registry, or live SystemParameters any more.
     */
    bool  is_result  = false;
    float result_L_x = 0.f, result_L_y = 0.f; ///< L_x/L_y of the run it came from
    /**
     * @brief Simulation time at the moment the panel was frozen. The Save-to-PNG
     * filename stamps this for a result panel instead of the LIVE sys.p.t,
     * which after a relaunch belongs to a different run entirely.
     */
    double result_t = 0.0;

    /**
     * @brief Retained source data, copied out of the descriptor's host mirror at stop
     * (freezePanelsAsResults, while the descriptors are still valid). Keeping
     * only the rendered image would bake the display mode in; the raw values
     * are what lets a result panel keep switching |z|^2 / |z| / Re / Im / Phase
     * and colormaps. Exactly ONE of the two vectors is filled: real-valued
     * matrices (pump, potential) have no complex host mirror at all.
     * Host side is always fp64 regardless of the device precision, so this is
     * std::complex<double> / double.
     */
    std::vector<Type::complex> result_complex;
    std::vector<Type::real>    result_real;
    int         result_N_c = 0, result_N_r = 0; ///< grid the buffer was sampled on
    std::string result_label;                   ///< matrix label at capture time
    bool        result_is_complex = false;      ///< which of the two vectors is live

    /**
     * @brief Set by any control that changes how the retained buffer is colorized.
     * The re-transform is a full pass over N^2 host values, so it runs only
     * when this is set — never once per frame.
     */
    bool result_dirty = false;

    /**
     * @brief Value range of the retained buffer under the CURRENT display mode, filled
     * by the re-render. hist_max/hist_min stay exactly as the run left them (they
     * are the time series behind the mini-plot), so the range readout and the
     * colorbar of a result panel read these instead once a re-render happened.
     */
    double result_vmin = 0.0, result_vmax = 0.0; ///< retained-buffer value range.
    bool   result_range_valid = false;           ///< whether the range above is valid.

    /** @brief Host memory this panel holds hostage after a stop. */
    [[nodiscard]] std::size_t retainedBytes() const {
        return result_complex.size() * sizeof( Type::complex )
             + result_real.size() * sizeof( Type::real );
    }

    /** @brief Linked zoom/pan: propagate view changes to other linked panels. */
    bool linked_zoom = false;

    /**
     * @brief History-matrix region selection (sets the global SystemParameters
     * history_matrix_* region; drawn on every 2D panel).
     */
    bool  history_region_pick = false;    ///< toolbar: arms the drag-rectangle picker
    bool  show_history_region = true;     ///< toolbar: overlay visibility
    bool  region_dragging      = false;   ///< left button currently drawing a rectangle
    ImVec2 region_anchor{ 0, 0 };         ///< drag start (screen space)
    ImVec2 region_current{ 0, 0 };        ///< drag current (screen space)

    /**
     * @brief Topology picker: a click tracks the whole matrix, a drag places a
     * circle whose enclosed charge is tracked.
     */
    bool   topology_tool     = false; ///< toolbar: arms the topology picker
    bool   topology_dragging = false; ///< left button currently drawing the circle
    ImVec2 topology_anchor{ 0, 0 };   ///< drag start = circle centre (screen space)
    ImVec2 topology_current{ 0, 0 };  ///< drag current (screen space)

    /** @brief Line-cut picker: hover previews the cut, click starts tracking it. */
    bool line_tool = false; ///< toolbar: arms the line picker
    int  line_axis = 0;     ///< 0 = fixed col (vertical line), 1 = fixed row (horizontal)

    /** @brief Point picker: hover previews the crosshair, click starts tracking it. */
    bool point_tool = false; ///< toolbar: arms the point picker

    bool show_colorbar   = true;  ///< draw a thin colorbar on the right edge
    bool show_axis_ticks = false; ///< draw physical coordinate tick marks

    std::string save_status_msg; ///< Save-to-PNG status feedback (shown as tooltip on the Save button)

    /**
     * @brief Collapsed-toolbar group panels (one flag per bubble). Toggled by the
     * toolbar bubbles; several may be open at once. Not persisted, so panels start
     * closed.
     */
    bool card_source = false, card_scale = false, card_view = false, card_interaction = false,
         card_history = false, card_track = false, card_export = false;

    /**
     * @brief Opt-in recompute of a DEVICE-computed envelope matrix.
     *
     * A slot whose envelope is computed inside the physics kernel is not
     * materialized on the host/device matrix (that would be a second, redundant
     * evaluation), so the panel shows a zeroed matrix until the user enables
     * this. When enabled, the matrix is host-evaluated at `env_time` (or the live
     * sim time) and uploaded, on demand — never automatically.
     */
    bool        card_envelope = false; ///< toolbar: the Envelope card is expanded.
    bool        env_enabled   = false; ///< recompute this device envelope for display.
    bool        env_follow_sim = true; ///< evaluate at the live simulation time.
    float       env_time       = 0.f;  ///< evaluation time when not following the sim.
    bool        env_dirty      = false;///< force a recompute on the next frame.
    float       env_last_time  = -1e30f; ///< last time recomputed (change gate).
    std::string env_status;            ///< last recompute status message.
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
