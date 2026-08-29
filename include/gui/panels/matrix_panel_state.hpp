#pragma once

#ifdef SFML_RENDER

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

// State of one independent matrix viewer window.
struct MatrixPanel {
    int     selected      = 0; // index into the matrix registry
    int     panel_id      = 0; // stable unique ID (never changes)
    ImGuiID saved_dock_id = 0; // last known dock node - restored on title change

    // Move-only (owns a PixelImage). Lives in std::vector, so move must stay.
    MatrixPanel() = default;
    MatrixPanel( const MatrixPanel& ) = delete;
    MatrixPanel& operator=( const MatrixPanel& ) = delete;
    MatrixPanel( MatrixPanel&& ) noexcept = default;
    MatrixPanel& operator=( MatrixPanel&& ) noexcept = default;
    ~MatrixPanel() = default;

    PixelImage  image;
    bool        open = true;
    std::string title; // ImGui window ID: "Label##view_N"

    // min/max history for the embedded mini-plot
    std::deque<float> hist_max, hist_min;
    static constexpr int kMaxHist = 512;
    int hist_window = kMaxHist; // how many samples to show (slider-controlled)

    // optional fixed colormap range
    bool   use_manual_range = false;
    double manual_min = 0.0, manual_max = 1.0;

    // logarithmic display
    bool log_scale = false;

    // view mode: 2D heatmap, 1D line cut, or 3D surface
    enum class ViewMode { Image2D = 0, LineCut, Surface3D };
    ViewMode view_mode   = ViewMode::Image2D;
    int      slice_axis  = 0; // 0 = X (select column, plot along Y), 1 = Y (select row, plot along X)
    int      slice_index = 0; // which column/row index

    // 3D surface plot options
    int subsample_3d = 4; // render every Nth point per axis (stride)

    // per-panel download cadence
    int download_every   = 1; // blit every N updatePanel calls
    int download_counter = 0;

    // per-panel colormap: -1 = auto (viko for phase, vik for amplitude)
    int colormap_idx = -1;

    // display mode for complex matrices
    DisplayMode display_mode = DisplayMode::Abs2;

    // line-cut component visibility
    bool show_abs_curve = true;
    bool show_re_curve  = true;
    bool show_im_curve  = true;
    bool show_arg_curve = false; // arg(Z) hidden by default
    // linecut_comp_mask is a VIEW over the show_*_curve bools: layout
    // persistence (layout_io.cpp) stores the bools, so the mask is rebuilt from
    // them before componentToggleRow and written back afterwards — the two can
    // never diverge.
    unsigned linecut_comp_mask = 0;

    // ---- Line-cut (1D) view (subplan 02) ----
    AxisFollow linecut_follow;       // per-axis autoscale ("Auto X" / "Auto Y")
    bool       linecut_minimap = true; // corner minimap showing the picked cut

    // Whole-matrix downsample for the line-cut minimap, rebuilt while the line
    // cut samples its data (same display transform as the 2D blit). Row-major
    // with minimap_h rows × minimap_w cols.
    std::vector<float> minimap_thumb;
    int                minimap_w = 0, minimap_h = 0;
    int                minimap_tick = -1; // last p.download_counter when built

    // ---- Line-cut freeze cache (subplan 02, Task 5) ----
    // The last sampled slice, re-plotted while frozen. Freeze pins the DATA,
    // not the cut selection: the key includes slice_axis/slice_index, so moving
    // the slider while frozen takes one fresh sample at the new position.
    // Live panels only — result panels read their retained buffer directly and
    // never cache.
    struct LineCutKey {
        int  selected = -1, slice_axis = 0, slice_index = 0;
        bool fft_shift = false;
        int  N_c = 0, N_r = 0;
        bool operator==( const LineCutKey& ) const = default;
    };
    std::vector<float> frozen_abs, frozen_re, frozen_im, frozen_arg;
    int                frozen_slice_len = 0;
    double             frozen_L_along   = 0.0;
    LineCutKey         linecut_cache_key;

    // ---- 3D surface freeze cache (subplan 02, Task 5) ----
    // Same rule as the line cut: freeze pins the DATA. xs/ys are pure geometry
    // and are recomputed every frame from the cached cols/rows. Live panels only.
    struct Surface3DKey {
        int  selected = -1;
        int  subsample_3d = 0;
        int  display_mode = 0;
        bool log_scale = false, fft_shift = false;
        int  W = 0, H = 0;
        bool operator==( const Surface3DKey& ) const = default;
    };
    std::vector<double> frozen_zs;
    int                 frozen_cols_3d = 0, frozen_rows_3d = 0;
    double              frozen_zmin = 0.0, frozen_zmax = 1.0;
    Surface3DKey        surface3d_cache_key;

    // ---- 3D camera reset (subplan 02, Task 6) ----
    // Set by the toolbar Reset view button, consumed (and cleared) by the next
    // Surface3D frame. Harmless while another view mode is active.
    bool request_3d_reset = false;

    // ---- Zoom & pan state for 2D image view ----
    float zoom_scale    = 1.0f;  // 1.0 = fully zoomed out; max 64.0
    float pan_u         = 0.0f;  // horizontal pan in logical UV space [0, 1 - 1/zoom]
    float pan_v         = 0.0f;  // vertical   pan in logical UV space [0, 1 - 1/zoom]
    bool  square_aspect = true; // letterbox so grid pixels appear square

    // fftshift: remap indices so DC (k=0) is at the centre instead of the corners
    bool fft_shift = false;

    // ---- Freeze: stop updating this panel while others continue ----
    // Freeze is disabled for result panels (matrix_panel_window.cpp) and that
    // stays true: a result panel is frozen for good by construction (it owns a
    // retained buffer and renders from it, no solver attached).
    bool frozen = false;

    // ---- Result panel: the run this panel showed has been stopped ----
    //
    // Set by GuiApp::onSessionStopped(). A result panel is frozen for good, its
    // registry binding is cleared (selected = -1, so nothing can dereference a
    // detached descriptor) and it renders exclusively from state it OWNS: its
    // PixelImage, its hist_max/hist_min, the retained source buffer below and
    // the physical extent captured with it. That is what lets a result panel
    // outlive a relaunch at a different --N: nothing on its render path reads
    // the live grid, the registry, or live SystemParameters any more.
    bool  is_result  = false;
    float result_L_x = 0.f, result_L_y = 0.f; // L_x/L_y of the run it came from
    // Simulation time at the moment the panel was frozen. The Save-to-PNG
    // filename stamps this for a result panel instead of the LIVE sys.p.t,
    // which after a relaunch belongs to a different run entirely.
    double result_t = 0.0;

    // Retained source data, copied out of the descriptor's host mirror at stop
    // (freezePanelsAsResults, while the descriptors are still valid). Keeping
    // only the rendered image would bake the display mode in; the raw values
    // are what lets a result panel keep switching |z|^2 / |z| / Re / Im / Phase
    // and colormaps. Exactly ONE of the two vectors is filled: real-valued
    // matrices (pump, potential) have no complex host mirror at all.
    // Host side is always fp64 regardless of the device precision, so this is
    // std::complex<double> / double.
    std::vector<Type::complex> result_complex;
    std::vector<Type::real>    result_real;
    int         result_N_c = 0, result_N_r = 0; // grid the buffer was sampled on
    std::string result_label;                   // matrix label at capture time
    bool        result_is_complex = false;      // which of the two vectors is live

    // Set by any control that changes how the retained buffer is colorized.
    // The re-transform is a full pass over N^2 host values, so it runs only
    // when this is set — never once per frame.
    bool result_dirty = false;

    // Value range of the retained buffer under the CURRENT display mode, filled
    // by the re-render. hist_max/hist_min stay exactly as the run left them (they
    // are the time series behind the mini-plot), so the range readout and the
    // colorbar of a result panel read these instead once a re-render happened.
    double result_vmin = 0.0, result_vmax = 0.0;
    bool   result_range_valid = false;

    // Host memory this panel holds hostage after a stop.
    [[nodiscard]] std::size_t retainedBytes() const {
        return result_complex.size() * sizeof( Type::complex )
             + result_real.size() * sizeof( Type::real );
    }

    // ---- Linked zoom/pan: propagate view changes to other linked panels ----
    bool linked_zoom = false;

    // ---- History-matrix region selection (sets the global SystemParameters
    // history_matrix_* region; drawn on every 2D panel) ----
    bool  history_region_pick = false;    // toolbar: arms the drag-rectangle picker
    bool  show_history_region = true;     // toolbar: overlay visibility
    bool  region_dragging      = false;   // left button currently drawing a rectangle
    ImVec2 region_anchor{ 0, 0 };         // drag start (screen space)
    ImVec2 region_current{ 0, 0 };        // drag current (screen space)

    // ---- Optional overlays ----
    bool show_colorbar   = true;  // draw a thin colorbar on the right edge
    bool show_axis_ticks = false; // draw physical coordinate tick marks

    // ---- Save-to-PNG status feedback (shown as tooltip on the Save button) ----
    std::string save_status_msg;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
