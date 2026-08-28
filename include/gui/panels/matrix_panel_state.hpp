#pragma once

#ifdef SFML_RENDER

#include <deque>
#include <string>
#include "imgui.h"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"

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

    // ---- Zoom & pan state for 2D image view ----
    float zoom_scale    = 1.0f;  // 1.0 = fully zoomed out; max 64.0
    float pan_u         = 0.0f;  // horizontal pan in logical UV space [0, 1 - 1/zoom]
    float pan_v         = 0.0f;  // vertical   pan in logical UV space [0, 1 - 1/zoom]
    bool  square_aspect = false; // letterbox so grid pixels appear square

    // fftshift: remap indices so DC (k=0) is at the centre instead of the corners
    bool fft_shift = false;

    // ---- Freeze: stop updating this panel while others continue ----
    bool frozen = false;

    // ---- Result panel: the run this panel showed has been stopped ----
    //
    // Set by GuiApp::onSessionStopped(). A result panel is frozen for good, its
    // registry binding is cleared (selected = -1, so nothing can dereference a
    // detached descriptor) and it renders exclusively from state it OWNS: its
    // PixelImage, its hist_max/hist_min, and the physical extent captured below.
    // That last part is what lets a result panel outlive a relaunch at a
    // different --N: nothing on its render path reads the live grid any more.
    bool  is_result  = false;
    float result_L_x = 0.f, result_L_y = 0.f; // L_x/L_y of the run it came from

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
