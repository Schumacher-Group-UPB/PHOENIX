#pragma once

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// Persisted view-state of one matrix panel: every toolbar-settable field,
// minus runtime-only artifacts (texture, min/max history, dock node, status).
// See matrix_panel_state.hpp for the live counterpart. Layout = view state
// only; simulation data is handled by the project files.
struct PanelLayoutState {
    int    panel_id = 0; // stable per-panel id — the "##view_<id>" suffix

    std::string matrix_label;     // registry label, resolved to an index on load
    int         view_mode    = 0; // MatrixPanel::ViewMode
    int         display_mode = 0; // DisplayMode
    int         colormap_idx = -1;

    bool   log_scale        = false;
    bool   use_manual_range = false;
    double manual_min       = 0.0;
    double manual_max       = 1.0;
    int    slice_axis       = 0;
    int    slice_index      = 0;
    bool   show_abs_curve   = true;
    bool   show_re_curve    = true;
    bool   show_im_curve    = true;
    bool   show_arg_curve   = false;

    float  zoom_scale      = 1.0f;
    float  pan_u           = 0.0f;
    float  pan_v           = 0.0f;
    bool   square_aspect   = false;
    bool   fft_shift       = false;

    bool   frozen          = false;
    bool   linked_zoom     = false;
    bool   show_colorbar   = true;
    bool   show_axis_ticks = false;
    int    download_every  = 1;
    int    subsample_3d    = 1; // 3D surface stride
};

// Persisted history-buffer settings (plan 07 / D-A2-17): the retained-buffer
// caps plus the on-screen display-window depths. Caps bound the ring buffers
// (drop-oldest FIFO); windows bound how much each plot/FFT displays. A window
// always clamps against its own cap on apply.
struct HistoryBufferState {
    int points_max_hist     = 1024; // TrackedPointSeries::max_hist (cap)
    int points_window       = 1024; // TrackedPointsWindow::hist_window_ (display)
    int cuts_max_hist       = 1024; // TrackedCutSeries::max_hist (cap)
    int cuts_window         = 256;  // TrackedCutsWindow::hist_window_ (display)
    int envelope_max_hist   = 1024; // EnvelopeHistorySet::max_hist (cap)
    std::map<std::string, int> envelope_windows; // EnvelopeHistory label -> displayed window
};

// Snapshot of an entire workspace: the raw imgui.ini (window geometry and
// docking) plus PHOENIX panel content state and singleton-window open flags.
struct LayoutState {
    std::string                  imgui_ini_snapshot;
    std::vector<PanelLayoutState> panels;
    std::map<std::string, bool>  windows_open;
    HistoryBufferState            history;
};

// Field copy between a live panel and its persisted state — the single source
// of truth for what a layout captures (DRY). The matrix label is supplied
// separately because the live panel stores a registry index.
PanelLayoutState panelLayoutStateFrom( const MatrixPanel& p, const std::string& matrix_label );
void             applyPanelLayoutState( MatrixPanel& p, const PanelLayoutState& s );

// Capture the whole current workspace (imgui.ini geometry + panel state +
// window open flags). Call after ImGui::Render() so geometry is current.
LayoutState captureLayout( const GuiContext& ctx );

// The apply half of a layout: restore the imgui.ini snapshot (must run BEFORE
// the next ImGui::NewFrame), rebuild the matrix panels and restore the window
// open/closed state. Returns a status message ("" on full success, non-empty
// on errors/warnings). Shared by loadLayout() and the GUI project-load path so
// the .phoenix layout members and a .layout file restore identically.
std::string applyLayoutState( GuiContext& ctx, const LayoutState& layout );

// Serialize a LayoutState to the .phoenix "panels.json" member: the portable
// part (panel content state + window open flags) only — imgui.ini travels
// separately as the "layout.ini" member. Inverse of deserializePortableLayout.
std::string serializePortableLayout( const LayoutState& layout );

// Parse the .phoenix "panels.json" member into a LayoutState (leaving
// imgui_ini_snapshot empty). Returns false + a message on malformed JSON.
bool deserializePortableLayout( const std::string& json, LayoutState& layout, std::string& err );

// Serialize + write the current workspace to a .layout JSON file.
[[nodiscard]] bool saveLayout( const std::string& path, const GuiContext& ctx );

// Parse + validate a .layout JSON file and apply it in place: restores the
// imgui.ini snapshot (must run before the next ImGui::NewFrame), rebuilds the
// matrix panels and restores window open/closed state. Returns a status
// message ("" on full success, non-empty on errors/warnings).
std::string loadLayout( const std::string& path, GuiContext& ctx );

// Native file-dialog helpers for .layout files. Return "" when cancelled.
std::string pickLayoutSavePath( const std::string& default_dir, const std::string& default_name );
std::string pickLayoutOpenPath( const std::string& default_dir );

// Native file-dialog helpers for .phoenix project files. Return "" when cancelled.
std::string pickProjectSavePath( const std::string& default_dir, const std::string& default_name );
std::string pickProjectOpenPath( const std::string& default_dir );

// Native file-dialog helper for `.system` definition files (the Setup window's
// system picker). Returns "" when cancelled.
std::string pickSystemOpenPath( const std::string& default_dir );

// Native folder picker (the Setup window's workspace browse button). Lives here
// with the other NFD-backed dialogs rather than in a window's anonymous
// namespace, so a second caller does not have to copy it. Returns "" when
// cancelled.
std::string pickDirectoryPath( const std::string& default_dir );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
