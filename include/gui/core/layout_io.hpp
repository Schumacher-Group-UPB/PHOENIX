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

// Snapshot of an entire workspace: the raw imgui.ini (window geometry and
// docking) plus PHOENIX panel content state and singleton-window open flags.
struct LayoutState {
    std::string                  imgui_ini_snapshot;
    std::vector<PanelLayoutState> panels;
    std::map<std::string, bool>  windows_open;
};

// Field copy between a live panel and its persisted state — the single source
// of truth for what a layout captures (DRY). The matrix label is supplied
// separately because the live panel stores a registry index.
PanelLayoutState panelLayoutStateFrom( const MatrixPanel& p, const std::string& matrix_label );
void             applyPanelLayoutState( MatrixPanel& p, const PanelLayoutState& s );

// Capture the whole current workspace (imgui.ini geometry + panel state +
// window open flags). Call after ImGui::Render() so geometry is current.
LayoutState captureLayout( const GuiContext& ctx );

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

// Native folder picker (the Setup window's workspace browse button). Lives here
// with the other NFD-backed dialogs rather than in a window's anonymous
// namespace, so a second caller does not have to copy it. Returns "" when
// cancelled.
std::string pickDirectoryPath( const std::string& default_dir );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
