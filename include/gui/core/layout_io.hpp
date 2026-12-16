#pragma once

#ifdef SFML_RENDER

/**
 * @file layout_io.hpp
 * @brief Persisted workspace layout: capture, apply and serialization.
 */

#include <map>
#include <optional>
#include <string>
#include <vector>
#include "gui/core/ui_scale.hpp"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
struct WindowRegistry;

/**
 * @brief Persisted view state of one matrix panel.
 *
 * Every toolbar-settable field, minus runtime-only artifacts such as texture,
 * min/max history, dock node and status. Layout is view state only; simulation
 * data lives in the project files.
 */
struct PanelLayoutState {
    int    panel_id = 0; ///< stable per-panel id — the "###view_<id>" suffix

    std::string matrix_label;     ///< registry label, resolved to an index on load
    int         view_mode    = 0; ///< MatrixPanel::ViewMode
    int         display_mode = 0; ///< DisplayMode
    int         colormap_idx = -1; ///< -1 = auto

    bool   log_scale        = false; ///< log10 display transform.
    bool   use_manual_range = false; ///< use manual_min/manual_max.
    double manual_min       = 0.0;   ///< fixed colormap range lower bound.
    double manual_max       = 1.0;   ///< fixed colormap range upper bound.
    int    slice_axis       = 0;     ///< line-cut axis (0 = X, 1 = Y).
    int    slice_index      = 0;     ///< line-cut column/row index.
    bool   show_abs_curve   = true;  ///< line-cut |z| curve visibility.
    bool   show_re_curve    = true;  ///< line-cut Re curve visibility.
    bool   show_im_curve    = true;  ///< line-cut Im curve visibility.
    bool   show_arg_curve   = false; ///< line-cut arg(z) curve visibility.

    float  zoom_scale      = 1.0f;  ///< 2D image zoom.
    float  pan_u           = 0.0f;  ///< horizontal pan in logical UV space.
    float  pan_v           = 0.0f;  ///< vertical pan in logical UV space.
    bool   square_aspect   = false; ///< letterbox so grid pixels appear square.
    bool   fft_shift       = false; ///< remap indices so DC is centred.

    bool   frozen          = false; ///< freeze this panel.
    bool   linked_zoom     = false; ///< propagate view changes to linked panels.
    bool   show_colorbar   = true;  ///< draw the colorbar.
    bool   show_axis_ticks = false; ///< draw physical coordinate ticks.
    bool   show_zones      = true;  ///< outline the refinement zone blocks.
    bool   show_fine_levels = true; ///< draw the refined levels over the base image.
    int    download_every  = 1;     ///< blit every N updatePanel calls.
    int    subsample_3d    = 1;     ///< 3D surface stride
    bool   zone_tool       = false; ///< capture-only, read never written: arm the Zone tool.
    int    zone_level      = 1;     ///< capture-only: Zone tool level.
    int    zone_selected   = -1;    ///< capture-only: selected staged zone.
    std::string zone_stage;         ///< capture-only: staged `--zone` text (clauses separated by newlines) written once by the Zone tool, to screenshot staged zones.
    int    zone_drag[4]    = { -1, -1, -1, -1 }; ///< capture-only: scripted draw drag anchor and target cell (ax, ay, tx, ty); negative = none.
    bool   zone_commit     = false; ///< capture-only: apply `zone_stage` to the running simulation (SetupWindow::commitZones()) instead of staging it.
    int    zone_move[3]    = { -1, 0, 0 }; ///< capture-only: move zone `zone_move[0]` by `(zone_move[1], zone_move[2])` base cells through the live apply path, once, the frame after any `zone_stage`; negative index = none.
};

/**
 * @brief Persisted history-buffer settings: the retained-buffer caps plus the
 * on-screen display-window depths.
 *
 * Caps bound the ring buffers, dropping oldest first; windows bound how much each
 * plot or FFT displays, and always clamp against their own cap on apply.
 */
struct HistoryBufferState {
    int points_max_hist     = 1024; ///< TrackedPointSeries::max_hist (cap)
    int points_window       = 1024; ///< TrackedPointsWindow::hist_window_ (display)
    int cuts_max_hist       = 1024; ///< TrackedCutSeries::max_hist (cap)
    int cuts_window         = 256;  ///< TrackedCutsWindow::hist_window_ (display)
    int envelope_max_hist   = 1024; ///< EnvelopeHistorySet::max_hist (cap)
    std::map<std::string, int> envelope_windows; ///< EnvelopeHistory label -> displayed window
};

/**
 * @brief One workbench: the editor arrangement of the workspace under a name.
 *
 * Holds what belongs to the editor area only: the ini snapshot without the sticky Properties
 * window and its dockspace, the matrix panels and the singleton-window open flags. An empty
 * ini snapshot means "build the default dock tree" for the workbench.
 */
struct WorkbenchState {
    std::string                   name;               ///< Tab label shown in the top bar.
    int                           preset = -1;        ///< Built-in preset the default arrangement comes from: 0 Setup, 1 Run, 2 Analysis, 3 blank, -1 user workbench (reset gives blank).
    std::string                   imgui_ini_snapshot; ///< ini text without the sticky sections; empty = default dock tree.
    std::vector<PanelLayoutState> panels;             ///< Matrix panels open in this workbench.
    std::map<std::string, bool>   windows_open;       ///< Singleton-window open flags of this workbench.
};

/**
 * @brief Snapshot of an entire workspace: raw imgui.ini, panel content state and
 * singleton-window open flags, plus the workbenches and the sticky shell state.
 */
struct LayoutState {
    std::string                  imgui_ini_snapshot; ///< raw imgui.ini (window geometry and docking).
    std::vector<PanelLayoutState> panels;            ///< persisted panel content state.
    std::map<std::string, bool>  windows_open;       ///< singleton-window open flags.
    HistoryBufferState            history;           ///< persisted history-buffer settings.
    std::vector<WorkbenchState>  workbenches;        ///< Every workbench; the active entry mirrors the fields above. Empty in files that predate workbenches.
    int                          active_workbench = 1; ///< Index of the active workbench.
    int                          rail_tab         = 0; ///< Active rail tab (RailTab) of the Properties window.
    bool                         properties_open  = true; ///< Whether the Properties window is open.
    float                        properties_width = 0.f;  ///< Width of the Properties column in design pixels; 0 keeps the default.
    std::string                  ui_scale;                ///< UI scale setting in effect ("auto" or a factor, formatUiScaleSetting()); travels in the .phoenix "panels.json" member only, empty when absent. applyLayoutState() ignores it: the project-load path requests it (projectUiScaleRequest()).
};

/**
 * @brief The persisted keys of the singleton-window open flags (the set a workbench stores per arrangement).
 * @return [const std::vector<std::string>&] Keys, in table order.
 */
const std::vector<std::string>& openWindowKeys();

/**
 * @brief The persisted keys of the singleton window that owns an open flag.
 * More than one key addresses the same flag for the merged history window.
 * @param[in] windows [WindowRegistry&] The window registry whose flags are compared.
 * @param[in] flag [const bool*] Open flag taken from a window-table entry; may be null.
 * @return [std::vector<std::string>] The keys of `openWindowKeys()` addressing that flag; empty when no persisted key does.
 */
std::vector<std::string> openWindowKeysOf( WindowRegistry& windows, const bool* flag );

/**
 * @brief Field copy between a live panel and its persisted state, the single source
 * of truth for what a layout captures.
 *
 * The matrix label is supplied separately because the live panel stores a registry
 * index.
 * Both directions are spelled out field by field, and the clamps in
 * applyPanelLayoutState() mirror from_json's defaults so a state is normalised
 * identically whether it arrives from a file or from a live panel.
 * @param[in] p [const MatrixPanel&] Live panel to capture.
 * @param[in] matrix_label [const std::string&] Label of the panel's matrix, stored in place of the registry index.
 * @return [PanelLayoutState] The persisted state of the panel.
 */
PanelLayoutState panelLayoutStateFrom( const MatrixPanel& p, const std::string& matrix_label );

/**
 * @brief Writes a persisted panel state onto a live panel, clamping anything out of range.
 * @param[in,out] p [MatrixPanel&] Live panel to modify.
 * @param[in] s [const PanelLayoutState&] Persisted state to apply; out-of-range fields are clamped.
 */
void             applyPanelLayoutState( MatrixPanel& p, const PanelLayoutState& s );

/**
 * @brief Capture the whole current workspace (imgui.ini geometry + panel state +
 * window open flags). Call after ImGui::Render() so geometry is current.
 * SaveIniSettingsToMemory() may return null when no settings are live, so the
 * snapshot is only taken when it yields a buffer. Must run after ImGui::Render()
 * for the geometry to be current.
 * @param[in] ctx [const GuiContext&] GUI context supplying the panels and window flags.
 * @return [LayoutState] Snapshot of the workspace.
 */
LayoutState captureLayout( const GuiContext& ctx );

/**
 * @brief Applies a layout: restores imgui.ini, rebuilds panels, restores window
 * open state.
 *
 * Shared by loadLayout() and the GUI project-load path, so the .phoenix layout
 * members and a .layout file restore identically.
 * The ini snapshot is loaded first and must precede the next NewFrame. Panels
 * whose matrix the running system does not declare are dropped, but window ids
 * key on the panel id, so their docking survives. When every stored panel is
 * dropped, one generic panel is added so the workspace is never empty; that
 * fallback needs a solver, since a panel built against the pre-launch grid would
 * carry the wrong dimensions.
 * Also re-enables the "Matrix" placeholder (GuiContext::show_matrix_placeholder).
 * @param[in,out] ctx [GuiContext&] GUI context whose panels and window flags are rebuilt.
 * @param[in] layout [const LayoutState&] Layout to apply.
 * @return [std::string] An empty string on success, otherwise a message naming what was lost.
 * @note The imgui.ini restore must run before the next ImGui::NewFrame.
 */
std::string applyLayoutState( GuiContext& ctx, const LayoutState& layout );

/**
 * @brief Serialize a LayoutState to the .phoenix "panels.json" member: the portable
 * part (panel content state + window open flags) only — imgui.ini travels
 * separately as the "layout.ini" member. Inverse of deserializePortableLayout.
 * The imgui.ini snapshot is deliberately excluded; a project carries it as its own
 * "layout.ini" member, so this stays a pure inverse of deserializePortableLayout.
 * @param[in] layout [const LayoutState&] Layout to serialize; its ini snapshot is ignored.
 * @return [std::string] JSON text of the panels and window flags.
 */
std::string serializePortableLayout( const LayoutState& layout );

/**
 * @brief Parse the .phoenix "panels.json" member into a LayoutState (leaving
 * imgui_ini_snapshot empty). Returns false + a message on malformed JSON.
 * An empty string is not an error: a project is allowed to carry no panels.
 * @param[in] json [const std::string&] JSON text of the panels member; empty means no panels.
 * @param[in,out] layout [LayoutState&] Receives the parsed panels and window flags.
 * @param[in,out] err [std::string&] Receives the parse failure message.
 * @return [bool] false with @p err set when the text is not a JSON object or fails to parse.
 */
bool deserializePortableLayout( const std::string& json, LayoutState& layout, std::string& err );

/**
 * @brief Registers the `[PHOENIX][Preferences]` section of imgui.ini on the current context, for writing only.
 *
 * The section holds the persisted UI scale as `UiScale=auto` or `UiScale=<factor>`; ImGui writes it whenever it
 * saves the ini, from UiScaleState::persisted (nothing while that is empty). ImGui never reads it back: its read
 * callback skips the section, so ImGui's own loading of imgui.ini, layout files, workbenches and projects is
 * unchanged and cannot alter the preference. The startup value comes from readPersistedUiScale().
 * @param[in,out] state [UiScaleState&] Source of the written value; must outlive the context, which keeps a pointer to it.
 * @note Call once, on the main surface's context (the one with an IniFilename), before its first frame.
 */
void registerUiScaleSettings( UiScaleState& state );

/**
 * @brief Reads the persisted UI scale from an imgui.ini file with a plain text parse (parsePersistedUiScale()), without ImGui.
 * Runs before the main surface exists, so the surface is created at the resolved scale.
 * @param[in] ini_path [const std::string&] Path of the ini file, the main surface's IniFilename.
 * @return [std::optional<UiScaleSetting>] The persisted setting, or nothing when the file or a valid value is missing.
 */
std::optional<UiScaleSetting> readPersistedUiScale( const std::string& ini_path );

/**
 * @brief Serialize + write the current workspace to a .layout JSON file.
 * @param[in] path [const std::string&] Destination file path.
 * @param[in] ctx [const GuiContext&] GUI context captured via captureLayout().
 * @return [bool] false when the file cannot be opened or written.
 */
[[nodiscard]] bool saveLayout( const std::string& path, const GuiContext& ctx );

/**
 * @brief Parses a .layout JSON file and applies it in place.
 *
 * Restores the imgui.ini snapshot, which must run before the next
 * ImGui::NewFrame, then rebuilds the matrix panels and restores the window
 * open/closed state.
 * `imgui_ini_snapshot` and `panels` are required sections. A file written by a
 * different version family is still applied, but its version is reported as a
 * warning so an unexpected result is attributable.
 * @param[in] path [const std::string&] Layout file to read.
 * @param[in,out] ctx [GuiContext&] GUI context the layout is applied to.
 * @return [std::string] An empty string on full success, otherwise an error or warning message.
 */
std::string loadLayout( const std::string& path, GuiContext& ctx );

/**
 * @brief Native file-dialog helper for saving a .layout file. Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @param[in] default_name [const std::string&] File name pre-filled in the dialog.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickLayoutSavePath( const std::string& default_dir, const std::string& default_name );

/**
 * @brief Native file-dialog helper for opening a .layout file. Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickLayoutOpenPath( const std::string& default_dir );

/**
 * @brief Native file-dialog helper for saving a .phoenix project file. Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @param[in] default_name [const std::string&] File name pre-filled in the dialog.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickProjectSavePath( const std::string& default_dir, const std::string& default_name );

/**
 * @brief Native file-dialog helper for opening a .phoenix project file. Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickProjectOpenPath( const std::string& default_dir );

/**
 * @brief Native file-dialog helper for `.system` definition files (the Setup window's
 * system picker). Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickSystemOpenPath( const std::string& default_dir );

/**
 * @brief Native file-dialog helper for opening a plain-text file: a launch config or a temporal envelope table.
 * Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickTextOpenPath( const std::string& default_dir );

/**
 * @brief Native file-dialog helper for opening a PHOENIX matrix (.npy/.ash/.txt). Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickMatrixOpenPath( const std::string& default_dir );

/**
 * @brief Native file-dialog helper for saving a PHOENIX matrix (default .npy). Returns "" when cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @param[in] default_name [const std::string&] File name pre-filled in the dialog.
 * @return [std::string] Chosen path, or an empty string when cancelled.
 */
std::string pickMatrixSavePath( const std::string& default_dir, const std::string& default_name );

/**
 * @brief Native folder picker (the Setup window's workspace browse button). Lives here
 * with the other NFD-backed dialogs rather than in a window's anonymous
 * namespace, so a second caller does not have to copy it. Returns "" when
 * cancelled.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in.
 * @return [std::string] Chosen directory, or an empty string when cancelled.
 */
std::string pickDirectoryPath( const std::string& default_dir );

}

#endif
