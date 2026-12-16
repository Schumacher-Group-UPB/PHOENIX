/**
 * @file layout_io.cpp
 * @brief Capture, JSON round-trip and restoration of the workspace layout, plus the native file pickers.
 */

#ifdef SFML_RENDER

#include "gui/core/layout_io.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include "nlohmann/json.hpp"
#include "imgui.h"
#include "imgui_internal.h"
#include "nfd.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/rail_tabs.hpp"
#include "gui/core/ui_scale.hpp"
#include "gui/core/workbench.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/tracked_cuts.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr std::pair<const char*, bool& (*)( WindowRegistry& )> kOpenWindows[] = {
    { "overview",         []( WindowRegistry& w ) -> bool& { return w.overview.open; } },
    { "run_summary",      []( WindowRegistry& w ) -> bool& { return w.run_summary.open; } },
    { "observables",      []( WindowRegistry& w ) -> bool& { return w.observables.open; } },
    { "topology",         []( WindowRegistry& w ) -> bool& { return w.topology.open; } },
    { "mode",             []( WindowRegistry& w ) -> bool& { return w.mode.open; } },
    { "tracked_points",   []( WindowRegistry& w ) -> bool& { return w.tracked_points.open; } },
    { "tracked_points_fft", []( WindowRegistry& w ) -> bool& { return w.tracked_points.show_fft_; } },
    { "tracked_cuts",     []( WindowRegistry& w ) -> bool& { return w.tracked_cuts.open; } },
    { "benchmark",        []( WindowRegistry& w ) -> bool& { return w.benchmark.open; } },
    { "runstring",        []( WindowRegistry& w ) -> bool& { return w.runstring.open; } },
    { "timeline",         []( WindowRegistry& w ) -> bool& { return w.timeline.open; } },
    { "snapshot_preview", []( WindowRegistry& w ) -> bool& { return w.snapshot_preview.open; } },
    { "history_viewer",   []( WindowRegistry& w ) -> bool& { return w.history_matrix.open; } },
    { "history_matrix",   []( WindowRegistry& w ) -> bool& { return w.history_matrix.open; } },
}; ///< Maps the persisted window keys to the open flags they address. The one table drives save and load, so a key cannot be written without being read or vice versa. Each entry returns a reference because the flag lives in a nested window object, hence the captureless lambdas. A file that predates a key leaves that window at its default (open); `history_viewer` and `history_matrix` deliberately address the same merged window.

constexpr int kViewModeCount  = 3; ///< Number of view modes accepted when reading a layout file. Values come from untrusted .layout files and are cast back to enums, so they are clamped to [0, count-1] before the cast.
constexpr int kDisplayModeCount = 5; ///< Number of display modes accepted when reading a layout file; clamped like kViewModeCount.

constexpr int kMinHistoryWindow = 10; ///< Lowest value a retained-history cap and a display window may take. Duplicated from plot_controls.cpp because that copy is private to its anonymous namespace. There is no upper bound on a cap beyond memory; a display window is additionally clamped to its own cap.

#ifdef PHOENIX_VERSION
constexpr const char* kPhoenixVersion = PHOENIX_VERSION; ///< Version of this build, recorded in saved layouts.
#else
constexpr const char* kPhoenixVersion = "unknown"; ///< Fallback version string when the build defines no PHOENIX_VERSION.
#endif

/**
 * @brief Strips the pre-dash suffix from a version string.
 * Comparing only the semantic prefix keeps development builds
 * (v0.0.0-development-<timestamp>) from warning against each other.
 * @param[in] v [const std::string&] Version string such as `v0.0.0-development-<timestamp>`.
 * @return [std::string] The part of `v` before the first dash, or `v` itself when it has none.
 */
std::string versionFamily( const std::string& v ) {
    const size_t dash = v.find( '-' );
    return dash == std::string::npos ? v : v.substr( 0, dash );
}

constexpr const char* kPrefsIniType = "PHOENIX"; ///< Type of the PHOENIX section of imgui.ini (`[PHOENIX][...]`); with the entry name it forms kUiScaleIniSection.

/**
 * @brief ImGui settings callback for the preferences section: never opens an entry.
 * The persisted UI scale is read once at startup by readPersistedUiScale(), outside ImGui, so an ini loaded by
 * ImGui later (imgui.ini on the first frame, a layout, a workbench, a project) never changes the preference.
 * @param[in] ctx [ImGuiContext*] Unused.
 * @param[in] handler [ImGuiSettingsHandler*] Unused.
 * @param[in] name [const char*] Unused entry name.
 * @return [void*] Always nullptr, so ImGui skips the section's lines.
 */
void* prefsReadOpen( ImGuiContext*, ImGuiSettingsHandler*, const char* ) {
    return nullptr;
}

/**
 * @brief ImGui settings callback: writes the preferences entry when a setting is persisted.
 * @param[in] ctx [ImGuiContext*] Unused.
 * @param[in] handler [ImGuiSettingsHandler*] The handler; UserData is the UiScaleState.
 * @param[in,out] buf [ImGuiTextBuffer*] The ini text being written.
 */
void prefsWriteAll( ImGuiContext*, ImGuiSettingsHandler* handler, ImGuiTextBuffer* buf ) {
    const auto& state = *static_cast<const UiScaleState*>( handler->UserData );
    if ( !state.persisted ) return;
    buf->appendf( "%s\n%s%s\n\n", kUiScaleIniSection, kUiScaleIniKey,
                  formatUiScaleSetting( *state.persisted ).c_str() );
}

}

/**
 * @brief Writes one panel's view state, keyed by its on-disk field names.
 * The JSON carries raw values only; every range and minimum check lives in
 * applyPanelLayoutState() so the two entry paths cannot diverge.
 * @param[in,out] j [nlohmann::json&] JSON object that receives the panel state.
 * @param[in] s [const PanelLayoutState&] Panel state to serialise.
 */
void to_json( nlohmann::json& j, const PanelLayoutState& s ) {
    j = nlohmann::json::object();
    j["panel_id"]         = s.panel_id;
    j["matrix"]           = s.matrix_label;
    j["view_mode"]        = s.view_mode;
    j["display_mode"]     = s.display_mode;
    j["colormap"]         = s.colormap_idx;
    j["log_scale"]        = s.log_scale;
    j["use_manual_range"] = s.use_manual_range;
    j["manual_min"]       = s.manual_min;
    j["manual_max"]       = s.manual_max;
    j["slice_axis"]       = s.slice_axis;
    j["slice_index"]      = s.slice_index;
    j["show_abs_curve"]   = s.show_abs_curve;
    j["show_re_curve"]    = s.show_re_curve;
    j["show_im_curve"]    = s.show_im_curve;
    j["show_arg_curve"]   = s.show_arg_curve;
    j["zoom"]             = s.zoom_scale;
    j["pan_x"]            = s.pan_u;
    j["pan_y"]            = s.pan_v;
    j["square_aspect"]    = s.square_aspect;
    j["fft_shift"]        = s.fft_shift;
    j["frozen"]           = s.frozen;
    j["linked_zoom"]      = s.linked_zoom;
    j["show_colorbar"]    = s.show_colorbar;
    j["show_axis_ticks"]  = s.show_axis_ticks;
    j["show_zones"]       = s.show_zones;
    j["show_fine_levels"] = s.show_fine_levels;
    j["download_every"]   = s.download_every;
    j["subsample_3d"]     = s.subsample_3d;
}

/**
 * @brief Reads one panel's view state, defaulting every missing key.
 * @param[in] j [const nlohmann::json&] JSON object holding the panel state; missing keys fall back to defaults.
 * @param[in,out] s [PanelLayoutState&] Receives the raw, unclamped values.
 */
void from_json( const nlohmann::json& j, PanelLayoutState& s ) {
    s.matrix_label      = j.value( "matrix", std::string() );
    s.panel_id          = j.value( "panel_id", 0 );
    s.view_mode         = j.value( "view_mode", 0 );
    s.display_mode      = j.value( "display_mode", 0 );
    s.colormap_idx      = j.value( "colormap", -1 );
    s.log_scale         = j.value( "log_scale", false );
    s.use_manual_range  = j.value( "use_manual_range", false );
    s.manual_min        = j.value( "manual_min", 0.0 );
    s.manual_max        = j.value( "manual_max", 1.0 );
    s.slice_axis        = j.value( "slice_axis", 0 );
    s.slice_index       = j.value( "slice_index", 0 );
    s.show_abs_curve    = j.value( "show_abs_curve", true );
    s.show_re_curve     = j.value( "show_re_curve", true );
    s.show_im_curve     = j.value( "show_im_curve", true );
    s.show_arg_curve    = j.value( "show_arg_curve", false );
    s.zoom_scale        = j.value( "zoom", 1.0f );
    s.pan_u             = j.value( "pan_x", 0.0f );
    s.pan_v             = j.value( "pan_y", 0.0f );
    s.square_aspect     = j.value( "square_aspect", true );
    s.fft_shift         = j.value( "fft_shift", false );
    s.frozen            = j.value( "frozen", false );
    s.linked_zoom       = j.value( "linked_zoom", false );
    s.show_colorbar     = j.value( "show_colorbar", true );
    s.show_axis_ticks   = j.value( "show_axis_ticks", false );
    s.show_zones        = j.value( "show_zones", true );
    s.show_fine_levels  = j.value( "show_fine_levels", true );
    s.download_every    = j.value( "download_every", 1 );
    s.subsample_3d      = j.value( "subsample_3d", 1 );
    s.zone_tool         = j.value( "zone_tool", false );
    s.zone_level        = j.value( "zone_level", 1 );
    s.zone_selected     = j.value( "zone_selected", -1 );
    s.zone_stage        = j.value( "zone_stage", std::string() );
    if ( j.contains( "zone_drag" ) && j["zone_drag"].is_array() && j["zone_drag"].size() == 4 )
        for ( int i = 0; i < 4; ++i ) s.zone_drag[i] = j["zone_drag"][i].get<int>();
    s.zone_commit = j.value( "zone_commit", false );
    if ( j.contains( "zone_move" ) && j["zone_move"].is_array() && j["zone_move"].size() == 3 )
        for ( int i = 0; i < 3; ++i ) s.zone_move[i] = j["zone_move"][i].get<int>();
}

/**
 * @brief Writes the retained-buffer caps and display-window depths.
 * @param[in,out] j [nlohmann::json&] JSON object that receives the history settings.
 * @param[in] h [const HistoryBufferState&] History-buffer settings to serialise.
 */
void to_json( nlohmann::json& j, const HistoryBufferState& h ) {
    j = nlohmann::json::object();
    j["points_max_hist"]   = h.points_max_hist;
    j["points_window"]     = h.points_window;
    j["cuts_max_hist"]     = h.cuts_max_hist;
    j["cuts_window"]       = h.cuts_window;
    j["envelope_max_hist"] = h.envelope_max_hist;
    j["envelope_windows"]  = h.envelope_windows;
}

/**
 * @brief Reads the history-buffer settings, leaving any missing key at the live default.
 * @param[in] j [const nlohmann::json&] JSON object holding the history settings.
 * @param[in,out] h [HistoryBufferState&] Settings updated in place; keys absent from `j` keep their current values.
 */
void from_json( const nlohmann::json& j, HistoryBufferState& h ) {
    h.points_max_hist   = j.value( "points_max_hist", h.points_max_hist );
    h.points_window     = j.value( "points_window", h.points_window );
    h.cuts_max_hist     = j.value( "cuts_max_hist", h.cuts_max_hist );
    h.cuts_window       = j.value( "cuts_window", h.cuts_window );
    h.envelope_max_hist = j.value( "envelope_max_hist", h.envelope_max_hist );
    h.envelope_windows  = j.value( "envelope_windows", h.envelope_windows );
}

/**
 * @brief Writes one workbench.
 * @param[in,out] j [nlohmann::json&] JSON object that receives the workbench.
 * @param[in] w [const WorkbenchState&] Workbench to serialise.
 */
void to_json( nlohmann::json& j, const WorkbenchState& w ) {
    j = nlohmann::json::object();
    j["name"]               = w.name;
    j["preset"]             = w.preset;
    j["imgui_ini_snapshot"] = w.imgui_ini_snapshot;
    j["panels"]             = w.panels;
    j["windows_open"]       = w.windows_open;
}

/**
 * @brief Reads one workbench; absent keys keep their defaults.
 * @param[in] j [const nlohmann::json&] JSON object holding the workbench.
 * @param[in,out] w [WorkbenchState&] Workbench updated in place.
 */
void from_json( const nlohmann::json& j, WorkbenchState& w ) {
    w.name               = j.value( "name", w.name );
    w.preset             = j.value( "preset", w.preset );
    w.imgui_ini_snapshot = j.value( "imgui_ini_snapshot", w.imgui_ini_snapshot );
    w.panels             = j.value( "panels", w.panels );
    w.windows_open       = j.value( "windows_open", w.windows_open );
}

/**
 * @brief Reads the workbenches and the sticky shell state of a layout JSON object into @p layout.
 * @param[in] j [const nlohmann::json&] Layout or portable-layout JSON object.
 * @param[in,out] layout [LayoutState&] Receives workbenches, active index, rail tab and Properties state.
 */
void readShellState( const nlohmann::json& j, LayoutState& layout ) {
    layout.workbenches      = j.value( "workbenches", std::vector<WorkbenchState>() );
    layout.active_workbench = j.value( "active_workbench", layout.active_workbench );
    layout.rail_tab         = j.value( "rail_tab", layout.rail_tab );
    layout.properties_open  = j.value( "properties_open", layout.properties_open );
    layout.properties_width = j.value( "properties_width", layout.properties_width );
}

/**
 * @brief Writes the workbenches and the sticky shell state of @p layout into a layout JSON object.
 * @param[in,out] j [nlohmann::json&] Layout or portable-layout JSON object.
 * @param[in] layout [const LayoutState&] Layout whose shell state is written.
 */
void writeShellState( nlohmann::json& j, const LayoutState& layout ) {
    j["workbenches"]      = layout.workbenches;
    j["active_workbench"] = layout.active_workbench;
    j["rail_tab"]         = layout.rail_tab;
    j["properties_open"]  = layout.properties_open;
    j["properties_width"] = layout.properties_width;
}

const std::vector<std::string>& openWindowKeys() {
    static const std::vector<std::string> keys = [] {
        std::vector<std::string> k;
        for ( const auto& entry : kOpenWindows ) k.push_back( entry.first );
        return k;
    }();
    return keys;
}

std::vector<std::string> openWindowKeysOf( WindowRegistry& windows, const bool* flag ) {
    std::vector<std::string> keys;
    if ( !flag ) return keys;
    for ( const auto& [name, get] : kOpenWindows )
        if ( &get( windows ) == flag ) keys.push_back( name );
    return keys;
}

PanelLayoutState panelLayoutStateFrom( const MatrixPanel& p, const std::string& matrix_label ) {
    PanelLayoutState s;
    s.panel_id          = p.panel_id;
    s.matrix_label      = matrix_label;
    s.view_mode         = (int)p.view_mode;
    s.display_mode      = (int)p.display_mode;
    s.colormap_idx      = p.colormap_idx;
    s.log_scale         = p.log_scale;
    s.use_manual_range  = p.use_manual_range;
    s.manual_min        = p.manual_min;
    s.manual_max        = p.manual_max;
    s.slice_axis        = p.slice_axis;
    s.slice_index       = p.slice_index;
    s.show_abs_curve    = p.show_abs_curve;
    s.show_re_curve     = p.show_re_curve;
    s.show_im_curve     = p.show_im_curve;
    s.show_arg_curve    = p.show_arg_curve;
    s.zoom_scale        = p.zoom_scale;
    s.pan_u             = p.pan_u;
    s.pan_v             = p.pan_v;
    s.square_aspect     = p.square_aspect;
    s.fft_shift         = p.fft_shift;
    s.frozen            = p.frozen;
    s.linked_zoom       = p.linked_zoom;
    s.show_colorbar     = p.show_colorbar;
    s.show_axis_ticks   = p.show_axis_ticks;
    s.show_zones        = p.show_zones;
    s.show_fine_levels  = p.show_fine_levels;
    s.download_every    = p.download_every;
    s.subsample_3d      = p.subsample_3d;
    return s;
}

void applyPanelLayoutState( MatrixPanel& p, const PanelLayoutState& s ) {
    p.view_mode         = static_cast<MatrixPanel::ViewMode>( std::clamp( s.view_mode, 0, kViewModeCount - 1 ) );
    p.display_mode      = static_cast<DisplayMode>( std::clamp( s.display_mode, 0, kDisplayModeCount - 1 ) );
    p.colormap_idx      = s.colormap_idx;
    p.log_scale         = s.log_scale;
    p.use_manual_range  = s.use_manual_range;
    p.manual_min        = s.manual_min;
    p.manual_max        = s.manual_max;
    p.slice_axis        = std::clamp( s.slice_axis, 0, 1 );
    p.slice_index       = s.slice_index;
    p.show_abs_curve    = s.show_abs_curve;
    p.show_re_curve     = s.show_re_curve;
    p.show_im_curve     = s.show_im_curve;
    p.show_arg_curve    = s.show_arg_curve;
    p.zoom_scale        = std::max( s.zoom_scale, 1.0f );
    p.pan_u             = s.pan_u;
    p.pan_v             = s.pan_v;
    p.square_aspect     = s.square_aspect;
    p.fft_shift         = s.fft_shift;
    p.frozen            = s.frozen;
    p.linked_zoom       = s.linked_zoom;
    p.show_colorbar     = s.show_colorbar;
    p.show_axis_ticks   = s.show_axis_ticks;
    p.show_zones        = s.show_zones;
    p.show_fine_levels  = s.show_fine_levels;
    p.download_every    = std::max( 1, s.download_every );
    p.subsample_3d      = std::max( 1, s.subsample_3d );
    p.zone_tool         = s.zone_tool;
    p.zone.level        = std::clamp( s.zone_level, 1, 3 );
    p.zone.selected     = s.zone_selected;
    p.zone.script_stage = s.zone_stage;
    p.zone.script_commit = s.zone_commit;
    p.zone.script_move_index = s.zone_move[0];
    p.zone.script_move_dx    = s.zone_move[1];
    p.zone.script_move_dy    = s.zone_move[2];
    if ( s.zone_drag[0] >= 0 && s.zone_drag[1] >= 0 && s.zone_drag[2] >= 0 && s.zone_drag[3] >= 0 ) {
        p.zone.scripted = true;
        p.zone.drag     = ZoneToolState::Drag::Create;
        p.zone.start    = Zones::Zone{};
        p.zone.start.level = p.zone.level;
        p.zone.start.x0 = s.zone_drag[0];
        p.zone.start.y0 = s.zone_drag[1];
        p.zone.start.x1 = p.zone.start.x0 + 1;
        p.zone.start.y1 = p.zone.start.y0 + 1;
        p.zone.target_x = s.zone_drag[2];
        p.zone.target_y = s.zone_drag[3];
    }
}

LayoutState captureLayout( const GuiContext& ctx ) {
    LayoutState layout;

    size_t ini_size = 0;
    const char* ini = ImGui::SaveIniSettingsToMemory( &ini_size );
    if ( ini != nullptr )
        layout.imgui_ini_snapshot.assign( ini, ini_size );

    for ( const auto& p : ctx.panels.panels ) {
        const std::string label = ctx.matrices.validIndex( p.selected )
                                  ? ctx.matrices[p.selected].label : std::string();
        layout.panels.push_back( panelLayoutStateFrom( p, label ) );
    }

    for ( const auto& [name, get] : kOpenWindows )
        layout.windows_open[name] = get( ctx.windows );

    layout.history.points_max_hist   = ctx.tracked_points.max_hist;
    layout.history.points_window     = ctx.windows.tracked_points.windowDepth();
    layout.history.cuts_max_hist     = ctx.tracked_cuts.max_hist;
    layout.history.cuts_window       = ctx.windows.tracked_cuts.windowDepth();
    layout.history.envelope_max_hist = ctx.env_histories.max_hist;
    layout.history.envelope_windows.clear();
    for ( const auto& h : ctx.env_histories.histories )
        layout.history.envelope_windows[h.label] = h.hist_window;

    layout.workbenches      = ctx.dock.workbenches.snapshot( layout );
    layout.active_workbench = ctx.dock.workbenches.active();
    layout.rail_tab         = static_cast<int>( ctx.windows.properties.tab );
    layout.properties_open  = ctx.windows.properties.open;
    layout.properties_width = ctx.dock.props_width;
    layout.ui_scale         = formatUiScaleSetting( ctx.ui_scale.setting );

    return layout;
}

bool saveLayout( const std::string& path, const GuiContext& ctx ) {
    const LayoutState layout = captureLayout( ctx );

    nlohmann::json j;
    j["phoenix_version"]     = kPhoenixVersion;
    j["layout_name"]         = std::filesystem::path( path ).stem().string();
    j["imgui_ini_snapshot"]  = layout.imgui_ini_snapshot;
    j["panels"]              = layout.panels;
    j["windows_open"]        = layout.windows_open;
    j["history_buffer"]      = layout.history;
    writeShellState( j, layout );

    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << j.dump( 2 );
    f.flush();
    return bool( f );
}

std::string applyLayoutState( GuiContext& ctx, const LayoutState& layout ) {
    std::string warn;

    if ( !layout.imgui_ini_snapshot.empty() )
        ImGui::LoadIniSettingsFromMemory( layout.imgui_ini_snapshot.c_str(),
                                          (size_t)layout.imgui_ini_snapshot.size() );

    ctx.panels.clear();
    ctx.show_matrix_placeholder = true;
    int               added = 0;
    std::vector<std::string> removed;
    for ( const auto& s : layout.panels ) {
        if ( ctx.panels.addFromState( ctx, s ) )
            ++added;
        else if ( !s.matrix_label.empty() )
            removed.push_back( s.matrix_label );
    }
    if ( added == 0 && !layout.panels.empty() && ctx.hasSolver() && ctx.matrices.count() > 0 )
        ctx.panels.add( ctx, 0 );
    if ( !removed.empty() ) {
        warn += " [matrix panel(s) not available in this simulation:";
        for ( const auto& m : removed ) warn += " '" + m + "'";
        warn += "]";
    }

    for ( const auto& [name, get] : kOpenWindows ) {
        const auto it = layout.windows_open.find( name );
        if ( it != layout.windows_open.end() )
            get( ctx.windows ) = it->second;
    }

    const auto& h = layout.history;
    const int p_max = std::max( h.points_max_hist, kMinHistoryWindow );
    ctx.tracked_points.setMaxHist( ctx, p_max );
    ctx.windows.tracked_points.setWindowDepth( std::clamp( h.points_window, kMinHistoryWindow, p_max ) );
    const int c_max = std::max( h.cuts_max_hist, kMinHistoryWindow );
    ctx.tracked_cuts.setMaxHist( ctx, c_max );
    ctx.windows.tracked_cuts.setWindowDepth( std::clamp( h.cuts_window, kMinHistoryWindow, c_max ) );
    const int e_max = std::max( h.envelope_max_hist, kMinHistoryWindow );
    ctx.env_histories.max_hist = e_max;
    for ( auto& eh : ctx.env_histories.histories ) {
        const auto it = h.envelope_windows.find( eh.label );
        if ( it != h.envelope_windows.end() )
            eh.hist_window = std::clamp( it->second, kMinHistoryWindow, e_max );
    }
    ctx.env_histories.trimTo( e_max );

    ctx.dock.workbenches.adopt( layout.workbenches, layout.active_workbench );
    ctx.windows.properties.tab  = static_cast<RailTab>( std::clamp( layout.rail_tab, 0, kRailTabCount - 1 ) );
    ctx.windows.properties.open = layout.properties_open;
    if ( layout.properties_width > 0.f ) ctx.dock.props_width = layout.properties_width;

    return warn.empty() ? std::string() : "Layout loaded with warnings:" + warn;
}

std::string serializePortableLayout( const LayoutState& layout ) {
    nlohmann::json j;
    j["panels"]         = layout.panels;
    j["windows_open"]   = layout.windows_open;
    j["history_buffer"] = layout.history;
    writeShellState( j, layout );
    if ( !layout.ui_scale.empty() ) j["ui_scale"] = layout.ui_scale;
    return j.dump( 2 );
}

void registerUiScaleSettings( UiScaleState& state ) {
    ImGuiSettingsHandler handler;
    handler.TypeName   = kPrefsIniType;
    handler.TypeHash   = ImHashStr( kPrefsIniType );
    handler.ReadOpenFn = prefsReadOpen;
    handler.WriteAllFn = prefsWriteAll;
    handler.UserData   = &state;
    ImGui::AddSettingsHandler( &handler );
}

std::optional<UiScaleSetting> readPersistedUiScale( const std::string& ini_path ) {
    std::ifstream f( ini_path, std::ios::binary );
    if ( !f ) return std::nullopt;
    std::ostringstream text;
    text << f.rdbuf();
    return parsePersistedUiScale( text.str() );
}

bool deserializePortableLayout( const std::string& json, LayoutState& layout, std::string& err ) {
    layout = LayoutState{};
    if ( json.empty() ) return true;
    nlohmann::json j;
    try {
        j = nlohmann::json::parse( json );
    } catch ( const std::exception& ex ) {
        err = std::string( "panels.json: " ) + ex.what();
        return false;
    }
    if ( !j.is_object() )
        return ( err = "panels.json: expected a JSON object", false );
    try {
        layout.panels       = j.value( "panels", std::vector<PanelLayoutState>() );
        layout.windows_open = j.value( "windows_open", std::map<std::string, bool>() );
        layout.history      = j.value( "history_buffer", HistoryBufferState() );
        layout.ui_scale     = j.value( "ui_scale", std::string() );
        readShellState( j, layout );
    } catch ( const std::exception& ex ) {
        err = std::string( "panels.json parse error: " ) + ex.what();
        return false;
    }
    return true;
}

std::string loadLayout( const std::string& path, GuiContext& ctx ) {
    std::ifstream f( path );
    if ( !f.is_open() )
        return "ERROR: cannot open layout file '" + path + "'";

    nlohmann::json j;
    try {
        f >> j;
    } catch ( const std::exception& e ) {
        return std::string( "ERROR: invalid layout JSON: " ) + e.what();
    }

    if ( !j.is_object() || !j.contains( "imgui_ini_snapshot" ) || !j.contains( "panels" ) )
        return "ERROR: layout file '" + path + "' is missing required sections";

    LayoutState layout;
    try {
        layout.imgui_ini_snapshot = j.value( "imgui_ini_snapshot", std::string() );
        layout.panels             = j.value( "panels", std::vector<PanelLayoutState>() );
        layout.windows_open       = j.value( "windows_open", std::map<std::string, bool>() );
        layout.history            = j.value( "history_buffer", HistoryBufferState() );
        readShellState( j, layout );
    } catch ( const std::exception& e ) {
        return std::string( "ERROR: layout JSON parse error: " ) + e.what();
    }

    std::string warn;
    if ( j.contains( "phoenix_version" ) ) {
        try {
            const std::string saved = j["phoenix_version"].get<std::string>();
            if ( versionFamily( saved ) != versionFamily( kPhoenixVersion ) )
                warn = " (saved by " + saved + ", current " + kPhoenixVersion + ")";
        } catch ( const std::exception& e ) {
            return std::string( "ERROR: layout JSON parse error: " ) + e.what();
        }
    }

    const std::string applied = applyLayoutState( ctx, layout );
    return warn.empty() ? applied : warn + applied;
}

namespace {
/**
 * @brief Runs the native save dialog for one filter and returns the chosen path.
 * libnfd's UTF-8 entry points exist only on Windows; elsewhere the native narrow
 * path type is used, hence the two branches per helper.
 * @param[in] filter_name [const char*] Label of the file-type filter shown in the dialog.
 * @param[in] ext [const char*] Comma-separated extension list for the filter, without dots.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in; empty for the platform default.
 * @param[in] default_name [const std::string&] File name pre-filled in the dialog; empty for none.
 * @return [std::string] The path, or an empty string when the dialog is cancelled.
 */
std::string nfdSave( const char* filter_name, const char* ext, const std::string& default_dir,
                     const std::string& default_name ) {
    NFD::Guard guard;
#ifdef _WIN32
    NFD::UniquePathU8 out;
    const nfdu8filteritem_t filter = { filter_name, ext };
    const nfdresult_t res = NFD::SaveDialog( out, &filter, 1,
                                             default_dir.empty() ? nullptr : default_dir.c_str(),
                                             default_name.empty() ? nullptr : default_name.c_str() );
#else
    NFD::UniquePathN out;
    const nfdnfilteritem_t filter = { filter_name, ext };
    const nfdresult_t res = NFD::SaveDialog( out, &filter, 1,
                                             default_dir.empty() ? nullptr : default_dir.c_str(),
                                             default_name.empty() ? nullptr : default_name.c_str() );
#endif
    if ( res != NFD_OKAY || !out ) return {};
    return std::string( out.get() );
}

/**
 * @brief Runs the native open dialog for one filter and returns the chosen path.
 * @param[in] filter_name [const char*] Label of the file-type filter shown in the dialog.
 * @param[in] ext [const char*] Comma-separated extension list for the filter, without dots.
 * @param[in] default_dir [const std::string&] Directory the dialog opens in; empty for the platform default.
 * @return [std::string] The path, or an empty string when the dialog is cancelled.
 */
std::string nfdOpen( const char* filter_name, const char* ext, const std::string& default_dir ) {
    NFD::Guard guard;
#ifdef _WIN32
    NFD::UniquePathU8 out;
    const nfdu8filteritem_t filter = { filter_name, ext };
    const nfdresult_t res = NFD::OpenDialog( out, &filter, 1,
                                             default_dir.empty() ? nullptr : default_dir.c_str() );
#else
    NFD::UniquePathN out;
    const nfdnfilteritem_t filter = { filter_name, ext };
    const nfdresult_t res = NFD::OpenDialog( out, &filter, 1,
                                             default_dir.empty() ? nullptr : default_dir.c_str() );
#endif
    if ( res != NFD_OKAY || !out ) return {};
    return std::string( out.get() );
}
}

std::string pickLayoutSavePath( const std::string& default_dir, const std::string& default_name ) {
    return nfdSave( "PHOENIX layout", "layout", default_dir, default_name );
}

std::string pickLayoutOpenPath( const std::string& default_dir ) {
    return nfdOpen( "PHOENIX layout", "layout", default_dir );
}

std::string pickProjectSavePath( const std::string& default_dir, const std::string& default_name ) {
    return nfdSave( "PHOENIX project", "phoenix", default_dir, default_name );
}

std::string pickProjectOpenPath( const std::string& default_dir ) {
    return nfdOpen( "PHOENIX project", "phoenix", default_dir );
}

std::string pickSystemOpenPath( const std::string& default_dir ) {
    return nfdOpen( "PHOENIX system", "system", default_dir );
}

std::string pickTextOpenPath( const std::string& default_dir ) {
    return nfdOpen( "Text file", "txt,cfg,config,dat,csv", default_dir );
}

std::string pickMatrixOpenPath( const std::string& default_dir ) {
    return nfdOpen( "PHOENIX matrix", "npy,ash,txt", default_dir );
}

std::string pickMatrixSavePath( const std::string& default_dir, const std::string& default_name ) {
    return nfdSave( "PHOENIX matrix", "npy", default_dir, default_name );
}

std::string pickDirectoryPath( const std::string& default_dir ) {
    NFD::Guard guard;
#ifdef _WIN32
    NFD::UniquePathU8 out;
    const nfdresult_t res = NFD::PickFolder( out, default_dir.empty() ? nullptr : default_dir.c_str() );
#else
    NFD::UniquePathN out;
    const nfdresult_t res = NFD::PickFolder( out, default_dir.empty() ? nullptr : default_dir.c_str() );
#endif
    if ( res != NFD_OKAY || !out ) return {};
    return std::string( out.get() );
}

}

#endif
