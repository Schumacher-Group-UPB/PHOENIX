#ifdef SFML_RENDER

#include "gui/core/layout_io.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>
#include "nlohmann/json.hpp"
#include "imgui.h"
#include "nfd.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/tracked_cuts.hpp"

namespace PHOENIX::Gui {

namespace {

// Stable key -> WindowRegistry open-flag accessor. A single list drives both
// save (capture open flags) and load (restore open flags) so the keys never
// drift. `open` is a member of a nested window object, so it is reached via a
// captureless lambda converted to a function pointer.
constexpr std::pair<const char*, bool& (*)( WindowRegistry& )> kOpenWindows[] = {
    { "parameters",       []( WindowRegistry& w ) -> bool& { return w.parameters.open; } },
    // A layout saved without these keys leaves them at their default (open).
    { "snapshots",        []( WindowRegistry& w ) -> bool& { return w.snapshots.open; } },
    { "overview",         []( WindowRegistry& w ) -> bool& { return w.overview.open; } },
    { "run_summary",      []( WindowRegistry& w ) -> bool& { return w.run_summary.open; } },
    { "observables",      []( WindowRegistry& w ) -> bool& { return w.observables.open; } },
    { "topology",         []( WindowRegistry& w ) -> bool& { return w.topology.open; } },
    { "mode",             []( WindowRegistry& w ) -> bool& { return w.mode.open; } },
    { "tracked_points",   []( WindowRegistry& w ) -> bool& { return w.tracked_points.open; } },
    { "tracked_cuts",     []( WindowRegistry& w ) -> bool& { return w.tracked_cuts.open; } },
    { "benchmark",        []( WindowRegistry& w ) -> bool& { return w.benchmark.open; } },
    { "runstring",        []( WindowRegistry& w ) -> bool& { return w.runstring.open; } },
    { "timeline",         []( WindowRegistry& w ) -> bool& { return w.timeline.open; } },
    { "snapshot_preview", []( WindowRegistry& w ) -> bool& { return w.snapshot_preview.open; } },
    // "history_viewer" and "history_matrix" both address the merged window,
    // so either key restores the same open flag.
    { "history_viewer",   []( WindowRegistry& w ) -> bool& { return w.history_matrix.open; } },
    { "history_matrix",   []( WindowRegistry& w ) -> bool& { return w.history_matrix.open; } },
};

// Valid index ranges for the persisted enum-like fields (values come from
// untrusted .layout files and are cast back to enums).
constexpr int kViewModeCount  = 3; // MatrixPanel::ViewMode
constexpr int kDisplayModeCount = 5; // DisplayMode

// Same lower clamp as historyWindowRow()/bufferCapRow() (plot_controls.cpp),
// duplicated here because the constants live in that .cpp's anonymous namespace.
// A persisted cap has no hard ceiling (bounded only by memory / the int range);
// a display window clamps to [this, its cap].
constexpr int kMinHistoryWindow = 10;

#ifdef PHOENIX_VERSION
constexpr const char* kPhoenixVersion = PHOENIX_VERSION;
#else
constexpr const char* kPhoenixVersion = "unknown";
#endif

// Compare only the pre-dash semantic prefix (e.g. "v0.4.0") so dev builds
// (v0.0.0-development-<timestamp>) don't warn against each other.
std::string versionFamily( const std::string& v ) {
    const size_t dash = v.find( '-' );
    return dash == std::string::npos ? v : v.substr( 0, dash );
}

} // namespace

// JSON conversion. to_json/from_json read/write raw values + defaults; the
// per-field validation (enum range, min clamps) is applied in the single
// field table in panelLayoutStateFrom/applyPanelLayoutState below — so it
// lives in exactly one place.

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
    j["download_every"]   = s.download_every;
    j["subsample_3d"]     = s.subsample_3d;
}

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
    s.download_every    = j.value( "download_every", 1 );
    s.subsample_3d      = j.value( "subsample_3d", 1 );
}

void to_json( nlohmann::json& j, const HistoryBufferState& h ) {
    j = nlohmann::json::object();
    j["points_max_hist"]   = h.points_max_hist;
    j["points_window"]     = h.points_window;
    j["cuts_max_hist"]     = h.cuts_max_hist;
    j["cuts_window"]       = h.cuts_window;
    j["envelope_max_hist"] = h.envelope_max_hist;
    j["envelope_windows"]  = h.envelope_windows;
}

void from_json( const nlohmann::json& j, HistoryBufferState& h ) {
    h.points_max_hist   = j.value( "points_max_hist", h.points_max_hist );
    h.points_window     = j.value( "points_window", h.points_window );
    h.cuts_max_hist     = j.value( "cuts_max_hist", h.cuts_max_hist );
    h.cuts_window       = j.value( "cuts_window", h.cuts_window );
    h.envelope_max_hist = j.value( "envelope_max_hist", h.envelope_max_hist );
    h.envelope_windows  = j.value( "envelope_windows", h.envelope_windows );
}

// Live panel <-> persisted state. Both directions are written out explicitly;
// the per-field normalizations below mirror from_json so the state loaded from
// a file is clamped identically whether it goes through JSON or a live panel.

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
    p.download_every    = std::max( 1, s.download_every );
    p.subsample_3d      = std::max( 1, s.subsample_3d );
}

LayoutState captureLayout( const GuiContext& ctx ) {
    LayoutState layout;

    size_t ini_size = 0;
    const char* ini = ImGui::SaveIniSettingsToMemory( &ini_size );
    if ( ini != nullptr ) // SaveIniSettingsToMemory can return null with empty settings
        layout.imgui_ini_snapshot.assign( ini, ini_size );

    for ( const auto& p : ctx.panels.panels ) {
        const std::string label = ctx.matrices.validIndex( p.selected )
                                  ? ctx.matrices[p.selected].label : std::string();
        layout.panels.push_back( panelLayoutStateFrom( p, label ) );
    }

    for ( const auto& [name, get] : kOpenWindows )
        layout.windows_open[name] = get( ctx.windows );

    // History-buffer caps + display windows.
    layout.history.points_max_hist   = ctx.tracked_points.max_hist;
    layout.history.points_window     = ctx.windows.tracked_points.windowDepth();
    layout.history.cuts_max_hist     = ctx.tracked_cuts.max_hist;
    layout.history.cuts_window       = ctx.windows.tracked_cuts.windowDepth();
    layout.history.envelope_max_hist = ctx.env_histories.max_hist;
    layout.history.envelope_windows.clear();
    for ( const auto& h : ctx.env_histories.histories )
        layout.history.envelope_windows[h.label] = h.hist_window;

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

    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << j.dump( 2 );
    f.flush();
    return bool( f );
}

std::string applyLayoutState( GuiContext& ctx, const LayoutState& layout ) {
    std::string warn;

    // 1) Restore window geometry/docking from the raw imgui.ini snapshot.
    if ( !layout.imgui_ini_snapshot.empty() )
        ImGui::LoadIniSettingsFromMemory( layout.imgui_ini_snapshot.c_str(),
                                          (size_t)layout.imgui_ini_snapshot.size() );

    // 2) Rebuild the matrix panels from stored content state. A layout saved
    //    against a different system references matrices that are not declared
    //    here; those panels are dropped. Window IDs are untouched (they key on
    //    ##view_N), so docking survives even when a panel's matrix disappears.
    ctx.panels.clear();
    int               added = 0;
    std::vector<std::string> removed;
    for ( const auto& s : layout.panels ) {
        if ( ctx.panels.addFromState( ctx, s ) )
            ++added;
        else if ( !s.matrix_label.empty() )
            removed.push_back( s.matrix_label );
    }
    // Fall back to the generic first panel when every stored panel was removed,
    // so the workspace is not left empty. A solver must exist (a live panel
    // against the pre-launch grid would carry wrong dimensions).
    if ( added == 0 && !layout.panels.empty() && ctx.hasSolver() && ctx.matrices.count() > 0 )
        ctx.panels.add( ctx, 0 );
    if ( !removed.empty() ) {
        warn += " [matrix panel(s) not available in this simulation:";
        for ( const auto& m : removed ) warn += " '" + m + "'";
        warn += "]";
    }

    // 3) Restore singleton-window open/closed state.
    for ( const auto& [name, get] : kOpenWindows ) {
        const auto it = layout.windows_open.find( name );
        if ( it != layout.windows_open.end() )
            get( ctx.windows ) = it->second;
    }

    // 4) Restore history-buffer caps + display windows.
    // A display window always clamps against its own cap. There is NO hard
    // ceiling on a cap (bounded only by memory / the int range); only the lower
    // clamp is enforced here. Lowering the envelope cap trims now so a paused
    // run does not keep the oversized deques until the next push.
    const auto& h = layout.history;
    const int p_max = std::max( h.points_max_hist, kMinHistoryWindow );
    ctx.tracked_points.setMaxHist( ctx, p_max ); // also propagates to the store
    ctx.windows.tracked_points.setWindowDepth( std::clamp( h.points_window, kMinHistoryWindow, p_max ) );
    const int c_max = std::max( h.cuts_max_hist, kMinHistoryWindow );
    ctx.tracked_cuts.setMaxHist( ctx, c_max ); // also propagates to the store
    ctx.windows.tracked_cuts.setWindowDepth( std::clamp( h.cuts_window, kMinHistoryWindow, c_max ) );
    const int e_max = std::max( h.envelope_max_hist, kMinHistoryWindow );
    ctx.env_histories.max_hist = e_max;
    for ( auto& eh : ctx.env_histories.histories ) {
        const auto it = h.envelope_windows.find( eh.label );
        if ( it != h.envelope_windows.end() )
            eh.hist_window = std::clamp( it->second, kMinHistoryWindow, e_max );
    }
    ctx.env_histories.trimTo( e_max );

    return warn.empty() ? std::string() : "Layout loaded with warnings:" + warn;
}

std::string serializePortableLayout( const LayoutState& layout ) {
    nlohmann::json j;
    j["panels"]         = layout.panels;
    j["windows_open"]   = layout.windows_open;
    j["history_buffer"] = layout.history;
    return j.dump( 2 );
}

bool deserializePortableLayout( const std::string& json, LayoutState& layout, std::string& err ) {
    layout = LayoutState{};
    if ( json.empty() ) return true; // a project may have none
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
// Shared NFD save/open helpers so the .layout and .phoenix pickers differ only
// in the filter name + extension.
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
} // namespace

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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
