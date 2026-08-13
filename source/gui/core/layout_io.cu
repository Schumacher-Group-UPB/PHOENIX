#ifdef SFML_RENDER

#include "gui/core/layout_io.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include "nlohmann/json.hpp"
#include "imgui.h"
#include "nfd.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Stable key -> WindowRegistry open-flag accessor. A single list drives both
// save (capture open flags) and load (restore open flags) so the keys never
// drift. `open` is a member of a nested window object, so it is reached via a
// captureless lambda converted to a function pointer.
constexpr std::pair<const char*, bool& (*)( WindowRegistry& )> kOpenWindows[] = {
    { "parameters",      []( WindowRegistry& w ) -> bool& { return w.parameters.open; } },
    { "plots",           []( WindowRegistry& w ) -> bool& { return w.plots.open; } },
    { "envelope_plots",  []( WindowRegistry& w ) -> bool& { return w.envelope_plots.open; } },
    { "tracked_points",  []( WindowRegistry& w ) -> bool& { return w.tracked_points.open; } },
    { "tracked_cuts",    []( WindowRegistry& w ) -> bool& { return w.tracked_cuts.open; } },
    { "benchmark",       []( WindowRegistry& w ) -> bool& { return w.benchmark.open; } },
    { "runstring",       []( WindowRegistry& w ) -> bool& { return w.runstring.open; } },
    { "timeline",        []( WindowRegistry& w ) -> bool& { return w.timeline.open; } },
    { "snapshot_preview", []( WindowRegistry& w ) -> bool& { return w.snapshot_preview.open; } },
};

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

// ---------------------------------------------------------------------------
// JSON conversion (DRY single source for every field a layout captures)
// ---------------------------------------------------------------------------

void to_json( nlohmann::json& j, const PanelLayoutState& s ) {
    j = nlohmann::json{
        { "panel_id",         s.panel_id },
        { "matrix",           s.matrix_label },
        { "view_mode",        s.view_mode },
        { "display_mode",     s.display_mode },
        { "colormap",         s.colormap_idx },
        { "log_scale",        s.log_scale },
        { "use_manual_range", s.use_manual_range },
        { "manual_min",       s.manual_min },
        { "manual_max",       s.manual_max },
        { "slice_axis",       s.slice_axis },
        { "slice_index",      s.slice_index },
        { "show_abs_curve",   s.show_abs_curve },
        { "show_re_curve",    s.show_re_curve },
        { "show_im_curve",    s.show_im_curve },
        { "show_arg_curve",   s.show_arg_curve },
        { "zoom",             s.zoom_scale },
        { "pan_x",            s.pan_u },
        { "pan_y",            s.pan_v },
        { "square_aspect",    s.square_aspect },
        { "fft_shift",        s.fft_shift },
        { "frozen",           s.frozen },
        { "linked_zoom",      s.linked_zoom },
        { "show_colorbar",    s.show_colorbar },
        { "show_axis_ticks",  s.show_axis_ticks },
        { "download_every",   s.download_every },
    };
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
    s.square_aspect     = j.value( "square_aspect", false );
    s.fft_shift         = j.value( "fft_shift", false );
    s.frozen            = j.value( "frozen", false );
    s.linked_zoom       = j.value( "linked_zoom", false );
    s.show_colorbar     = j.value( "show_colorbar", true );
    s.show_axis_ticks   = j.value( "show_axis_ticks", false );
    s.download_every    = std::max( 1, j.value( "download_every", 1 ) );
}

// ---------------------------------------------------------------------------
// Live panel <-> persisted state
// ---------------------------------------------------------------------------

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
    return s;
}

void applyPanelLayoutState( MatrixPanel& p, const PanelLayoutState& s ) {
    p.view_mode         = (MatrixPanel::ViewMode)s.view_mode;
    p.display_mode      = (DisplayMode)s.display_mode;
    p.colormap_idx      = s.colormap_idx;
    p.log_scale         = s.log_scale;
    p.use_manual_range  = s.use_manual_range;
    p.manual_min        = s.manual_min;
    p.manual_max        = s.manual_max;
    p.slice_axis        = s.slice_axis;
    p.slice_index       = s.slice_index;
    p.show_abs_curve    = s.show_abs_curve;
    p.show_re_curve     = s.show_re_curve;
    p.show_im_curve     = s.show_im_curve;
    p.show_arg_curve    = s.show_arg_curve;
    p.zoom_scale        = s.zoom_scale;
    p.pan_u             = s.pan_u;
    p.pan_v             = s.pan_v;
    p.square_aspect     = s.square_aspect;
    p.fft_shift         = s.fft_shift;
    p.frozen            = s.frozen;
    p.linked_zoom       = s.linked_zoom;
    p.show_colorbar     = s.show_colorbar;
    p.show_axis_ticks   = s.show_axis_ticks;
    p.download_every    = std::max( 1, s.download_every );
}

// ---------------------------------------------------------------------------
// Capture / save / load
// ---------------------------------------------------------------------------

LayoutState captureLayout( const GuiContext& ctx ) {
    LayoutState layout;

    size_t ini_size = 0;
    const char* ini = ImGui::SaveIniSettingsToMemory( &ini_size );
    layout.imgui_ini_snapshot.assign( ini, ini_size );

    for ( const auto& p : ctx.panels.panels ) {
        const std::string label = ctx.matrices.validIndex( p.selected )
                                  ? ctx.matrices[p.selected].label : std::string();
        layout.panels.push_back( panelLayoutStateFrom( p, label ) );
    }

    for ( const auto& [name, get] : kOpenWindows )
        layout.windows_open[name] = get( ctx.windows );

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

    std::ofstream f( path );
    if ( !f.is_open() ) return false;
    f << j.dump( 2 );
    f.flush();
    return bool( f );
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
    } catch ( const std::exception& e ) {
        return std::string( "ERROR: layout JSON parse error: " ) + e.what();
    }

    std::string warn;
    if ( j.contains( "phoenix_version" ) ) {
        const std::string saved = j["phoenix_version"].get<std::string>();
        if ( versionFamily( saved ) != versionFamily( kPhoenixVersion ) )
            warn = " (saved by " + saved + ", current " + kPhoenixVersion + ")";
    }

    // 1) Restore window geometry/docking from the raw imgui.ini snapshot.
    if ( !layout.imgui_ini_snapshot.empty() )
        ImGui::LoadIniSettingsFromMemory( layout.imgui_ini_snapshot.c_str(),
                                          (size_t)layout.imgui_ini_snapshot.size() );

    // 2) Rebuild the matrix panels from stored content state.
    ctx.panels.clear();
    for ( const auto& s : layout.panels )
        if ( !ctx.panels.addFromState( ctx, s ) )
            warn += " [matrix '" + s.matrix_label + "' not available in this simulation]";

    // 3) Restore singleton-window open/closed state.
    for ( const auto& [name, get] : kOpenWindows ) {
        const auto it = layout.windows_open.find( name );
        if ( it != layout.windows_open.end() )
            get( ctx.windows ) = it->second;
    }

    return warn.empty() ? std::string() : "Layout loaded with warnings:" + warn;
}

// ---------------------------------------------------------------------------
// Native file dialogs (first NFD use in the codebase)
// ---------------------------------------------------------------------------

std::string pickLayoutSavePath( const std::string& default_dir, const std::string& default_name ) {
    NFD::Guard guard;
#ifdef _WIN32
    NFD::UniquePathU8 out;
    const nfdu8filteritem_t filter = { "PHOENIX layout", "layout" };
    const nfdresult_t res = NFD::SaveDialog( out, &filter, 1, default_dir.c_str(), default_name.c_str() );
#else
    NFD::UniquePathN out;
    const nfdnfilteritem_t filter = { "PHOENIX layout", "layout" };
    const nfdresult_t res = NFD::SaveDialog( out, &filter, 1, default_dir.c_str(), default_name.c_str() );
#endif
    if ( res != NFD_OKAY || !out ) return {};
    return std::string( out.get() );
}

std::string pickLayoutOpenPath( const std::string& default_dir ) {
    NFD::Guard guard;
#ifdef _WIN32
    NFD::UniquePathU8 out;
    const nfdu8filteritem_t filter = { "PHOENIX layout", "layout" };
    const nfdresult_t res = NFD::OpenDialog( out, &filter, 1, default_dir.c_str() );
#else
    NFD::UniquePathN out;
    const nfdnfilteritem_t filter = { "PHOENIX layout", "layout" };
    const nfdresult_t res = NFD::OpenDialog( out, &filter, 1, default_dir.c_str() );
#endif
    if ( res != NFD_OKAY || !out ) return {};
    return std::string( out.get() );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
