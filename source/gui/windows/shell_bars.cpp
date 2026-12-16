/**
 * @file shell_bars.cpp
 * @brief Top bar, left rail and status bar of the shell, and the menu commands behind them.
 */

#ifdef SFML_RENDER

#include "gui/windows/shell_bars.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui-SFML.h"

#include "backend/backend.hpp"
#include "misc/print.hpp"
#include "resources/banner_png.hpp"
#include "solver/solver.hpp"

#include "gui/core/dock_layout.hpp"
#include "gui/core/editor_types.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/core/rail_tabs.hpp"
#include "gui/core/shortcuts.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/workbench.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr ImGuiWindowFlags kBarFlags = ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings |
                                       ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoDocking |
                                       ImGuiWindowFlags_NoNav; ///< Flags shared by the three side bars.

/**
 * @brief Width of a button that shows @p label, like ImGui::Button with auto size.
 * @param[in] label [const char*] Label text.
 * @return [float] Width in pixels.
 */
float buttonWidth( const char* label ) {
    return ImGui::CalcTextSize( label, nullptr, true ).x + 2.f * ImGui::GetStyle().FramePadding.x;
}

/**
 * @brief Texts of the transport buttons.
 */
struct TransportLabels {
    std::string launch;       ///< Launch button.
    std::string pause;        ///< Pause or Resume, by the current state.
    std::string pause_widest; ///< The wider of the two, so the button keeps its width.
    std::string stop;         ///< Stop button.
};

/**
 * @brief The transport button texts.
 * @param[in] paused [bool] Whether the run is paused.
 * @return [TransportLabels] Icon and name of each button.
 */
TransportLabels transportLabels( bool paused ) {
    const std::string pause = std::string( Icon::kPause ) + "  ";
    return { std::string( Icon::kPlay ) + "  Launch", pause + ( paused ? "Resume" : "Pause" ), pause + "Resume",
             std::string( Icon::kStop ) + "  Stop" };
}

/**
 * @brief Width reserved for the run-state readout, including the space after it.
 * @return [float] Width in pixels.
 */
float stateWidth() { return Layout::px( 132.f ) + ImGui::GetStyle().ItemSpacing.x; }

/**
 * @brief Text of a workbench tab; the collapsed list adds a chevron.
 * @param[in] name [const std::string&] Workbench name.
 * @param[in] fit [TabsFit] How the tabs are drawn.
 * @return [std::string] Tab text.
 */
std::string workbenchTabLabel( const std::string& name, TabsFit fit ) {
    return fit == TabsFit::List ? name + "  " + Icon::kChevronDown : name;
}

/**
 * @brief Width of a workbench tab.
 * @param[in] label [const std::string&] Text from workbenchTabLabel().
 * @param[in] fit [TabsFit] How the tabs are drawn.
 * @return [float] Width in pixels.
 */
float workbenchTabWidth( const std::string& label, TabsFit fit ) {
    return ImGui::CalcTextSize( label.c_str() ).x + 2.f * Layout::px( fit == TabsFit::Full ? 20.f : 10.f );
}

/**
 * @brief Width of the workbench tab strip without the add button.
 * @param[in] set [const WorkbenchSet&] The workbenches.
 * @param[in] fit [TabsFit] How the tabs are drawn.
 * @return [float] Width in pixels.
 */
float workbenchTabsWidth( const WorkbenchSet& set, TabsFit fit ) {
    const auto& items = set.items();
    float       total = 4.f;
    for ( int i = 0; i < (int)items.size(); ++i )
        if ( fit != TabsFit::List || i == set.active() )
            total += workbenchTabWidth( workbenchTabLabel( items[(size_t)i].name, fit ), fit );
    return total;
}

/**
 * @brief Measures the parts of the top bar right of the menus.
 * @param[in] ctx [const GuiContext&] GUI context supplying the workbenches.
 * @return [TopBarWidths] Widths in pixels.
 */
TopBarWidths topBarWidths( const GuiContext& ctx ) {
    const WorkbenchSet&   set  = ctx.dock.workbenches;
    const float           add  = Layout::px( 8.f ) + Layout::fieldH();
    const float           gaps = 2.f * ImGui::GetStyle().ItemSpacing.x;
    const TransportLabels text = transportLabels( false );
    TopBarWidths          w;
    w.tabs            = workbenchTabsWidth( set, TabsFit::Full ) + add;
    w.tabs_tight      = workbenchTabsWidth( set, TabsFit::Tight ) + add;
    w.tabs_list       = workbenchTabsWidth( set, TabsFit::List ) + add;
    w.state           = stateWidth();
    w.transport       = buttonWidth( text.launch.c_str() ) + buttonWidth( text.pause_widest.c_str() ) + buttonWidth( text.stop.c_str() ) + gaps;
    w.transport_icons = 3.f * Layout::fieldH() + gaps;
    w.gap             = Layout::px( 16.f );
    return w;
}

/**
 * @brief Menu item whose accelerator column shows the key of a global shortcut.
 * @param[in] label [const char*] Item text.
 * @param[in] action [ShortcutAction] Shortcut whose key label is shown.
 * @param[in] enabled [bool] false to grey the item out.
 * @return [bool] true when the item was clicked.
 */
bool shortcutItem( const char* label, ShortcutAction action, bool enabled = true ) {
    return ImGui::MenuItem( label, shortcutLabel( action ), false, enabled );
}

/**
 * @brief Whether an editor is being dragged by its header type chip.
 * @return [bool] true while a kEditorDragPayload drag is in progress.
 */
bool editorDragActive() {
    const ImGuiPayload* payload = ImGui::GetDragDropPayload();
    return payload && payload->IsDataType( kEditorDragPayload );
}

/**
 * @brief Accepts a dragged editor dropped on the previous item.
 * @return [std::string] ImGui id of the dropped editor window, or empty when nothing was dropped on the item this frame.
 */
std::string acceptEditorDrop() {
    std::string id;
    if ( ImGui::BeginDragDropTarget() ) {
        if ( const ImGuiPayload* payload = ImGui::AcceptDragDropPayload( kEditorDragPayload ) )
            id = static_cast<const char*>( payload->Data );
        ImGui::EndDragDropTarget();
    }
    return id;
}

/**
 * @brief The File menu body: project, config and layout files, then Preferences.
 * "Load Project" shows the Data tab, which hosts the import review, and stops a live run first.
 * @param[in,out] ctx [GuiContext&] GUI context.
 */
void fileMenu( GuiContext& ctx ) {
    auto& w = ctx.windows;
    if ( ImGui::MenuItem( "Save Project..." ) ) w.projects.openSaveProject();
    if ( ImGui::MenuItem( "Load Project..." ) ) {
        ctx.goto_setup_project_tab = true;
        w.properties.open          = true;
        if ( ctx.mode == AppMode::Running ) ctx.pending_stop = true;
    }
    ImGui::Separator();
    if ( ImGui::MenuItem( "Save Config as .txt..." ) ) w.projects.openSaveConfig();
    ImGui::Separator();
    if ( ImGui::BeginMenu( "Layout" ) ) {
        const std::string out_dir = ctx.system().filehandler.workspacePath;
        if ( ImGui::MenuItem( "Reset Layout" ) ) ctx.dock.resetToDefault();
        ImGui::Separator();
        if ( ImGui::MenuItem( "Save Layout..." ) ) {
            const std::string p = pickLayoutSavePath( out_dir, "workspace.layout" );
            if ( !p.empty() ) ctx.pending_save_layout = p;
        }
        if ( ImGui::MenuItem( "Load Layout..." ) ) {
            const std::string p = pickLayoutOpenPath( out_dir );
            if ( !p.empty() ) ctx.pending_load_layout = p;
        }
        ImGui::Separator();
        if ( ImGui::MenuItem( "Save as Default" ) ) ctx.pending_save_layout = out_dir + "default.layout";
        if ( ImGui::MenuItem( "Load Default" ) ) ctx.pending_load_layout = out_dir + "default.layout";
        ImGui::EndMenu();
    }
    ImGui::Separator();
    ImGui::MenuItem( "Preferences...", nullptr, &w.preferences.open );
}

/**
 * @brief The Window menu body: run actions, editors, windows, workbenches and pop-out.
 * @param[in,out] ctx [GuiContext&] GUI context.
 * @param[in] table [const WindowTable&] Windows offered by the "Pop out" submenu.
 */
void windowMenu( GuiContext& ctx, const WindowTable& table ) {
    auto&      w    = ctx.windows;
    const bool live = ctx.hasSolver();
    if ( shortcutItem( ctx.solver_ctl.paused() ? "Resume" : "Pause", ShortcutAction::PauseResume, live ) )
        ctx.solver_ctl.togglePaused();
    if ( ImGui::MenuItem( "Stop Run", nullptr, false, live ) ) ctx.pending_stop = true;
    if ( shortcutItem( "Take Snapshot", ShortcutAction::Snapshot, live ) ) ctx.shortcuts.snapshot = true;
    ImGui::Separator();

    if ( shortcutItem( "New View", ShortcutAction::NewView ) ) requestEditor( ctx, EditorKind::Matrix );
    if ( shortcutItem( "New Envelope Editor", ShortcutAction::EnvelopeEditor ) ) requestEditor( ctx, EditorKind::Envelope );
    if ( shortcutItem( "Tile Views", ShortcutAction::TileViews ) ) ctx.dock.tileViews( ctx.panels.openTitles() );
    if ( !ctx.panels.panels.empty() && ImGui::BeginMenu( "Views" ) ) {
        for ( auto& p : ctx.panels.panels ) {
            bool vis = p.open;
            if ( ImGui::MenuItem( stripImGuiId( p.title ).c_str(), nullptr, &vis ) ) p.open = vis;
        }
        ImGui::EndMenu();
    }
    ImGui::Separator();

    ImGui::MenuItem( "Time Evolution",    nullptr, &w.tracked_points.open );
    ImGui::MenuItem( "Kymograph",         nullptr, &w.tracked_cuts.open );
    ImGui::MenuItem( "Topology",          nullptr, &w.topology.open );
    ImGui::MenuItem( "Observables",       nullptr, &w.observables.open );
    ImGui::MenuItem( "Mode",              nullptr, &w.mode.open );
    ImGui::MenuItem( "Overview",          nullptr, &w.overview.open );
    ImGui::MenuItem( "Run Summary",       nullptr, &w.run_summary.open );
    ImGui::MenuItem( "Timeline",          nullptr, &w.timeline.open );
    ImGui::MenuItem( "History Matrix",    nullptr, &w.history_matrix.open );
    ImGui::MenuItem( "Snapshot Compare",  nullptr, &w.snapshot_compare.open );
    ImGui::MenuItem( "Benchmarking",      nullptr, &w.benchmark.open );
    const PHOENIX::BackendCapabilities* caps = PHOENIX::BackendRegistry::find( ctx.system().backend );
    if ( caps && !caps->supports_live_instrumentation ) attachTooltip( "Live benchmarking requires the CUDA backend" );
    if ( ImGui::MenuItem( "Runstring", nullptr, w.runstring.open ) ) {
        w.runstring.open = !w.runstring.open;
        if ( w.runstring.open ) {
            ctx.syncAnalysisSpecs();
            w.runstring.refresh( ctx.system() );
        }
    }
    ImGui::MenuItem( "\xCE\x94t Schedule", nullptr, &w.dt_schedule.open );
    ImGui::Separator();

    ImGui::MenuItem( "Properties", nullptr, &w.properties.open );
    if ( ImGui::MenuItem( "Snapshots" ) )  w.properties.show( RailTab::Data );
    if ( ImGui::MenuItem( "Developer" ) )  w.properties.show( RailTab::Developer );
    ImGui::Separator();

    if ( ImGui::BeginMenu( "Workbench" ) ) {
        const auto& items = ctx.dock.workbenches.items();
        for ( int i = 0; i < (int)items.size(); ++i )
            if ( ImGui::MenuItem( items[(size_t)i].name.c_str(), nullptr, i == ctx.dock.workbenches.active() ) )
                ctx.dock.workbenches.requestSwitch( i );
        ImGui::EndMenu();
    }
    if ( ImGui::BeginMenu( "Pop out" ) ) {
        for ( const auto& e : table ) {
            const bool out = ctx.popouts.isPoppedOut( e.id );
            if ( ImGui::MenuItem( e.label.c_str(), nullptr, out ) ) {
                if ( out ) ctx.popouts.requestDock( e.id );
                else       ctx.popouts.requestPopout( e.id, ImVec2( 80, 80 ), ImVec2( 900, 620 ) );
            }
        }
        ImGui::EndMenu();
    }
}

/**
 * @brief Formats a duration in seconds as "42 s", "3m 05s" or "1h 02m".
 * @param[in] s [double] Seconds; negative means unknown.
 * @return [std::string] Text, or "--" when unknown.
 */
std::string durationText( double s ) {
    if ( s < 0.0 ) return "--";
    const int  h = (int)s / 3600, m = ( (int)s % 3600 ) / 60, sec = (int)s % 60;
    char buf[32];
    if ( h > 0 )      std::snprintf( buf, sizeof( buf ), "%dh %02dm", h, m );
    else if ( m > 0 ) std::snprintf( buf, sizeof( buf ), "%dm %02ds", m, sec );
    else              std::snprintf( buf, sizeof( buf ), "%d s", sec );
    return buf;
}

}

void ShellBars::render( GuiContext& ctx, const WindowTable& table ) {
    topBar( ctx, table );
    statusBar( ctx );
    rail( ctx );
}

void ShellBars::topBar( GuiContext& ctx, const WindowTable& table ) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::PushStyleColor( ImGuiCol_WindowBg, Theme::appBg() );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 16.f ), 0.f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 0.f );
    const bool open = ImGui::BeginViewportSideBar( "##topbar", vp, ImGuiDir_Up, Layout::px( Layout::kTopBarH ), kBarFlags );
    ImGui::PopStyleVar( 2 );
    ImGui::PopStyleColor();
    if ( open ) {
        const float bar_w = ImGui::GetWindowWidth();
        const float bar_h = ImGui::GetWindowHeight();
        const float y0    = ( bar_h - Layout::fieldH() ) * 0.5f;

        if ( !banner_ ) {
            banner_.emplace();
            if ( banner_->loadFromMemory( PHOENIX::Misc::Resources::banner_png.data(), PHOENIX::Misc::Resources::banner_png.size() ) ) {
                banner_->setSmooth( true );
                (void)banner_->generateMipmap();
            }
        }
        const float bh = bar_h - Layout::px( 14.f );
        ImGui::SetCursorPos( ImVec2( Layout::px( 16.f ), ( bar_h - bh ) * 0.5f ) );
        ImGui::Image( *banner_, ImVec2( bh * 3.f, bh ) );

        ImGui::SetCursorPos( ImVec2( Layout::px( 16.f ) + bh * 3.f + Layout::px( 20.f ), y0 ) );
        menus( ctx, table );
        const float        left    = ImGui::GetCursorPosX() + Layout::px( 16.f );
        const float        right   = bar_w - Layout::px( 16.f );
        const TopBarWidths w       = topBarWidths( ctx );
        const TopBarFit    fit     = fitTopBar( w, right - left );
        const float        right_x = right - topBarRightWidth( w, fit );
        const float        tabs_w  = topBarTabsWidth( w, fit );
        workbenchTabs( ctx, std::max( left, std::min( ( bar_w - tabs_w ) * 0.5f, right_x - w.gap - tabs_w ) ), fit.tabs );
        transport( ctx, right_x, fit );

        ImGui::GetWindowDrawList()->AddLine( ImVec2( ImGui::GetWindowPos().x, ImGui::GetWindowPos().y + bar_h - 1.f ),
                                             ImVec2( ImGui::GetWindowPos().x + bar_w, ImGui::GetWindowPos().y + bar_h - 1.f ),
                                             ImGui::GetColorU32( Theme::border() ) );
    }
    ImGui::End();
}

void ShellBars::menus( GuiContext& ctx, const WindowTable& table ) {
    struct Entry {
        const char* label;
        const char* popup;
    };
    static const Entry kMenus[] = { { "File", "##menu_file" }, { "Window", "##menu_window" }, { "Help", "##menu_help" } };
    for ( const Entry& m : kMenus ) {
        ImGui::SetCursorPosY( ( ImGui::GetWindowHeight() - Layout::fieldH() ) * 0.5f );
        const bool is_open = ImGui::IsPopupOpen( m.popup );
        ImGui::PushStyleColor( ImGuiCol_Button, is_open ? Theme::surface() : ImVec4( 0, 0, 0, 0 ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::surface() );
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::text() );
        const bool clicked = ImGui::Button( m.label );
        ImGui::PopStyleColor( 3 );
        const ImVec2 anchor( ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y + Layout::px( 4.f ) );
        if ( clicked ) ImGui::OpenPopup( m.popup );
        ImGui::SameLine( 0.f, Layout::px( 4.f ) );
        ImGui::SetNextWindowPos( anchor );
        if ( ImGui::BeginPopup( m.popup ) ) {
            if ( m.label[0] == 'F' )      fileMenu( ctx );
            else if ( m.label[0] == 'W' ) windowMenu( ctx, table );
            else                          ImGui::MenuItem( "Keyboard Shortcuts", nullptr, &ctx.windows.shortcuts.open );
            ImGui::EndPopup();
        }
    }
}

void ShellBars::workbenchTabs( GuiContext& ctx, float x0, TabsFit fit ) {
    WorkbenchSet& set   = ctx.dock.workbenches;
    const auto&   items = set.items();
    const float   h     = Layout::fieldH();
    const bool    list  = fit == TabsFit::List;
    const float   total = workbenchTabsWidth( set, fit );

    bool       open_rename = false;
    const auto startRename = [&]( int i ) {
        rename_index_ = i;
        std::snprintf( rename_buf_, sizeof( rename_buf_ ), "%s", items[(size_t)i].name.c_str() );
        open_rename = true;
    };
    ImGui::SetCursorPos( ImVec2( x0, ( ImGui::GetWindowHeight() - h ) * 0.5f ) );

    ImDrawList*  dl    = ImGui::GetWindowDrawList();
    const ImVec2 start = ImGui::GetCursorScreenPos();
    dl->AddRectFilled( start, ImVec2( start.x + total, start.y + h ), ImGui::GetColorU32( Theme::surface() ), Layout::px( Layout::kRadiusSm ) );
    float x = start.x + 2.f;
    for ( int i = 0; i < (int)items.size(); ++i ) {
        if ( list && i != set.active() ) continue;
        const std::string label = workbenchTabLabel( items[(size_t)i].name, fit );
        const float       w     = workbenchTabWidth( label, fit );
        ImGui::SetCursorScreenPos( ImVec2( x, start.y + 2.f ) );
        ImGui::PushID( i );
        const bool clicked = ImGui::InvisibleButton( "##wb", ImVec2( std::max( 1.f, w ), std::max( 1.f, h - 4.f ) ) );
        const bool hovered = ImGui::IsItemHovered();
        const bool dbl     = !list && hovered && ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left );
        const bool active  = i == set.active();
        if ( clicked && list ) ImGui::OpenPopup( "##wb_list" );
        else if ( clicked && !active ) set.requestSwitch( i );
        const std::string dropped = acceptEditorDrop();
        if ( !dropped.empty() ) set.requestMoveEditor( dropped, i );
        if ( dbl ) startRename( i );
        if ( hovered && ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) ImGui::OpenPopup( "##wb_menu" );
        const ImVec2 a( x, start.y + 2.f ), b( x + w, start.y + h - 2.f );
        const bool drop_hot = editorDragActive() && !active && ImGui::IsMouseHoveringRect( a, b );
        if ( active ) dl->AddRectFilled( a, b, ImGui::GetColorU32( Theme::accent() ), Layout::px( 6.f ) );
        else if ( drop_hot ) dl->AddRectFilled( a, b, ImGui::GetColorU32( Theme::accentSoft() ), Layout::px( 6.f ) );
        else if ( hovered ) dl->AddRectFilled( a, b, ImGui::GetColorU32( Theme::surfaceHi() ), Layout::px( 6.f ) );
        if ( drop_hot ) dl->AddRect( a, b, ImGui::GetColorU32( Theme::accent() ), Layout::px( 6.f ), 0, 1.5f );
        const ImVec2 ts = ImGui::CalcTextSize( label.c_str() );
        dl->AddText( ImVec2( a.x + ( b.x - a.x - ts.x ) * 0.5f, a.y + ( b.y - a.y - ts.y ) * 0.5f ),
                     ImGui::GetColorU32( active ? Theme::contrastOn( Theme::accent() ) : Theme::textDim() ), label.c_str() );
        if ( list ) {
            ImGui::SetNextWindowPos( ImVec2( a.x, b.y + Layout::px( 4.f ) ) );
            if ( ImGui::BeginPopup( "##wb_list" ) ) {
                for ( int k = 0; k < (int)items.size(); ++k ) {
                    ImGui::PushID( k );
                    if ( ImGui::MenuItem( items[(size_t)k].name.c_str(), nullptr, k == i ) && k != i ) set.requestSwitch( k );
                    ImGui::PopID();
                }
                ImGui::EndPopup();
            }
        }
        if ( ImGui::BeginPopup( "##wb_menu" ) ) {
            if ( ImGui::MenuItem( "Rename..." ) ) startRename( i );
            if ( ImGui::MenuItem( "Duplicate" ) ) set.requestDuplicate( i );
            if ( ImGui::MenuItem( "Reset to default arrangement" ) ) set.requestReset( i );
            if ( ImGui::MenuItem( "Delete", nullptr, false, items.size() > 1 ) ) set.requestDelete( i );
            ImGui::EndPopup();
        }
        ImGui::PopID();
        x += w;
    }
    if ( open_rename ) ImGui::OpenPopup( "##wb_rename" );
    if ( ImGui::BeginPopup( "##wb_rename" ) ) {
        if ( ImGui::IsWindowAppearing() ) ImGui::SetKeyboardFocusHere();
        ImGui::SetNextItemWidth( Layout::px( 200.f ) );
        if ( ImGui::InputText( "##wb_name", rename_buf_, sizeof( rename_buf_ ), ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_AutoSelectAll ) ) {
            set.rename( rename_index_, rename_buf_ );
            ImGui::CloseCurrentPopup();
        }
        ImGui::EndPopup();
    }

    ImGui::SetCursorScreenPos( ImVec2( start.x + total + Layout::px( 8.f ), start.y ) );
    const bool add_drag = editorDragActive();
    if ( buttonIcon( "##wb_add", Icon::kAdd, "New workbench", add_drag, true ) ) ImGui::OpenPopup( "##wb_add_menu" );
    const std::string dropped_new = acceptEditorDrop();
    if ( !dropped_new.empty() ) set.requestMoveEditor( dropped_new, -1 );
    if ( add_drag && ImGui::IsMouseHoveringRect( ImGui::GetItemRectMin(), ImGui::GetItemRectMax() ) )
        ImGui::GetWindowDrawList()->AddRect( ImGui::GetItemRectMin(), ImGui::GetItemRectMax(), ImGui::GetColorU32( Theme::accent() ),
                                             Layout::px( Layout::kRadiusSm ), 0, 1.5f );
    ImGui::SetNextWindowPos( ImVec2( ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y + Layout::px( 4.f ) ) );
    if ( ImGui::BeginPopup( "##wb_add_menu" ) ) {
        if ( ImGui::MenuItem( "Copy of current arrangement" ) ) set.requestAdd( true );
        if ( ImGui::MenuItem( "Empty (one matrix view)" ) ) set.requestAdd( false );
        ImGui::EndPopup();
    }
}

void ShellBars::transport( GuiContext& ctx, float x0, const TopBarFit& fit ) {
    const RunState        state  = runState( ctx );
    const bool            live   = ctx.hasSolver();
    const bool            paused = ctx.solver_ctl.paused();
    const TransportLabels text   = transportLabels( paused );
    const bool            full   = fit.transport_labels;
    const float           fh     = Layout::fieldH();
    const float           y0     = ( ImGui::GetWindowHeight() - fh ) * 0.5f;
    const auto            width  = [&]( const std::string& label ) { return ImVec2( full ? buttonWidth( label.c_str() ) : fh, 0.f ); };
    const auto            label  = [&]( const std::string& text_label, const char* icon, const char* id ) { return full ? text_label : std::string( icon ) + id; };
    const auto            hint   = [&]( const char* name ) {
        if ( !full && ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) ) tooltipRich( name );
    };

    ImGui::SetCursorPos( ImVec2( x0, y0 ) );
    if ( fit.state ) {
        ScopedUiFont f( UiFont::Small );
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const float  cy = p.y + Layout::fieldH() * 0.5f;
        ImGui::GetWindowDrawList()->AddCircleFilled( ImVec2( p.x + Layout::px( 5.f ), cy ), Layout::px( 4.5f ),
                                                     ImGui::GetColorU32( state == RunState::Idle ? Theme::withAlpha( Theme::textDim(), 0.7f ) : runStateColor( state ) ) );
        const char* state_text = runStateLabel( state );
        ImGui::GetWindowDrawList()->AddText( ImVec2( p.x + Layout::px( 18.f ), cy - ImGui::GetFontSize() * 0.5f ),
                                             ImGui::GetColorU32( Theme::textDim() ), state_text );
    }
    ImGui::SetCursorPos( ImVec2( x0 + ( fit.state ? stateWidth() : 0.f ), y0 ) );
    {
        ScopedDisabled lock( live || ctx.launch_busy );
        if ( buttonPrimary( label( text.launch, Icon::kPlay, "##launch" ).c_str(), width( text.launch ) ) ) ctx.windows.setup.requestLaunch( ctx );
        hint( "Launch" );
    }
    ImGui::SameLine();
    {
        ScopedDisabled lock( !live );
        if ( buttonSecondary( label( text.pause, Icon::kPause, "##pause" ).c_str(), width( text.pause_widest ) ) ) ctx.solver_ctl.togglePaused();
        hint( paused ? "Resume" : "Pause" );
    }
    ImGui::SameLine();
    {
        ScopedDisabled lock( !live );
        if ( buttonDanger( label( text.stop, Icon::kStop, "##stop" ).c_str(), width( text.stop ) ) ) ctx.pending_stop = true;
        hint( "Stop" );
    }
}

void ShellBars::rail( GuiContext& ctx ) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::PushStyleColor( ImGuiCol_WindowBg, Theme::appBg() );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 8.f ), Layout::px( 8.f ) ) );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 0.f );
    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, ImVec2( 0.f, Layout::px( 4.f ) ) );
    const bool open = ImGui::BeginViewportSideBar( "##rail", vp, ImGuiDir_Left, Layout::px( Layout::kRailW ), kBarFlags );
    ImGui::PopStyleVar( 3 );
    ImGui::PopStyleColor();
    if ( open ) {
        PropertiesWindow& props = ctx.windows.properties;
        ImDrawList*       dl    = ImGui::GetWindowDrawList();
        const float       size  = Layout::px( 40.f );
        const float       win_h = ImGui::GetWindowHeight();
        for ( int i = 0; i < kRailTabCount; ++i ) {
            const RailTab     t    = static_cast<RailTab>( i );
            const RailTabInfo& info = railTabInfo( t );
            if ( t == RailTab::System || t == RailTab::Analysis ) {
                ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
                const ImVec2 p = ImGui::GetCursorScreenPos();
                dl->AddLine( ImVec2( p.x + Layout::px( 8.f ), p.y ), ImVec2( p.x + size - Layout::px( 8.f ), p.y ),
                             ImGui::GetColorU32( Theme::border() ) );
                ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
            }
            if ( t == RailTab::Developer )
                ImGui::SetCursorPosY( std::max( ImGui::GetCursorPosY(), win_h - size - Layout::px( 8.f ) ) );
            ImGui::PushID( i );
            const ImVec2 p      = ImGui::GetCursorScreenPos();
            const bool   clicked = ImGui::InvisibleButton( "##railbtn", ImVec2( size, size ) );
            const bool   hovered = ImGui::IsItemHovered();
            const bool   active  = props.open && props.tab == t;
            ImGui::PopID();
            if ( active || hovered )
                dl->AddRectFilled( p, ImVec2( p.x + size, p.y + size ),
                                   ImGui::GetColorU32( active ? Theme::accentSoft() : Theme::surface() ), Layout::px( Layout::kRadius ) );
            if ( active )
                dl->AddRectFilled( ImVec2( p.x - Layout::px( 8.f ), p.y + Layout::px( 9.f ) ),
                                   ImVec2( p.x - Layout::px( 5.f ), p.y + size - Layout::px( 9.f ) ),
                                   ImGui::GetColorU32( Theme::accent() ), Layout::px( 2.f ) );
            drawIconCentered( dl, p, ImVec2( p.x + size, p.y + size ), info.icon,
                              ImGui::GetColorU32( active ? Theme::accentBright() : hovered ? Theme::text() : Theme::textDim() ) );
            if ( clicked ) props.show( t );
            if ( hovered ) tooltipRich( info.label );
        }
    }
    ImGui::End();
}

void ShellBars::statusBar( GuiContext& ctx ) {
    ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::PushStyleColor( ImGuiCol_WindowBg, Theme::appBg() );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 16.f ), 0.f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 0.f );
    const bool open = ImGui::BeginViewportSideBar( "##statusbar", vp, ImGuiDir_Down, Layout::px( Layout::kStatusH ), kBarFlags );
    ImGui::PopStyleVar( 2 );
    ImGui::PopStyleColor();
    if ( open ) {
        ScopedUiFont f( UiFont::Small );
        const float  w = ImGui::GetWindowWidth(), h = ImGui::GetWindowHeight();
        const float  y = ( h - ImGui::GetFontSize() ) * 0.5f;
        const ImVec2 win = ImGui::GetWindowPos();
        ImDrawList*  dl  = ImGui::GetWindowDrawList();
        const ImU32  mut = ImGui::GetColorU32( Theme::textDim() ), txt = ImGui::GetColorU32( Theme::text() );
        dl->AddLine( win, ImVec2( win.x + w, win.y ), ImGui::GetColorU32( Theme::border() ) );

        float x = Layout::px( 16.f );
        const auto put = [&]( const std::string& s, ImU32 c ) {
            dl->AddText( ImVec2( win.x + x, win.y + y ), c, s.c_str() );
            x += ImGui::CalcTextSize( s.c_str() ).x + Layout::px( 24.f );
        };
        const RunState state = runState( ctx );
        dl->AddCircleFilled( ImVec2( win.x + x + Layout::px( 4.f ), win.y + h * 0.5f ), Layout::px( 4.5f ),
                             ImGui::GetColorU32( state == RunState::Idle ? Theme::withAlpha( Theme::textDim(), 0.7f ) : runStateColor( state ) ) );
        x += Layout::px( 16.f );
        put( runStateLabel( state ), mut );

        if ( ctx.hasSolver() ) {
            ctx.windows.control.sample( ctx );
            dl->AddText( ImVec2( win.x + x, win.y + y ), mut, "t" );
            x += ImGui::CalcTextSize( "t " ).x;
            const double     t_max = ctx.system().t_max;
            const TimeScale  scale = timeScaleFor( std::max( std::fabs( ctx.frame.simulation_time ), std::fabs( t_max ) ) );
            const std::string cur  = formatTimeIn( ctx.frame.simulation_time, scale, false );
            dl->AddText( ImVec2( win.x + x, win.y + y ), txt, cur.c_str() );
            x += ImGui::CalcTextSize( cur.c_str() ).x;
            put( " / " + formatTimeIn( t_max, scale ), mut );
            const double ms = ctx.windows.control.msPerIteration();
            if ( ms >= 0.0 ) {
                char b[32];
                std::snprintf( b, sizeof( b ), "%.2f ms/it", ms );
                put( b, mut );
            }
            put( "ETA " + durationText( ctx.windows.control.etaSeconds() ), mut );
        } else {
            const auto&       sys  = ctx.system();
            std::string       grid = ctx.setup.staged.count( "--N" ) ? ctx.setup.staged["--N"] : std::string();
            std::replace( grid.begin(), grid.end(), ' ', 'x' );
            put( sys.system_name + "  \xC2\xB7  " + grid + "  \xC2\xB7  " + sys.backend, mut );
        }

        const GuiNotification& n = ctx.notifications.last;
        const std::string msg = n.message.empty() ? ( ctx.hasSolver() ? std::string() : std::string( "Ready. Press Launch to start." ) )
                                                  : ( n.title.empty() ? n.message : n.title + ": " + n.message );
        if ( !msg.empty() ) {
            const char*  icon = n.level == NotificationLevel::Error ? Icon::kWarning
                              : n.level == NotificationLevel::Warning ? Icon::kWarning : Icon::kInfo;
            const std::string full = std::string( icon ) + "  " + msg;
            const float tw = std::min( ImGui::CalcTextSize( full.c_str() ).x, std::max( 0.f, w - x - Layout::px( 32.f ) ) );
            const ImVec4 clip( win.x + x, win.y, win.x + w - Layout::px( 16.f ), win.y + h );
            const ImU32 c = n.level == NotificationLevel::Error ? ImGui::GetColorU32( Theme::danger() )
                          : n.level == NotificationLevel::Warning ? ImGui::GetColorU32( Theme::warning() ) : mut;
            dl->AddText( nullptr, 0.f, ImVec2( win.x + w - Layout::px( 16.f ) - tw, win.y + y ), c, full.c_str(), nullptr, 0.f, &clip );
        }
    }
    ImGui::End();
}

}

#endif
