/**
 * @file window_frame.cpp
 * @brief The Begin/End wrapper, its pop-out and dock-back buttons, and the tab bar helper.
 */

#include "gui/core/window_frame.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"

#include "gui/core/bar_fit.hpp"
#include "gui/core/editor_types.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/core/layout_tokens.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Glyph variants of the frame buttons: arrow out of a window, or arrow back into it.
 */
enum class Glyph { PopOut, DockBack };

/**
 * @brief Draws the pop-out or dock-back arrow inside @p r.
 * @param[in,out] dl [ImDrawList*] Draw list the glyph is added to.
 * @param[in] r [const ImRect&] Screen-space rectangle the glyph is fitted into.
 * @param[in] hovered [bool] true to fill the rectangle with the button-hover colour first.
 * @param[in] glyph [Glyph] Which arrow to draw.
 */
void drawGlyph( ImDrawList* dl, const ImRect& r, bool hovered, Glyph glyph ) {
    if ( hovered )
        dl->AddRectFilled( r.Min, r.Max, ImGui::GetColorU32( ImGuiCol_ButtonHovered ), 2.f );

    const ImU32  col = ImGui::GetColorU32( ImGuiCol_Text );
    const float  pad = ImMax( 1.f, r.GetWidth() * 0.22f );
    const ImVec2 a( r.Min.x + pad, r.Min.y + pad );
    const ImVec2 b( r.Max.x - pad, r.Max.y - pad );
    const float  s = b.x - a.x;

    dl->AddRect( ImVec2( a.x, a.y + s * 0.35f ), ImVec2( b.x - s * 0.35f, b.y ), col, 1.f, 0, 1.2f );

    const ImVec2 inner( a.x + s * 0.30f, b.y - s * 0.30f );
    const ImVec2 outer( b.x, a.y );
    const ImVec2 tip  = ( glyph == Glyph::PopOut ) ? outer : inner;
    const ImVec2 tail = ( glyph == Glyph::PopOut ) ? inner : outer;
    const float  dir  = ( glyph == Glyph::PopOut ) ? 1.f : -1.f;

    dl->AddLine( tail, tip, col, 1.4f );
    dl->AddLine( tip, ImVec2( tip.x - dir * s * 0.35f, tip.y ), col, 1.4f );
    dl->AddLine( tip, ImVec2( tip.x, tip.y + dir * s * 0.35f ), col, 1.4f );
}

/**
 * @brief The ImGui layout fields a foreign item submission perturbs.
 * Everything SetCursorScreenPos() and ItemSize()/ItemAdd() touch, so a button can
 * be submitted and the caller's layout restored afterwards — and therefore its
 * scrollbars left alone. Copying the whole ImGuiWindowTempData instead would
 * deep-copy its ImVectors on every window, every frame.
 */
struct LayoutSnapshot {
    ImVec2 cursor_pos, cursor_pos_prev_line, cursor_max_pos, ideal_max_pos; ///< Cursor position, previous-line cursor position, content maximum and ideal maximum.
    ImVec2 curr_line_size, prev_line_size; ///< Current and previous line sizes.
    float  curr_line_baseline, prev_line_baseline; ///< Current and previous line text baseline offsets.
    bool   is_same_line, is_set_pos; ///< Same-line and explicit-position flags.

    /**
     * @brief Captures the layout fields of a window's temp data.
     * @param[in] dc [const ImGuiWindowTempData&] Window temp data to copy the layout fields from.
     */
    explicit LayoutSnapshot( const ImGuiWindowTempData& dc )
        : cursor_pos( dc.CursorPos ), cursor_pos_prev_line( dc.CursorPosPrevLine ),
          cursor_max_pos( dc.CursorMaxPos ), ideal_max_pos( dc.IdealMaxPos ),
          curr_line_size( dc.CurrLineSize ), prev_line_size( dc.PrevLineSize ),
          curr_line_baseline( dc.CurrLineTextBaseOffset ), prev_line_baseline( dc.PrevLineTextBaseOffset ),
          is_same_line( dc.IsSameLine ), is_set_pos( dc.IsSetPos ) {}

    /**
     * @brief Puts the captured layout fields back into the window's temp data.
     * @param[in,out] dc [ImGuiWindowTempData&] Temp data of the window the snapshot was taken from.
     */
    void restore( ImGuiWindowTempData& dc ) const {
        dc.CursorPos               = cursor_pos;
        dc.CursorPosPrevLine       = cursor_pos_prev_line;
        dc.CursorMaxPos            = cursor_max_pos;
        dc.IdealMaxPos             = ideal_max_pos;
        dc.CurrLineSize            = curr_line_size;
        dc.PrevLineSize            = prev_line_size;
        dc.CurrLineTextBaseOffset  = curr_line_baseline;
        dc.PrevLineTextBaseOffset  = prev_line_baseline;
        dc.IsSameLine              = is_same_line;
        dc.IsSetPos                = is_set_pos;
    }
};

/**
 * @brief Submits an icon button inside @p rect, which may lie outside the content region.
 * Needs imgui_internal.h because ImGui has no public API for a title-bar button.
 * The item is pushed with a clip rect so ItemAdd() accepts it, then the window's
 * layout state is restored, leaving the caller's cursor and content extents as
 * they were. Sizes are floored at one pixel because ImGui asserts on a zero-size
 * item and a collapsed window can hand in a degenerate title-bar rect.
 * @param[in] id [const char*] ImGui id string, pushed on the id stack for the button.
 * @param[in] rect [const ImRect&] Screen-space rectangle of the button.
 * @param[in] clip [const ImRect&] Clip rectangle that must contain the button for ImGui to accept the item.
 * @param[in] glyph [Glyph] Which arrow to draw.
 * @param[in] tooltip [const char*] Text shown while the button is hovered.
 * @return [bool] Whether the button was clicked.
 */
bool iconButtonAt( const char* id, const ImRect& rect, const ImRect& clip, Glyph glyph, const char* tooltip ) {
    ImGuiWindow*         w = ImGui::GetCurrentWindow();
    const LayoutSnapshot backup( w->DC );

    ImGui::PushClipRect( clip.Min, clip.Max, false );
    ImGui::SetCursorScreenPos( rect.Min );
    ImGui::PushID( id );
    const ImVec2 bsz = rect.GetSize();
    const bool clicked = ImGui::InvisibleButton(
        "##btn", ImVec2( std::max( 1.f, bsz.x ), std::max( 1.f, bsz.y ) ) );
    const bool hovered = ImGui::IsItemHovered();
    ImGui::PopID();
    drawGlyph( w->DrawList, rect, hovered, glyph );
    ImGui::PopClipRect();

    backup.restore( w->DC );

    if ( hovered )
        showTooltipf( "%s", tooltip );
    return clicked;
}

/**
 * @brief Draws and hit-tests the button on a docked window's tab bar.
 * A docked window has no title bar of its own; submitting an item into another
 * window mid-frame is unsafe, so the glyph is drawn and hit-tested by hand. One
 * button is placed per dock node, owned by the tab currently visible. A bar too
 * narrow to hold it is skipped so it cannot collide with the tab scroll buttons.
 * @param[in,out] w [ImGuiWindow*] Docked window whose tab bar hosts the button.
 * @param[in] size [float] Button edge length in pixels.
 * @param[in] glyph [Glyph] Which arrow to draw.
 * @param[in] tooltip [const char*] Text shown while the button is hovered.
 * @return [bool] Whether the button was clicked.
 */
bool tabBarButton( ImGuiWindow* w, float size, Glyph glyph, const char* tooltip ) {
    ImGuiContext&  g    = *GImGui;
    ImGuiDockNode* node = w->DockNode;
    if ( !node || !node->TabBar || !node->HostWindow )
        return false;
    if ( node->TabBar->VisibleTabId != w->TabId )
        return false;

    const ImRect bar = node->TabBar->BarRect;
    if ( bar.GetWidth() < size * 6.f )
        return false;

    float x = bar.Max.x - size;
    if ( node->HasCloseButton )
        x -= size + g.Style.ItemInnerSpacing.x;

    const ImRect rect( ImVec2( x, bar.Min.y + ImMax( 0.f, ( bar.GetHeight() - size ) * 0.5f ) ),
                       ImVec2( x + size, bar.Min.y + ImMax( 0.f, ( bar.GetHeight() - size ) * 0.5f ) + size ) );

    const bool hovered = g.HoveredWindow == node->HostWindow && !ImGui::IsAnyItemActive() &&
                         ImGui::IsMouseHoveringRect( rect.Min, rect.Max, false );
    drawGlyph( node->HostWindow->DrawList, rect, hovered, glyph );
    if ( hovered ) {
        showTooltipf( "%s", tooltip );
        return ImGui::IsMouseClicked( ImGuiMouseButton_Left );
    }
    return false;
}

/**
 * @brief Draws the pop-out affordance and raises the pop-out request when it is used.
 * @param[in,out] ctx [GuiContext&] GUI context whose pop-out manager receives the request.
 * @param[in] title_id [const char*] ImGui title id of the window to pop out.
 */
void drawPopoutButton( GuiContext& ctx, const char* title_id ) {
    ImGuiWindow*  w = ImGui::GetCurrentWindow();
    ImGuiContext& g = *GImGui;
    const float   size = g.FontSize;

    bool clicked = false;
    if ( w->DockIsActive ) {
        clicked = tabBarButton( w, size, Glyph::PopOut, "Pop out into a separate window" );
    } else {
        const ImRect tb = w->TitleBarRect();
        float        x  = tb.Max.x - g.Style.FramePadding.x - size;
        if ( w->HasCloseButton )
            x -= size + g.Style.ItemInnerSpacing.x;
        const ImVec2 min( x, tb.Min.y + ImMax( 0.f, ( tb.GetHeight() - size ) * 0.5f ) );
        clicked = iconButtonAt( "##phx_popout", ImRect( min, ImVec2( min.x + size, min.y + size ) ), tb,
                                Glyph::PopOut, "Pop out into a separate window" );
    }

    if ( clicked )
        ctx.popouts.requestPopout( title_id, w->Pos, w->Size );
}

/**
 * @brief Draws the dock-back affordance and raises the dock request when it is used.
 * A popped-out window has no title bar, so the button sits in the top-right of its
 * content area and is submitted from endWindow(), after the window's own widgets,
 * so it wins hit-testing where they overlap.
 * @param[in,out] ctx [GuiContext&] GUI context whose pop-out manager receives the request.
 * @param[in] title_id [const char*] ImGui title id of the popped-out window to dock back.
 */
void drawDockBackButton( GuiContext& ctx, const char* title_id ) {
    ImGuiWindow*  w    = ImGui::GetCurrentWindow();
    ImGuiContext& g    = *GImGui;
    const float   size = g.FontSize;
    const float   pad  = g.Style.FramePadding.x;

    const ImVec2 min( w->Pos.x + w->Size.x - size - pad, w->Pos.y + pad );
    if ( iconButtonAt( "##phx_dockback", ImRect( min, ImVec2( min.x + size, min.y + size ) ),
                       ImRect( w->Pos, ImVec2( w->Pos.x + w->Size.x, w->Pos.y + w->Size.y ) ),
                       Glyph::DockBack, "Dock back into the main window" ) )
        ctx.popouts.requestDock( title_id );
}

/**
 * @brief Per-Begin state that the matching endWindow() reads back.
 * A stack rather than a single value because windows can nest — a popped-out
 * window may open plain child windows of its own — and balanced because ImGui
 * requires an End() for every Begin().
 */
struct FrameState {
    GuiContext* ctx      = nullptr; ///< Context passed to beginWindow().
    const char* title_id = nullptr; ///< Title id passed to beginWindow().
    bool        is_popout_host = false; ///< Whether this window fills the viewport as a pop-out host.
    bool        visible        = false; ///< Return value of ImGui::Begin().
    bool        has_header     = false; ///< The uniform editor header was drawn.
    bool        side_open      = false; ///< The settings sidebar is open.
    bool        main_child     = false; ///< The content is wrapped in the main child that sits left of the sidebar.
    float       side_height    = 0.f;   ///< Height of the sidebar region in pixels.
    std::function<void()> sidebar;      ///< Sidebar body supplied by the window.
    struct Section {
        std::string           id;    ///< Section id.
        const char*           icon;  ///< Section icon.
        std::string           title; ///< Section title.
        std::function<void()> body;  ///< Section content.
    };
    std::vector<Section> sections;      ///< Sections added by addSidebarSection() while the body was drawn.
};
std::vector<FrameState> g_frames; ///< Open beginWindow() frames, innermost last.

EditorChrome g_pending_chrome; ///< Chrome registered by setEditorChrome(), consumed by the next beginWindow().

/**
 * @brief Header actions registered by headerAction(), per window id.
 * The header of frame N draws the actions registered during frame N-1 (@c shown) and records their clicks, which
 * the headerAction() calls of frame N read back; the actions registered during frame N become @c shown at endWindow().
 */
struct DeferredActions {
    std::vector<HeaderAction> shown;   ///< Actions drawn by this frame's header.
    std::vector<HeaderAction> pending; ///< Actions registered by this frame's body.
    std::set<std::string>     clicked; ///< Ids of the actions clicked in this frame's header.
};
std::map<std::string, DeferredActions> g_deferred; ///< Deferred header actions keyed by window id.

/**
 * @brief Draws the editor-type switcher popup: a small caption and one icon + name row per editor type.
 * The current type is tinted with the accent; hovered rows get the soft accent fill. Choosing another type
 * queues a replacement of the owning editor in place (same dock node), see requestEditor().
 * @param[in,out] ctx [GuiContext&] GUI context whose editor request queue receives the choice.
 * @param[in] title_id [const char*] ImGui id of the editor owning the popup, the editor that is replaced.
 * @param[in] type [const EditorType&] Type of the editor owning the popup.
 */
void drawTypeMenu( GuiContext& ctx, const char* title_id, const EditorType& type ) {
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 4.f ), Layout::px( 4.f ) ) );
    ImGui::PushStyleVar( ImGuiStyleVar_PopupRounding, Layout::px( 10.f ) );
    ImGui::PushStyleColor( ImGuiCol_Border, Theme::withAlpha( Theme::text(), 0.11f ) );
    const bool open = ImGui::BeginPopup( "##ed_types" );
    ImGui::PopStyleColor();
    ImGui::PopStyleVar( 2 );
    if ( !open ) return;

    ImGui::PushStyleVar( ImGuiStyleVar_ItemSpacing, ImVec2( 0.f, Layout::px( 2.f ) ) );
    ImGui::PushStyleColor( ImGuiCol_HeaderHovered, Theme::accentSoft() );
    ImGui::PushStyleColor( ImGuiCol_HeaderActive, Theme::accentSoft() );

    ImGui::SetCursorPos( ImVec2( ImGui::GetCursorPosX() + Layout::px( 12.f ), ImGui::GetCursorPosY() + Layout::px( 6.f ) ) );
    {
        ScopedUiFont f( UiFont::Tiny );
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
        ImGui::TextUnformatted( "EDITOR TYPE" );
        ImGui::PopStyleColor();
    }
    ImGui::SetCursorPosY( ImGui::GetCursorPosY() + Layout::px( 2.f ) );

    const float row_w = Layout::px( 232.f );
    const float row_h = ImGui::GetFontSize() + Layout::px( 16.f );
    ImDrawList* dl    = ImGui::GetWindowDrawList();
    for ( const EditorType& t : editorTypes() ) {
        ImGui::PushID( static_cast<int>( t.kind ) );
        const bool clicked = ImGui::Selectable( "##type", false, 0, ImVec2( row_w, row_h ) );
        ImGui::PopID();
        const ImVec2 a   = ImGui::GetItemRectMin();
        const bool   cur = t.kind == type.kind;
        const float  ty  = a.y + ( row_h - ImGui::GetFontSize() ) * 0.5f;
        dl->AddText( ImVec2( a.x + Layout::px( 12.f ), ty ), ImGui::GetColorU32( Theme::accentBright() ), t.icon );
        dl->AddText( ImVec2( a.x + Layout::px( 44.f ), ty ),
                     ImGui::GetColorU32( cur ? Theme::accentBright() : Theme::text() ), t.name );
        if ( clicked && !cur ) requestEditor( ctx, t.kind, title_id, true );
    }

    ImGui::PopStyleColor( 2 );
    ImGui::PopStyleVar();
    ImGui::EndPopup();
}

/**
 * @brief Queues the dock-node flags of an editor window for its next Begin().
 * An editor shows no ImGui tab bar (its own header is the only chrome) unless several editors share a
 * dock node; the window-menu and close buttons of the node are always off. The previous frame's node
 * decides, so the tab bar appears one frame after a second editor is docked in.
 * @param[in] title_id [const char*] ImGui id of the editor window.
 */
void setEditorWindowClass( const char* title_id ) {
    const ImGuiWindow* prev   = ImGui::FindWindowByName( title_id );
    const bool         shared = prev && prev->DockNode && prev->DockNode->Windows.Size > 1;
    ImGuiWindowClass   wc;
    wc.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_NoWindowMenuButton | ImGuiDockNodeFlags_NoCloseButton |
                                  ( shared ? 0 : ImGuiDockNodeFlags_NoTabBar );
    ImGui::SetNextWindowClass( &wc );
}

/**
 * @brief Draws the rounded card background and border of a docked editor over the whole window rectangle.
 * Replaces the square window background, which the editor is opened without. Must run right after Begin().
 * @param[in,out] w [ImGuiWindow*] The docked editor window.
 */
void drawEditorCard( ImGuiWindow* w ) {
    const float  r = Layout::px( 10.f );
    const ImVec2 a = w->Pos, b( w->Pos.x + w->Size.x, w->Pos.y + w->Size.y );
    w->DrawList->AddRectFilled( a, b, ImGui::GetColorU32( ImGuiCol_WindowBg ), r );
    w->DrawList->AddRect( ImVec2( a.x + 0.5f, a.y + 0.5f ), ImVec2( b.x - 0.5f, b.y - 0.5f ),
                          ImGui::GetColorU32( Theme::border() ), r );
}

/**
 * @brief Draws the uniform editor header and decides whether the settings sidebar is open.
 * Layout: type chip (opens the type switcher popup) and data slot on the left; the editor's header
 * actions, settings gear, split (new editor of the type), pop-out (dock back when hosted) and close on the right; a hairline underneath.
 * A header that is too narrow drops parts in the order of fitEditorHeader(): the action labels, the type name, the
 * data slot (which wraps into rows below) and last every button but the gear, which move into a "More" menu. The
 * data items are measured as they are drawn, so a change of their width takes effect one frame later. The menu names
 * an action by its label, or by its tooltip up to the first colon. It opens at the mouse, where ImGui keeps it on screen.
 * While the editor is docked, the
 * free header area drags the editor's dock node: moving it undocks it and shows the docking targets.
 * Dragging the type chip instead carries the editor as a kEditorDragPayload that the top bar's workbench tabs and
 * "+" button accept; a drag does not open the switcher. Result panels are not draggable: they hold the retained data
 * of one run, which a workbench layout does not store, so dragging their chip only explains that they stay. Split and the switcher only queue requests, because they
 * add or close editors while this window is still rendering.
 * @param[in,out] ctx [GuiContext&] GUI context.
 * @param[in] title_id [const char*] ImGui id of the window.
 * @param[in,out] p_open [bool*] Open flag closed by the close button, or nullptr.
 * @param[in] hosted [bool] true when the window fills a pop-out OS window.
 * @param[in] type [const EditorType&] Type of the editor.
 * @param[in] chrome [const EditorChrome&] Data slot, header actions and sidebar default.
 * @return [bool] Whether the settings sidebar is open.
 */
bool drawEditorHeader( GuiContext& ctx, const char* title_id, bool* p_open, bool hosted, const EditorType& type,
                       const EditorChrome& chrome ) {
    ImGuiStorage*  st    = ImGui::GetStateStorage();
    const ImGuiID  key   = ImGui::GetID( "##ed_side_open" );
    bool           sidebar_open = st->GetInt( key, chrome.sidebar_default_open ? 1 : 0 ) != 0;

    const float h  = Layout::px( 52.f );
    const float y0 = ImGui::GetCursorPosY();
    const float fh = Layout::fieldH();

    ImGuiWindow* win = ImGui::GetCurrentWindow();
    if ( win->DockIsActive && win->DockNode && !hosted ) {
        const ImVec2 start = ImGui::GetCursorPos();
        ImGui::SetNextItemAllowOverlap();
        ImGui::InvisibleButton( "##ed_drag", ImVec2( std::max( 1.f, ImGui::GetContentRegionAvail().x ), h ) );
        if ( ImGui::IsItemActive() && ImGui::IsMouseDragging( ImGuiMouseButton_Left ) )
            ImGui::StartMouseMovingWindowOrNode( win, win->DockNode, true );
        ImGui::SetCursorPos( start );
    }
    ImGui::SetCursorPosY( y0 + ( h - fh ) * 0.5f );

    const float sp         = ImGui::GetStyle().ItemSpacing.x;
    const float action_gap = Layout::px( 8.f );
    const int   n          = ( p_open && !hosted ) ? 4 : 3;
    const auto  labelWidth = []( const std::string& s ) { return ImGui::CalcTextSize( s.c_str() ).x + 2.f * ImGui::GetStyle().FramePadding.x; };
    const auto  actionText = []( const HeaderAction& a ) { return std::string( a.icon ) + "  " + a.label; };
    const auto  dataKey    = []( size_t i ) { return ImGui::GetID( ( "##ed_data_w" + std::to_string( i ) ).c_str() ); };

    DeferredActions&          deferred = g_deferred[title_id];
    std::vector<HeaderAction> actions  = chrome.actions;
    actions.insert( actions.end(), deferred.shown.begin(), deferred.shown.end() );

    const std::string  chip_full = std::string( type.icon ) + "  " + type.name + "  " + Icon::kChevronDown;
    const std::string  chip_icon = std::string( type.icon ) + "  " + Icon::kChevronDown;
    EditorHeaderWidths widths;
    {
        ScopedUiFont f( UiFont::Bold );
        widths.chip      = labelWidth( chip_full );
        widths.chip_icon = labelWidth( chip_icon );
    }
    for ( size_t i = 0; i < chrome.data.size(); ++i ) widths.data += st->GetFloat( dataKey( i ) ) + ( i > 0 ? sp : 0.f );
    for ( size_t i = 0; i < actions.size(); ++i ) {
        const float after = i + 1 < actions.size() ? sp : action_gap;
        widths.actions += ( actions[i].label.empty() ? fh : labelWidth( actionText( actions[i] ) ) ) + after;
        widths.action_icons += fh + after;
    }
    widths.buttons = n * fh + ( n - 1 ) * sp;
    widths.menu    = 2.f * fh + sp;
    widths.gap     = sp;

    const float           row_x0 = ImGui::GetCursorPosX();
    const float           row_x1 = ImGui::GetWindowContentRegionMax().x;
    const EditorHeaderFit fit    = fitEditorHeader( widths, row_x1 - row_x0 );

    {
        ScopedUiFont      f( UiFont::Bold );
        const bool        clicked = ImGui::Button( ( ( fit.chip_name ? chip_full : chip_icon ) + "###ed_type" ).c_str() );
        const ImVec2      moved   = ImGui::GetMouseDragDelta( ImGuiMouseButton_Left, 0.f );
        const bool        dragged = moved.x * moved.x + moved.y * moved.y > Layout::px( 4.f ) * Layout::px( 4.f );
        if ( ( clicked && !dragged ) || ctx.open_type_menu ) ImGui::OpenPopup( "##ed_types" );
        ctx.open_type_menu = false;
        const auto& views       = ctx.panels.panels;
        const bool  result_view = std::any_of( views.begin(), views.end(), [&]( const MatrixPanel& v ) { return v.is_result && v.title == title_id; } );
        if ( result_view ) {
            if ( dragged && ImGui::IsItemActive() ) {
                beginTooltipFrame();
                ImGui::TextDisabled( "Result panels belong to this run and stay in this workbench" );
                endTooltipFrame();
            }
        } else if ( !hosted && ImGui::BeginDragDropSource( ImGuiDragDropFlags_SourceNoPreviewTooltip ) ) {
            ImGui::SetDragDropPayload( kEditorDragPayload, title_id, std::strlen( title_id ) + 1 );
            beginTooltipFrame();
            ImGui::Text( "%s  %s", type.icon, type.name );
            ImGui::TextDisabled( "Drop on a workbench tab or +" );
            endTooltipFrame();
            ImGui::EndDragDropSource();
        }
        if ( !fit.chip_name && ImGui::IsItemHovered() && !ImGui::IsItemActive() ) tooltipRich( type.name );
    }
    ImGui::SetNextWindowPos( ImVec2( ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y + Layout::px( 4.f ) ) );
    drawTypeMenu( ctx, title_id, type );
    const auto drawData = [&]( size_t i ) {
        ImGui::BeginGroup();
        chrome.data[i]();
        ImGui::EndGroup();
        st->SetFloat( dataKey( i ), ImGui::GetItemRectSize().x );
    };
    if ( fit.data_inline )
        for ( size_t i = 0; i < chrome.data.size(); ++i ) {
            ImGui::SameLine();
            drawData( i );
        }
    ImGui::SameLine();
    ImGui::SetCursorPosX( std::max( ImGui::GetCursorPosX(), row_x1 - editorHeaderRightWidth( widths, fit ) ) );

    const ImVec2 win_pos   = ImGui::GetWindowPos();
    const ImVec2 win_size  = ImGui::GetWindowSize();
    const auto   runAction = [&]( const HeaderAction& a ) {
        if ( a.on_click ) a.on_click();
        deferred.clicked.insert( a.id );
    };
    const auto split  = [&] { requestEditor( ctx, type.kind, title_id, false ); };
    const auto popout = [&] {
        if ( hosted ) ctx.popouts.requestDock( title_id );
        else          ctx.popouts.requestPopout( title_id, win_pos, win_size );
    };
    const char* split_text  = "New editor of this type";
    const char* popout_text = hosted ? "Dock back into the main window" : "Pop out into a separate window";

    if ( !fit.menu && !actions.empty() ) {
        for ( const HeaderAction& a : actions ) {
            const bool labelled = fit.action_labels && !a.label.empty();
            ImGui::BeginDisabled( a.disabled );
            const bool clicked = labelled ? buttonSecondary( ( actionText( a ) + "##" + a.id ).c_str() )
                                          : buttonIcon( a.id.c_str(), a.icon, nullptr, a.active );
            ImGui::EndDisabled();
            if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) ) {
                if ( !a.label.empty() )        tooltipRich( a.label.c_str(), a.tooltip.empty() ? nullptr : a.tooltip.c_str() );
                else if ( !a.tooltip.empty() ) tooltipRich( a.tooltip.c_str() );
            }
            if ( clicked ) runAction( a );
            ImGui::SameLine();
        }
        ImGui::SetCursorPosX( ImGui::GetCursorPosX() + action_gap - sp );
    }
    if ( buttonIcon( "##ed_gear", Icon::kSettings, "Editor settings", sidebar_open ) ) {
        sidebar_open = !sidebar_open;
        st->SetInt( key, sidebar_open ? 1 : 0 );
    }
    ImGui::SameLine();
    if ( fit.menu ) {
        if ( buttonIcon( "##ed_more", Icon::kMore, "More", false, true ) ) ImGui::OpenPopup( "##ed_more_menu" );
        std::function<void()> chosen;
        if ( ImGui::BeginPopup( "##ed_more_menu" ) ) {
            for ( const HeaderAction& a : actions ) {
                const std::string text = !a.label.empty() ? a.label : !a.tooltip.empty() ? a.tooltip.substr( 0, a.tooltip.find( ':' ) ) : a.id;
                if ( ImGui::MenuItem( ( text + "##" + a.id ).c_str(), nullptr, a.active, !a.disabled ) ) chosen = [&] { runAction( a ); };
                if ( !a.tooltip.empty() && a.tooltip != text && ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                    tooltipRich( text.c_str(), a.tooltip.c_str() );
            }
            if ( !actions.empty() ) ImGui::Separator();
            if ( ImGui::MenuItem( split_text ) ) chosen = split;
            if ( ImGui::MenuItem( popout_text ) ) chosen = popout;
            if ( n == 4 && ImGui::MenuItem( "Close" ) ) chosen = [&] { *p_open = false; };
            ImGui::EndPopup();
        }
        if ( chosen ) chosen();
    } else {
        if ( buttonIcon( "##ed_split", Icon::kLayout, split_text, false, true ) ) split();
        ImGui::SameLine();
        if ( buttonIcon( "##ed_popout", Icon::kPopOut, popout_text, false, true ) ) popout();
        if ( n == 4 ) {
            ImGui::SameLine();
            if ( buttonIcon( "##ed_close", Icon::kClose, "Close", false, true ) ) *p_open = false;
        }
    }

    float header_h = h;
    if ( !fit.data_inline ) {
        const float row_h = fh + Layout::px( 8.f );
        float       x     = row_x0;
        for ( size_t i = 0; i < chrome.data.size(); ++i ) {
            const float w = st->GetFloat( dataKey( i ) );
            if ( i == 0 || x + w > row_x1 ) {
                x = row_x0;
                header_h += row_h;
            }
            ImGui::SetCursorPos( ImVec2( x, y0 + header_h - row_h ) );
            drawData( i );
            x += ImGui::GetItemRectSize().x + sp;
        }
    }

    ImGui::SetCursorPos( ImVec2( row_x0, y0 + header_h ) );
    const ImVec2 wp = ImGui::GetWindowPos();
    const float  ly = ImGui::GetCursorScreenPos().y;
    ImGui::GetWindowDrawList()->AddLine( ImVec2( wp.x, ly ), ImVec2( wp.x + ImGui::GetWindowWidth(), ly ),
                                         ImGui::GetColorU32( Theme::border() ) );
    return sidebar_open;
}

/**
 * @brief First-use and minimum size of a window class, in design pixels (unscaled).
 */
struct SizeClass {
    ImVec2 initial; ///< Size on first use.
    ImVec2 minimum; ///< Smallest size the window can be resized to.
};

/**
 * @brief The size table behind WindowSize.
 * @param[in] size [WindowSize] Window class.
 * @return [SizeClass] Design-pixel sizes of the class.
 */
SizeClass sizeClass( WindowSize size ) {
    switch ( size ) {
        case WindowSize::Small:  return { ImVec2( 440.f, 600.f ), ImVec2( 340.f, 240.f ) };
        case WindowSize::Medium: return { ImVec2( 720.f, 520.f ), ImVec2( 480.f, 320.f ) };
        case WindowSize::Large:  return { ImVec2( 900.f, 700.f ), ImVec2( 640.f, 420.f ) };
    }
    return { ImVec2( 720.f, 520.f ), ImVec2( 480.f, 320.f ) };
}

}

bool beginWindow( GuiContext& ctx, const char* title_id, bool* p_open, ImGuiWindowFlags flags, WindowSize size ) {
    const bool is_popout_host =
        ctx.current_popout != nullptr && ctx.current_popout->window_id == title_id;
    const EditorType* type = editorTypeOf( title_id );
    EditorChrome      chrome = std::move( g_pending_chrome );
    g_pending_chrome         = EditorChrome{};

    bool visible;
    if ( is_popout_host ) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos( vp->WorkPos );
        ImGui::SetNextWindowSize( vp->WorkSize );
        flags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking |
                 ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoSavedSettings;
        visible = ImGui::Begin( title_id, nullptr, flags );
    } else {
        const SizeClass sc = sizeClass( size );
        if ( type ) {
            setEditorWindowClass( title_id );
            const ImGuiWindow* prev = ImGui::FindWindowByName( title_id );
            if ( prev && prev->DockIsActive ) flags |= ImGuiWindowFlags_NoBackground;
        }
        ImGui::SetNextWindowSize( ImVec2( Layout::px( sc.initial.x ), Layout::px( sc.initial.y ) ), ImGuiCond_FirstUseEver );
        ImGui::SetNextWindowSizeConstraints( ImVec2( Layout::px( sc.minimum.x ), Layout::px( sc.minimum.y ) ),
                                             ImVec2( FLT_MAX, FLT_MAX ) );
        visible = ImGui::Begin( title_id, p_open, flags );
        if ( visible && type && ImGui::GetCurrentWindow()->DockIsActive ) drawEditorCard( ImGui::GetCurrentWindow() );
        if ( visible && !ctx.current_popout && !type )
            drawPopoutButton( ctx, title_id );
    }

    FrameState f{ &ctx, title_id, is_popout_host, visible };
    if ( visible && type ) {
        f.has_header = true;
        f.side_open  = drawEditorHeader( ctx, title_id, p_open, is_popout_host, *type, chrome );
        f.sidebar    = std::move( chrome.sidebar );
        if ( f.side_open && !ctx.capturing ) {
            ImGuiStorage* st = ImGui::GetStateStorage();
            const float   sw = Layout::px( st->GetFloat( ImGui::GetID( "##ed_side_w" ), Layout::kSidebarW ) );
            const ImVec2  avail = ImGui::GetContentRegionAvail();
            f.side_height = avail.y;
            f.main_child  = true;
            ImGui::BeginChild( "##ed_main", ImVec2( std::max( Layout::px( 120.f ), avail.x - sw - Layout::px( 6.f ) ), avail.y ),
                               ImGuiChildFlags_None );
        }
    }
    g_frames.push_back( std::move( f ) );
    return visible;
}

bool headerAction( const char* id, const char* icon, const char* label, const char* tooltip, bool active ) {
    const char* text = label ? label : "";
    if ( !editorSidebarActive() ) {
        const std::string shown = std::string( text ) + "##" + id;
        return toolbarButton( icon, shown.c_str(), tooltip, ToolbarSide::Left, active );
    }
    DeferredActions& d = g_deferred[g_frames.back().title_id];
    HeaderAction     a;
    a.id       = id;
    a.icon     = icon;
    a.label    = text;
    a.tooltip  = tooltip ? tooltip : "";
    a.active   = active;
    a.disabled = ( ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled ) != 0;
    const bool enabled = !a.disabled;
    d.pending.push_back( std::move( a ) );
    return enabled && d.clicked.erase( id ) > 0;
}

bool editorSidebarActive() { return !g_frames.empty() && g_frames.back().has_header; }

void addSidebarSection( const std::string& id, const char* icon, const std::string& title, std::function<void()> body ) {
    if ( !editorSidebarActive() ) return;
    g_frames.back().sections.push_back( { id, icon, title, std::move( body ) } );
}

void endWindow() {
    const FrameState f = std::move( g_frames.back() );
    g_frames.pop_back();
    if ( f.has_header ) {
        DeferredActions& d = g_deferred[f.title_id];
        d.shown            = std::move( d.pending );
        d.pending.clear();
        d.clicked.clear();
    }

    if ( f.visible && f.has_header && f.side_open ) {
        ImGuiStorage* st    = ImGui::GetStateStorage();
        const ImGuiID wkey  = ImGui::GetID( "##ed_side_w" );
        float         wd    = st->GetFloat( wkey, Layout::kSidebarW );
        const float   split = Layout::px( 6.f );
        const auto    body  = [&]() {
            if ( f.sidebar ) f.sidebar();
            for ( const auto& s : f.sections ) {
                if ( sectionBegin( s.id.c_str(), s.icon, s.title.c_str() ) ) s.body();
                sectionEnd();
            }
            if ( !f.sidebar && f.sections.empty() )
                callout( CalloutKind::Info, "This editor has no settings." );
        };
        if ( f.main_child ) {
            ImGui::EndChild();
            ImGui::SameLine( 0.f, 0.f );
            ImGui::InvisibleButton( "##ed_split", ImVec2( split, std::max( 1.f, f.side_height ) ) );
            const ImVec2 a = ImGui::GetItemRectMin(), b = ImGui::GetItemRectMax();
            const bool   hot = ImGui::IsItemHovered() || ImGui::IsItemActive();
            if ( hot ) ImGui::SetMouseCursor( ImGuiMouseCursor_ResizeEW );
            if ( ImGui::IsItemActive() )
                st->SetFloat( wkey, std::clamp( wd - ImGui::GetIO().MouseDelta.x / Layout::px( 1.f ), 220.f, 640.f ) );
            ImGui::GetWindowDrawList()->AddLine( ImVec2( a.x + split * 0.5f, a.y ), ImVec2( a.x + split * 0.5f, b.y ),
                                                 ImGui::GetColorU32( hot ? Theme::accent() : Theme::border() ) );
            ImGui::SameLine( 0.f, 0.f );
            ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 8.f ), Layout::px( 8.f ) ) );
            ImGui::BeginChild( "##ed_side", ImVec2( Layout::px( wd ), f.side_height ), ImGuiChildFlags_AlwaysUseWindowPadding );
            ImGui::PopStyleVar();
            body();
            ImGui::EndChild();
        } else {
            ImGui::Separator();
            body();
        }
    }

    if ( f.is_popout_host && f.visible && !f.has_header )
        drawDockBackButton( *f.ctx, f.title_id );

    ImGui::End();
}

void setEditorChrome( EditorChrome chrome ) { g_pending_chrome = std::move( chrome ); }

void headerPopoutButton( GuiContext& ctx, const char* title_id ) {
    const bool hosted = ctx.current_popout != nullptr && ctx.current_popout->window_id == title_id;
    if ( buttonIcon( "##hdr_popout", Icon::kPopOut, hosted ? "Dock back into the main window" : "Pop out into a separate window", false, true ) ) {
        if ( hosted ) ctx.popouts.requestDock( title_id );
        else          ctx.popouts.requestPopout( title_id, ImGui::GetWindowPos(), ImGui::GetWindowSize() );
    }
}

void tabBar( GuiContext& ctx, const char* id, const std::vector<TabPage>& pages, int force ) {
    if ( ctx.screenshot_force_tab >= 0 )
        force = ctx.screenshot_force_tab;

    if ( !ImGui::BeginTabBar( id, ImGuiTabBarFlags_Reorderable ) )
        return;
    for ( int i = 0; i < (int)pages.size(); i++ ) {
        const ImGuiTabItemFlags flags = ( i == force ) ? ImGuiTabItemFlags_SetSelected : 0;
        if ( ImGui::BeginTabItem( pages[i].label.c_str(), nullptr, flags ) ) {
            pages[i].render( ctx );
            ImGui::EndTabItem();
        }
    }
    ImGui::EndTabBar();
}

}

#endif
