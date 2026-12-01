/**
 * @file window_frame.cpp
 * @brief The Begin/End wrapper, its pop-out and dock-back buttons, and the tab bar helper.
 */

#include "gui/core/window_frame.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/popout_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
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
};
std::vector<FrameState> g_frames; ///< Open beginWindow() frames, innermost last.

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
        ImGui::SetNextWindowSize( ImVec2( Layout::px( sc.initial.x ), Layout::px( sc.initial.y ) ), ImGuiCond_FirstUseEver );
        ImGui::SetNextWindowSizeConstraints( ImVec2( Layout::px( sc.minimum.x ), Layout::px( sc.minimum.y ) ),
                                             ImVec2( FLT_MAX, FLT_MAX ) );
        visible = ImGui::Begin( title_id, p_open, flags );
        if ( visible && !ctx.current_popout )
            drawPopoutButton( ctx, title_id );
    }

    g_frames.push_back( { &ctx, title_id, is_popout_host, visible } );
    return visible;
}

void endWindow() {
    const FrameState f = g_frames.back();
    g_frames.pop_back();

    if ( f.is_popout_host && f.visible )
        drawDockBackButton( *f.ctx, f.title_id );

    ImGui::End();
}

void tabBar( GuiContext& ctx, const char* id, const std::vector<TabPage>& pages, int force ) {
    if ( ctx.screenshot_force_tab >= 0 )
        force = ctx.screenshot_force_tab;

    if ( !ImGui::BeginTabBar( id ) )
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
