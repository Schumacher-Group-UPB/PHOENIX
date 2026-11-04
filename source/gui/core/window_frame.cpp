#include "gui/core/window_frame.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <vector>

#include "imgui.h"
#include "imgui_internal.h" // title bar / dock node geometry: ImGui exposes no
                            // public API for adding a title-bar button.

#include "gui/core/gui_context.hpp"
#include "gui/core/popout_manager.hpp"

namespace PHOENIX::Gui {

namespace {

enum class Glyph { PopOut, DockBack };

// A box with an arrow leaving it (pop out) or entering it (dock back).
void drawGlyph( ImDrawList* dl, const ImRect& r, bool hovered, Glyph glyph ) {
    if ( hovered )
        dl->AddRectFilled( r.Min, r.Max, ImGui::GetColorU32( ImGuiCol_ButtonHovered ), 2.f );

    const ImU32  col = ImGui::GetColorU32( ImGuiCol_Text );
    const float  pad = ImMax( 1.f, r.GetWidth() * 0.22f );
    const ImVec2 a( r.Min.x + pad, r.Min.y + pad );
    const ImVec2 b( r.Max.x - pad, r.Max.y - pad );
    const float  s = b.x - a.x;

    // Box occupying the lower-left, arrow along the diagonal to the top-right.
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

// Everything SetCursorScreenPos + ItemSize/ItemAdd touch. Copying the whole
// ImGuiWindowTempData would deep-copy its ImVectors on every window, every
// frame; this restores exactly the layout fields instead.
struct LayoutSnapshot {
    ImVec2 cursor_pos, cursor_pos_prev_line, cursor_max_pos, ideal_max_pos;
    ImVec2 curr_line_size, prev_line_size;
    float  curr_line_baseline, prev_line_baseline;
    bool   is_same_line, is_set_pos;

    explicit LayoutSnapshot( const ImGuiWindowTempData& dc )
        : cursor_pos( dc.CursorPos ), cursor_pos_prev_line( dc.CursorPosPrevLine ),
          cursor_max_pos( dc.CursorMaxPos ), ideal_max_pos( dc.IdealMaxPos ),
          curr_line_size( dc.CurrLineSize ), prev_line_size( dc.PrevLineSize ),
          curr_line_baseline( dc.CurrLineTextBaseOffset ), prev_line_baseline( dc.PrevLineTextBaseOffset ),
          is_same_line( dc.IsSameLine ), is_set_pos( dc.IsSetPos ) {}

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

// Submits a real ImGui item inside `rect`, which may lie outside the window's
// content region (the title bar). The window's layout state is restored
// afterwards so the caller's cursor, line metrics and content extents — and
// therefore its scrollbars — are untouched.
bool iconButtonAt( const char* id, const ImRect& rect, const ImRect& clip, Glyph glyph, const char* tooltip ) {
    ImGuiWindow*         w = ImGui::GetCurrentWindow();
    const LayoutSnapshot backup( w->DC );

    ImGui::PushClipRect( clip.Min, clip.Max, false ); // also sets w->ClipRect, so ItemAdd passes
    ImGui::SetCursorScreenPos( rect.Min );
    ImGui::PushID( id );
    // ImGui asserts on a zero-size item; a collapsed/hidden window can hand in a
    // degenerate title-bar rect.
    const ImVec2 bsz = rect.GetSize();
    const bool clicked = ImGui::InvisibleButton(
        "##btn", ImVec2( std::max( 1.f, bsz.x ), std::max( 1.f, bsz.y ) ) );
    const bool hovered = ImGui::IsItemHovered();
    ImGui::PopID();
    drawGlyph( w->DrawList, rect, hovered, glyph );
    ImGui::PopClipRect();

    backup.restore( w->DC );

    if ( hovered )
        ImGui::SetTooltip( "%s", tooltip );
    return clicked;
}

// The docked case has no title bar — the window is represented by a tab in the
// dock node's host window. Submitting an item into another window mid-frame is
// not safe, so the button is drawn and hit-tested manually.
bool tabBarButton( ImGuiWindow* w, float size, Glyph glyph, const char* tooltip ) {
    ImGuiContext&  g    = *GImGui;
    ImGuiDockNode* node = w->DockNode;
    if ( !node || !node->TabBar || !node->HostWindow )
        return false;
    // One button per dock node, owned by the tab currently on screen.
    if ( node->TabBar->VisibleTabId != w->TabId )
        return false;

    const ImRect bar = node->TabBar->BarRect;
    if ( bar.GetWidth() < size * 6.f )
        return false; // too narrow: would collide with the tab scroll buttons

    float x = bar.Max.x - size;
    if ( node->HasCloseButton )
        x -= size + g.Style.ItemInnerSpacing.x;

    const ImRect rect( ImVec2( x, bar.Min.y + ImMax( 0.f, ( bar.GetHeight() - size ) * 0.5f ) ),
                       ImVec2( x + size, bar.Min.y + ImMax( 0.f, ( bar.GetHeight() - size ) * 0.5f ) + size ) );

    const bool hovered = g.HoveredWindow == node->HostWindow && !ImGui::IsAnyItemActive() &&
                         ImGui::IsMouseHoveringRect( rect.Min, rect.Max, false );
    drawGlyph( node->HostWindow->DrawList, rect, hovered, glyph );
    if ( hovered ) {
        ImGui::SetTooltip( "%s", tooltip );
        return ImGui::IsMouseClicked( ImGuiMouseButton_Left );
    }
    return false;
}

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

void drawDockBackButton( GuiContext& ctx, const char* title_id ) {
    ImGuiWindow*  w    = ImGui::GetCurrentWindow();
    ImGuiContext& g    = *GImGui;
    const float   size = g.FontSize;
    const float   pad  = g.Style.FramePadding.x;

    // The popped-out window has no title bar, so the button sits in the top
    // right of the content area. Submitted from endWindow(), i.e. after the
    // window's own widgets, so it wins hit-testing where they overlap.
    const ImVec2 min( w->Pos.x + w->Size.x - size - pad, w->Pos.y + pad );
    if ( iconButtonAt( "##phx_dockback", ImRect( min, ImVec2( min.x + size, min.y + size ) ),
                       ImRect( w->Pos, ImVec2( w->Pos.x + w->Size.x, w->Pos.y + w->Size.y ) ),
                       Glyph::DockBack, "Dock back into the main window" ) )
        ctx.popouts.requestDock( title_id );
}

// Per-Begin state consumed by the matching endWindow(). A vector because
// windows can nest (a popped-out window may open plain child windows of its
// own); balanced because ImGui requires End() for every Begin().
struct FrameState {
    GuiContext* ctx      = nullptr;
    const char* title_id = nullptr;
    bool        is_popout_host = false;
    bool        visible        = false;
};
std::vector<FrameState> g_frames;

} // namespace

bool beginWindow( GuiContext& ctx, const char* title_id, bool* p_open, ImGuiWindowFlags flags ) {
    const bool is_popout_host =
        ctx.current_popout != nullptr && ctx.current_popout->window_id == title_id;

    bool visible;
    if ( is_popout_host ) {
        // Fill the popout's OS window. p_open is ignored: the OS window's close
        // button is the close, and it docks back rather than hiding the window.
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos( vp->WorkPos );
        ImGui::SetNextWindowSize( vp->WorkSize );
        flags |= ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove |
                 ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoDocking |
                 ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoSavedSettings;
        visible = ImGui::Begin( title_id, nullptr, flags );
    } else {
        visible = ImGui::Begin( title_id, p_open, flags );
        // No popout-from-popout: windows nested inside a popout stay plain.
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
    // The offscreen screenshot capture forces one tab at a time; it wins over any
    // programmatic jump so each tab is rendered in isolation.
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

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
