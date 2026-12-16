/**
 * @file layout_widgets.cpp
 * @brief Section headers, empty states, the compact toolbar, data tables and status banners.
 */

#ifdef SFML_RENDER

#include "gui/widgets/layout_widgets.hpp"

#include <algorithm>
#include <string>

#include "imgui_internal.h"

#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Layout state of the toolbar row currently being built.
 */
struct ToolbarRow {
    float left_x    = 0.f;   ///< Window-local x of the row's left edge.
    float right_x   = 0.f;   ///< Window-local x where the next Right item must end.
    float row_y     = 0.f;   ///< Window-local y of the row.
    float right_edge = 0.f;  ///< Window-local x of the row's right edge.
    bool  has_left  = false; ///< Whether a Left item was already placed (the next one continues the line).
    bool  has_right = false; ///< Whether a Right item was already placed on the current row.
};

ToolbarRow g_row; ///< The toolbar row under construction; toolbars do not nest.

/**
 * @brief Places the cursor for the next toolbar item of width @p w on the requested side.
 * The first Right item that would overlap the last Left item starts a second row, so no item is drawn over another.
 * @param[in] w [float] Width of the item in pixels.
 * @param[in] side [ToolbarSide] Left or right end of the row.
 */
void placeToolbarItem( float w, ToolbarSide side ) {
    if ( side == ToolbarSide::Left ) {
        if ( g_row.has_left ) ImGui::SameLine();
        g_row.has_left = true;
        return;
    }
    float x = g_row.right_x - w;
    if ( g_row.has_left && !g_row.has_right ) {
        const float left_end = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x + ImGui::GetScrollX();
        if ( x < left_end + ImGui::GetStyle().ItemSpacing.x ) {
            g_row.row_y += ImGui::GetFrameHeightWithSpacing();
            g_row.right_x = g_row.right_edge;
            x             = g_row.right_x - w;
        }
    }
    x = std::max( g_row.left_x, x );
    g_row.has_right = true;
    ImGui::SetCursorPos( ImVec2( x, g_row.row_y ) );
    g_row.right_x = x - ImGui::GetStyle().ItemSpacing.x;
}

/**
 * @brief Width of a toolbar button showing @p icon and @p label.
 * @param[in] icon [const char*] ICON_* glyph.
 * @param[in] label [const char*] Label text without an id suffix.
 * @return [float] Width in pixels.
 */
float toolbarButtonWidth( const char* icon, const char* label ) {
    return ImGui::CalcTextSize( icon ).x + ImGui::CalcTextSize( "  " ).x + ImGui::CalcTextSize( label ).x +
           2.f * ImGui::GetStyle().FramePadding.x;
}

/**
 * @brief Draws a toolbar button and reports the click.
 * @param[in] icon [const char*] ICON_* glyph.
 * @param[in] label [const char*] Label, optionally with an id suffix.
 * @param[in] active [bool] Highlight the button.
 * @param[in] side [ToolbarSide] Row end the button sits at.
 * @return [bool] True when clicked.
 */
bool drawToolbarButton( const char* icon, const char* label, bool active, ToolbarSide side ) {
    const std::string shown = stripImGuiId( label );
    placeToolbarItem( toolbarButtonWidth( icon, shown.c_str() ), side );
    const std::string text = std::string( icon ) + "  " + label;
    if ( active ) {
        ImGui::PushStyleColor( ImGuiCol_Button, Theme::withAlpha( Theme::accent(), 0.35f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, Theme::withAlpha( Theme::accent(), 0.50f ) );
    }
    const bool clicked = ghostButton( text.c_str() );
    if ( active ) ImGui::PopStyleColor( 2 );
    return clicked;
}

}

void sectionHeader( const char* label ) {
    Layout::gap( Layout::Space::Sm );
    ImGui::SeparatorText( label );
}

bool emptyState( const char* icon, const char* message, const char* action_label, const char* action_tooltip ) {
    Layout::gap( Layout::Space::Md );
    const float  avail = ImGui::GetContentRegionAvail().x;
    const float  tile  = Layout::px( 72.f );
    const float  wrap  = std::min( avail, Layout::px( 380.f ) );
    const float  left  = ImGui::GetCursorPosX();
    ImDrawList*  dl    = ImGui::GetWindowDrawList();
    const ImVec2 t0( ImGui::GetCursorScreenPos().x + ( avail - tile ) * 0.5f, ImGui::GetCursorScreenPos().y );
    dl->AddRectFilled( t0, ImVec2( t0.x + tile, t0.y + tile ), ImGui::GetColorU32( Theme::cardBg() ), Layout::px( 20.f ) );
    const float  isz = Layout::px( 28.f );
    const ImVec2 is  = ImGui::GetFont()->CalcTextSizeA( isz, FLT_MAX, 0.f, icon );
    dl->AddText( ImGui::GetFont(), isz, ImVec2( t0.x + ( tile - is.x ) * 0.5f, t0.y + ( tile - is.y ) * 0.5f ),
                 ImGui::GetColorU32( Theme::accent() ), icon );
    ImGui::Dummy( ImVec2( avail, tile ) );

    ImGui::SetCursorPosX( left + ( avail - wrap ) * 0.5f );
    ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
    ImGui::PushTextWrapPos( ImGui::GetCursorPosX() + wrap );
    ImGui::TextUnformatted( message );
    ImGui::PopTextWrapPos();
    ImGui::PopStyleColor();
    bool clicked = false;
    if ( action_label ) {
        Layout::gap( Layout::Space::Md );
        const float bw = ImGui::CalcTextSize( stripImGuiId( action_label ).c_str() ).x + 2.f * ImGui::GetStyle().FramePadding.x;
        ImGui::SetCursorPosX( left + ( avail - bw ) * 0.5f );
        clicked = accentButton( action_label );
        if ( action_tooltip ) attachTooltip( "%s", action_tooltip );
    }
    return clicked;
}

void windowToolbarBegin() {
    g_row         = ToolbarRow{};
    g_row.left_x  = ImGui::GetCursorPosX();
    g_row.right_x = g_row.left_x + ImGui::GetContentRegionAvail().x;
    g_row.right_edge = g_row.right_x;
    g_row.row_y   = ImGui::GetCursorPosY();
}

bool toolbarButton( const char* icon, const char* label, const char* tooltip, ToolbarSide side, bool active ) {
    const bool clicked = drawToolbarButton( icon, label, active, side );
    if ( tooltip ) attachTooltip( "%s", tooltip );
    return clicked;
}

void toolbarPopover( const char* name, const char* icon, const char* label, const std::function<void()>& body,
                     ToolbarSide side, const char* tooltip ) {
    if ( editorSidebarActive() ) {
        addSidebarSection( std::string( "##sb_" ) + name, icon, stripImGuiId( label ), body );
        return;
    }
    ImGui::PushID( name );
    const char*  popup_id = "##toolbar_popover";
    const bool   is_open  = ImGui::IsPopupOpen( popup_id );
    const bool   clicked  = drawToolbarButton( icon, label, is_open, side );
    const ImVec2 anchor( ImGui::GetItemRectMin().x, ImGui::GetItemRectMax().y );
    if ( tooltip && !is_open ) attachTooltip( "%s", tooltip );
    if ( clicked ) {
        ImGui::SetNextWindowPos( anchor );
        ImGui::OpenPopup( popup_id );
    }
    if ( ImGui::BeginPopup( popup_id ) ) {
        ImGui::TextDisabled( "%s", stripImGuiId( label ).c_str() );
        ImGui::Separator();
        body();
        ImGui::EndPopup();
    }
    ImGui::PopID();
}

void toolbarLabel( const char* text, ToolbarSide side ) {
    placeToolbarItem( ImGui::CalcTextSize( text ).x, side );
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled( "%s", text );
}

void windowToolbarEnd() {
    if ( editorSidebarActive() && !g_row.has_left && !g_row.has_right ) return;
    ImGui::SetCursorPos( ImVec2( g_row.left_x, g_row.row_y + ImGui::GetFrameHeight() ) );
    ImGui::Dummy( ImVec2( 0.f, 0.f ) );
    Layout::gap( Layout::Space::Sm );
    ImGui::Separator();
}

bool beginDataTable( const char* id, std::initializer_list<TableColumn> columns, ImGuiTableFlags extra_flags,
                     const ImVec2& size ) {
    const ImGuiTableFlags flags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | extra_flags;
    ImGui::PushStyleVar( ImGuiStyleVar_CellPadding, ImVec2( ImGui::GetStyle().CellPadding.x, Layout::tableCellPadY() ) );
    if ( !ImGui::BeginTable( id, (int)columns.size(), flags, size ) ) {
        ImGui::PopStyleVar();
        return false;
    }
    if ( extra_flags & ImGuiTableFlags_ScrollY ) ImGui::TableSetupScrollFreeze( 0, 1 );
    for ( const TableColumn& c : columns ) {
        const bool fixed = ( c.flags & ImGuiTableColumnFlags_WidthFixed ) != 0;
        ImGui::TableSetupColumn( c.label, c.flags, fixed ? Layout::px( c.width ) : c.width );
    }
    ImGui::TableHeadersRow();
    return true;
}

void endDataTable() {
    ImGui::EndTable();
    ImGui::PopStyleVar();
}

bool statusBanner( BannerLevel level, const char* title, const char* message, const char* action_label ) {
    const ImVec4 tint = level == BannerLevel::Error ? Theme::danger()
                      : level == BannerLevel::Warning ? Theme::warning() : Theme::accent();
    const char* icon = level == BannerLevel::Info ? ICON_CIRCLE_INFO : ICON_TRIANGLE_EXCLAMATION;

    ImGuiViewport* vp  = ImGui::GetMainViewport();
    const ImVec2   pad( Layout::px( 14.f ), Layout::px( 8.f ) );
    const float    wrap_w   = std::max( 1.f, vp->WorkSize.x - 2.f * pad.x );
    const float    msg_h    = ImGui::CalcTextSize( message, nullptr, false, wrap_w ).y;
    const float    height   = 2.f * pad.y + ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.y + msg_h;

    ImGui::PushStyleVar( ImGuiStyleVar_WindowBorderSize, 1.5f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, pad );
    ImGui::PushStyleColor( ImGuiCol_Border, tint );
    ImGui::PushStyleColor( ImGuiCol_WindowBg, Theme::mix( Theme::windowBg(), tint, 0.16f ) );

    bool clicked = false;
    if ( ImGui::BeginViewportSideBar( "##status_banner", vp, ImGuiDir_Up, height,
                                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoSavedSettings |
                                          ImGuiWindowFlags_NoFocusOnAppearing ) ) {
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored( tint, "%s  %s", icon, title );
        if ( action_label ) {
            ImGui::SameLine();
            clicked = ghostButton( action_label );
        }
        ImGui::PushTextWrapPos( ImGui::GetCursorPosX() + wrap_w );
        ImGui::TextUnformatted( message );
        ImGui::PopTextWrapPos();
    }
    ImGui::End();
    ImGui::PopStyleColor( 2 );
    ImGui::PopStyleVar( 2 );
    return clicked;
}
}

#endif
