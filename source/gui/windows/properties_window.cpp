/**
 * @file properties_window.cpp
 * @brief The Properties window: filter field, tab title and the section cards of the active rail tab.
 */

#ifdef SFML_RENDER

#include "gui/windows/properties_window.hpp"

#include <algorithm>
#include <cstring>

#include "imgui.h"
#include "imgui_internal.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/workbench.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

std::vector<TabPage> PropertiesWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    std::vector<TabPage> pages;
    for ( int i = 0; i < kRailTabCount; ++i ) {
        const RailTab t = static_cast<RailTab>( i );
        pages.push_back( { railTabInfo( t ).label, [this, t]( GuiContext& c ) { renderTab( c, t ); } } );
    }
    return pages;
}

void PropertiesWindow::render( GuiContext& ctx ) {
    if ( !open ) return;
    if ( ctx.goto_setup_project_tab ) {
        ctx.goto_setup_project_tab = false;
        tab                        = RailTab::Data;
    }
    ctx.windows.setup.prepare( ctx );

    ImGui::PushStyleColor( ImGuiCol_WindowBg, Theme::appBg() );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 12.f ), Layout::px( 12.f ) ) );
    ImGuiWindowClass wc;
    wc.DockNodeFlagsOverrideSet = ImGuiDockNodeFlags_AutoHideTabBar | ImGuiDockNodeFlags_NoWindowMenuButton | ImGuiDockNodeFlags_NoCloseButton;
    ImGui::SetNextWindowClass( &wc );
    const bool visible = beginWindow( ctx, kPropertiesWindowId, &open, ImGuiWindowFlags_NoTitleBar, WindowSize::Medium );
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();

    if ( visible ) {
        const int forced = ctx.screenshot_force_tab;

        renderStagedBar( ctx );

        const float bw = Layout::fieldH();
        ImGui::SetNextItemWidth( std::max( 1.f, ImGui::GetContentRegionAvail().x - bw - ImGui::GetStyle().ItemSpacing.x ) );
        const std::string hint = std::string( Icon::kSearch ) + "   Filter by name, CLI key or section";
        const bool filter_edited = ImGui::InputTextWithHint( "##props_filter", hint.c_str(), filter_, sizeof( filter_ ) );
        if ( filter_edited && filter_[0] && forced < 0 && !tabMatches( ctx, tab ) )
            for ( int i = 0; i < kRailTabCount; ++i )
                if ( tabMatches( ctx, static_cast<RailTab>( i ) ) ) {
                    tab = static_cast<RailTab>( i );
                    break;
                }
        ImGui::SameLine();
        headerPopoutButton( ctx, kPropertiesWindowId );

        const RailTab      t    = forced >= 0 ? static_cast<RailTab>( std::clamp( forced, 0, kRailTabCount - 1 ) ) : tab;
        const RailTabInfo& info = railTabInfo( t );

        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
        {
            ScopedUiFont f( UiFont::Title );
            ImGui::PushStyleColor( ImGuiCol_Text, Theme::accent() );
            ImGui::TextUnformatted( info.icon );
            ImGui::PopStyleColor();
            ImGui::SameLine( 0.f, Layout::px( 12.f ) );
            ImGui::TextUnformatted( info.label );
        }
        if ( ctx.hasSolver() ) {
            ScopedUiFont f( UiFont::Small );
            const std::string hint2 = std::string( Icon::kLock ) + "  launch-only fields locked";
            const float       w     = ImGui::CalcTextSize( hint2.c_str() ).x;
            ImGui::SameLine( ImGui::GetWindowContentRegionMax().x - w );
            ImGui::PushStyleColor( ImGuiCol_Text, Theme::textDim() );
            ImGui::TextUnformatted( hint2.c_str() );
            ImGui::PopStyleColor();
        }
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 2.f ) ) );

        const bool scroll = !ctx.capturing;
        if ( scroll ) {
            ImGui::PushStyleColor( ImGuiCol_ChildBg, ImVec4( 0, 0, 0, 0 ) );
            ImGui::BeginChild( "##props_scroll", ImVec2( 0.f, 0.f ), ImGuiChildFlags_None );
            ImGui::PopStyleColor();
        }
        renderTab( ctx, t );
        if ( scroll ) ImGui::EndChild();
    }
    endWindow();
}

void PropertiesWindow::renderTab( GuiContext& ctx, RailTab t ) {
    switch ( t ) {
        case RailTab::Sources:   renderSources( ctx ); break;
        case RailTab::Analysis:  renderAnalysis( ctx ); break;
        case RailTab::Data:      renderData( ctx ); break;
        case RailTab::Developer:
        renderDeveloper( ctx );
        break;
        default:
            if ( const SpecTab* spec = propertySpecFor( t ) ) renderSpecTab( ctx, *spec );
            break;
    }
}

void PropertiesWindow::renderSources( GuiContext& ctx ) {
    ctx.env_editors.renderSources( ctx );
}

}

#endif
