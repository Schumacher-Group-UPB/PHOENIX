/**
 * @file developer_widgets_tab.cpp
 * @brief Developer "Widgets" tab: the gallery of every widget-kit element in every state.
 */

#ifdef SFML_RENDER

#include "gui/windows/developer_window.hpp"

#include <cstdlib>
#include <string>

#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/layout_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Demo values the gallery widgets edit; static so edits survive between frames.
 */
struct GalleryState {
    double      num = 0.0768931, px = 512.0, py = 512.0, typed = 3e-6;
    int         count = 4, seg = 1, drop = 0, list_sel = 0, mode = 0;
    bool        link = true, on = true, off = false, tab_sw = true;
};

/**
 * @brief Parses a plain number with an optional "e" or "x10^" free form, standing in for SystemParameters::parseQuantityIn in the gallery.
 * @param[in] text [const std::string&] Typed text.
 * @param[in,out] value [double&] Receives the parsed value on success.
 * @return [bool] true when the text parsed.
 */
bool galleryParse( const std::string& text, double& value ) {
    char* end = nullptr;
    const double v = std::strtod( text.c_str(), &end );
    if ( end == text.c_str() ) return false;
    value = v;
    return true;
}

}

void DeveloperWindow::renderWidgetsTab( GuiContext& ctx ) {
    (void)ctx;
    static GalleryState g;

    if ( sectionBegin( "##g_buttons", Icon::kTools, "Buttons" ) ) {
        buttonPrimary( ( std::string( Icon::kPlay ) + "  Primary" ).c_str() );
        ImGui::SameLine();
        buttonSecondary( "Secondary" );
        ImGui::SameLine();
        buttonDanger( ( std::string( Icon::kStop ) + "  Danger" ).c_str() );
        ImGui::SameLine();
        buttonGhost( "Ghost" );
        ImGui::SameLine();
        (void)buttonIcon( "##g_i1", Icon::kSettings, "Icon button" );
        ImGui::SameLine();
        (void)buttonIcon( "##g_i2", Icon::kSettings, "Icon button, active", true );
        ImGui::SameLine();
        (void)buttonIcon( "##g_i3", Icon::kClose, "Icon button, ghost", false, true );
        {
            ScopedDisabled lock( true );
            buttonPrimary( "Primary disabled" );
            ImGui::SameLine();
            buttonSecondary( "Secondary disabled" );
        }
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    }
    sectionEnd();

    if ( sectionBegin( "##g_rows", Icon::kList, "Property rows: all states" ) ) {
        propertyRow( "Normal", { "ps", RowState::Normal, "A row with a description." }, [&]( float w ) { return numberField( "##n", g.num, w ); } );
        propertyRow( "Staged", { "ps", RowState::Staged }, [&]( float w ) { return numberField( "##s", g.num, w ); } );
        propertyRow( "Locked", { "ps", RowState::Locked, "Launch-only value." }, [&]( float w ) { return numberField( "##l", g.num, w ); } );
        propertyRow( "Disabled", { "eV", RowState::Disabled, "Splitting between polarisations.", "Needs system gptetm. Switch the system in System." },
                     [&]( float w ) { return numberField( "##d", g.num, w ); } );
        propertyRow( "Integer", { "pts" }, [&]( float w ) { return intField( "##i", g.count, w, 1, 4096 ); } );
        NumberOpts typed;
        typed.parse = galleryParse;
        propertyRow( "Typed value", { "eV\xC2\xB7\xC2\xB5m\xC2\xB2" }, [&]( float w ) { return numberField( "##t", g.typed, w, typed ); } );
        propertyRow( "Pair", { "pts" }, [&]( float w ) { return pairField( "##p", g.px, g.py, g.link, w ); } );
        propertyRow( "Segmented", {}, [&]( float w ) {
            static const char* o[] = { "Static", "Linear", "Orbit" };
            return choice( "##seg", o, 3, g.seg, w );
        } );
        propertyRow( "Dropdown", {}, [&]( float w ) {
            static const char* o[] = { "periodic", "zero", "absorbing", "mirror" };
            return choice( "##drop", o, 4, g.drop, w );
        } );
        propertyRow( "Switch on", {}, [&]( float ) { return switchControl( "##on", g.on ); } );
        propertyRow( "Switch off", {}, [&]( float ) { return switchControl( "##off", g.off ); } );
        propertyRow( "Spanning", { nullptr, RowState::Normal, nullptr, nullptr, true }, [&]( float w ) {
            ImGui::SetNextItemWidth( w );
            float v = (float)g.num * 100.f;
            return ImGui::SliderFloat( "##sl", &v, 0.f, 100.f, "" );
        } );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    }
    sectionEnd();

    if ( sectionBegin( "##g_sub", Icon::kLayout, "Sections", { true, "badge" } ) ) {
        if ( subSectionBegin( "##g_sub1", Icon::kShape, "Flat sub-section" ) ) {
            propertyRow( "Inside", {}, [&]( float w ) { return numberField( "##in", g.num, w ); } );
            subSectionEnd();
        }
        if ( subSectionBegin( "##g_sub2", Icon::kPlacement, "Closed by default", false ) ) subSectionEnd();
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    }
    sectionEnd();
    if ( sectionBegin( "##g_grey", Icon::kPolarisation, "Greyed section", { true, nullptr, "Needs system gptetm.", true } ) ) {
        propertyRow( "Inside", { nullptr, RowState::Disabled, nullptr, "Needs system gptetm." }, [&]( float w ) { return numberField( "##gi", g.num, w ); } );
    }
    sectionEnd();

    if ( sectionBegin( "##g_list", Icon::kList, "List and empty state" ) ) {
        listBegin( "##g_l" );
        if ( listRow( "a", { Icon::kPump, "Pump", "2 components \xC2\xB7 gauss", "2", g.list_sel == 0 } ) ) g.list_sel = 0;
        if ( listRow( "b", { Icon::kPotential, "Potential", "box", nullptr, g.list_sel == 1 } ) ) g.list_sel = 1;
        if ( listRow( "c", { Icon::kNoise, "Initial state", "random", nullptr, g.list_sel == 2 } ) ) g.list_sel = 2;
        listEnd();
        (void)listButtons();
        (void)emptyState( Icon::kSpectrum, "Plot the FFT of a tracked point or cut.", "Pick a signal", "Example action" );
    }
    sectionEnd();

    if ( sectionBegin( "##g_call", Icon::kInfo, "Callouts and tooltips" ) ) {
        callout( CalloutKind::Info, "Information callout with a sentence that may wrap over more than one line when the column is narrow." );
        callout( CalloutKind::Warning, "Pump amplitude is 0 on channel \xCE\xA8\xE2\x88\x92. That channel will stay empty." );
        callout( CalloutKind::Success, "Configuration is valid." );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
        buttonSecondary( "Hover: rich tooltip" );
        if ( ImGui::IsItemHovered() ) tooltipRich( "Rich tooltip", "A description in the muted colour.", "Why disabled and how to enable it." );
        ImGui::SameLine();
        {
            ScopedDisabled lock( true );
            buttonSecondary( "Disabled item" );
        }
        if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
            tooltipRich( "Disabled item", "Disabled items still explain themselves.", "Launch a run to enable it." );
        ImGui::SameLine();
        tagPill( "tag" );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
    }
    sectionEnd();
}

}

#endif
