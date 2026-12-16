/**
 * @file preferences_window.cpp
 * @brief The Preferences window: UI scale and other per-user GUI settings.
 */

#ifdef SFML_RENDER

#include "gui/windows/preferences_window.hpp"

#include <cstdio>
#include <iterator>

#include "imgui.h"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/phoenix_theme.hpp"
#include "gui/core/ui_scale.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr double kScalePresets[] = { 1.0, 1.25, 1.5, 2.0 }; ///< Factors of the preset buttons.

}

void PreferencesWindow::render( GuiContext& ctx ) {
    if ( !open ) return;
    beginWindow( ctx, "Preferences##prefs", &open, 0, WindowSize::Small );

    UiScaleState&        s     = ctx.ui_scale;
    const UiScaleSetting shown = s.pending.value_or( s.setting );
    const double         now   = effectiveUiScale( shown, s.auto_scale );

    if ( sectionBegin( "##prefs_interface", Icon::kMonitor, "Interface" ) ) {
        char auto_text[48];
        std::snprintf( auto_text, sizeof( auto_text ), "Display: %.0f %%", s.auto_scale * 100.0 );
        propertyRow( "Auto scale", { nullptr, RowState::Normal,
                                     "Follow the display: the monitor DPI on Windows; GDK_SCALE, QT_SCALE_FACTOR or "
                                     "the desktop height elsewhere." },
                     [&]( float ) {
                         bool automatic = shown.automatic;
                         if ( switchControl( "##ui_auto", automatic ) )
                             s.pending = UiScaleSetting{ automatic, now };
                         ImGui::SameLine();
                         ImGui::AlignTextToFramePadding();
                         ImGui::TextDisabled( "%s", auto_text );
                         return false;
                     } );

        if ( !ImGui::IsAnyItemActive() && !edit_dirty_ ) edit_scale_ = now;
        NumberOpts opts;
        opts.min = kUiScaleMin;
        opts.max = kUiScaleMax;
        opts.fmt = "%.2f";
        propertyRow( "UI scale", { "\xC3\x97", RowState::Normal,
                                   "Scale factor of fonts and layout sizes (0.5 to 3). Editing it turns Auto off." },
                     [&]( float w ) {
                         if ( numberField( "##ui_scale", edit_scale_, w, opts ) ) edit_dirty_ = true;
                         if ( dragCancelled() || ImGui::IsKeyPressed( ImGuiKey_Escape, false ) ) edit_dirty_ = false;
                         return false;
                     } );
        if ( edit_dirty_ && !ImGui::IsAnyItemActive() ) {
            s.pending   = UiScaleSetting{ false, clampUiScale( edit_scale_ ) };
            edit_dirty_ = false;
        }

        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
        const float  gap = Layout::px( 6.f );
        const float  n   = (float)std::size( kScalePresets );
        const ImVec2 size( ( ImGui::GetContentRegionAvail().x - gap * ( n - 1.f ) ) / n, Layout::fieldH() );
        for ( size_t i = 0; i < std::size( kScalePresets ); ++i ) {
            const double v = kScalePresets[i];
            char         label[24];
            std::snprintf( label, sizeof( label ), "%.0f %%##preset%zu", v * 100.0, i );
            if ( i > 0 ) ImGui::SameLine( 0.f, gap );
            const bool active  = !shown.automatic && shown.value == v;
            const bool clicked = active ? buttonPrimary( label, size ) : buttonSecondary( label, size );
            if ( clicked ) s.pending = UiScaleSetting{ false, v };
        }

        ImGui::Dummy( ImVec2( 0.f, Layout::px( 6.f ) ) );
        if ( s.cli_explicit )
            callout( CalloutKind::Info, "--ui-scale was given on the command line, so it set the scale at startup. A "
                                        "change made here applies now and is saved for later launches." );
        else
            ImGui::TextDisabled( "Saved in imgui.ini in the working directory." );
    }
    sectionEnd();

    endWindow();
}

}

#endif
