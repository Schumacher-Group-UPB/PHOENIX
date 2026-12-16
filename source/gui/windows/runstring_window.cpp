/**
 * @file runstring_window.cpp
 * @brief The canonical read-only view of the current configuration as a re-runnable CLI command line.
 */

#ifdef SFML_RENDER

#include "gui/windows/runstring_window.hpp"

#include "imgui.h"
#include "system/system_parameters.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr double kRefreshSeconds = 0.5; ///< Interval at which the shown text is rebuilt from the configuration.

}

void RunstringWindow::refresh( SystemParameters& system ) {
    cache_        = system.toRunstring();
    last_refresh_ = ImGui::GetTime();
}

void RunstringWindow::openStaged() {
    open          = true;
    source_       = 1;
    last_refresh_ = -1.0;
}

void RunstringWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    if ( !beginWindow( ctx, "Runstring##rswin", &open, 0, WindowSize::Medium ) ) {
        endWindow();
        return;
    }

    const bool setup_mode = ctx.paramEditContext() == ParamEditContext::Setup;
    if ( !setup_mode ) {
        const SegmentItem items[] = { { "Running", Theme::accent() }, { "Next launch", Theme::accent() } };
        if ( segmentedSingle( "##rs_source", items, 2, source_ ) ) last_refresh_ = -1.0;
        attachTooltip( "Running: the configuration of this run.\n"
                       "Next launch: the Setup staging, including the startup-only settings (grid, boundaries,\n"
                       "subgrids, JIT flags) that a running solver cannot change." );
    }
    const bool staged_view = setup_mode || source_ == 1;
    if ( last_refresh_ < 0.0 || ImGui::GetTime() - last_refresh_ >= kRefreshSeconds ) {
        ctx.syncAnalysisSpecs();
        if ( staged_view ) {
            ctx.setup.ensureSeeded( ctx.system() );
            cache_        = composeLaunchRunstring( ctx.system(), ctx.setup.staged );
            last_refresh_ = ImGui::GetTime();
        } else {
            refresh( ctx.system() );
        }
    }

    ImGui::TextDisabled( setup_mode ? "Composed from the Setup settings: what Launch runs, unless edited in Setup."
                         : staged_view ? "Composed from the Setup staging: apply it by relaunching with this command line."
                                       : "The running configuration as a command line." );

    if ( ghostButton( "Copy to Clipboard" ) ) ImGui::SetClipboardText( cache_.c_str() );
    attachTooltip( "Copy the runstring to the clipboard." );
    ImGui::SameLine();
    if ( ghostButton( "Save as Config..." ) ) ctx.windows.projects.openSaveConfig( cache_ );
    attachTooltip( "Save the runstring as a config file (relaunch with `--config <file>`)." );

    ImGui::Separator();

    ImGui::BeginChild( "##rstext", ImVec2( 0.f, 0.f ), ImGuiChildFlags_None );
    ImGui::PushTextWrapPos( 0.f );
    ImGui::TextUnformatted( cache_.c_str() );
    ImGui::PopTextWrapPos();
    ImGui::EndChild();

    endWindow();
}

}

#endif
