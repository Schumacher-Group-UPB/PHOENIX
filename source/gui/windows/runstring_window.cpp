/**
 * @file runstring_window.cpp
 * @brief Reads back the current system state as a re-runnable CLI command line.
 */

#ifdef SFML_RENDER

#include "gui/windows/runstring_window.hpp"

#include "imgui.h"
#include "system/system_parameters.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"

namespace PHOENIX::Gui {

void RunstringWindow::refresh( SystemParameters& system ) {
    cache_ = system.toRunstring();
    buf_.assign( cache_.begin(), cache_.end() );
    buf_.push_back( '\0' );
}

void RunstringWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 720, 420 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Runstring##rswin", &open ) ) {
        endWindow();
        return;
    }

    ctx.syncAnalysisSpecs();
    if ( buf_.empty() )
        refresh( ctx.system() );

    if ( ghostButton( "Refresh" ) )
        refresh( ctx.system() );
    ImGui::SameLine();
    if ( ghostButton( "Copy to Clipboard" ) )
        ImGui::SetClipboardText( cache_.c_str() );

    ImGui::Separator();

    ImVec2 avail = ImGui::GetContentRegionAvail();
    ImGui::InputTextMultiline( "##rstext",
                               buf_.data(),
                               buf_.size(),
                               ImVec2( -1.0f, avail.y ),
                               ImGuiInputTextFlags_ReadOnly );

    endWindow();
}

}

#endif
