#ifdef SFML_RENDER

#include "source/gui/sfml/windows/runstring_window.hpp"

#include "imgui.h"
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"

namespace PHOENIX::Gui {

void RunstringWindow::refresh( Solver& solver ) {
    cache_ = solver.system.toRunstring();
    buf_.assign( cache_.begin(), cache_.end() );
    buf_.push_back( '\0' );
}

void RunstringWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 720, 420 ), ImGuiCond_FirstUseEver );
    if ( !ImGui::Begin( "Runstring##rswin", &open ) ) {
        ImGui::End();
        return;
    }

    if ( ImGui::Button( "Refresh" ) )
        refresh( ctx.solver );
    ImGui::SameLine();
    if ( ImGui::Button( "Copy to Clipboard" ) )
        ImGui::SetClipboardText( cache_.c_str() );

    ImGui::Separator();

    ImVec2 avail = ImGui::GetContentRegionAvail();
    if ( buf_.empty() ) {
        // Populate on first open if not yet done
        refresh( ctx.solver );
    }
    ImGui::InputTextMultiline( "##rstext",
                               buf_.data(),
                               buf_.size(),
                               ImVec2( -1.0f, avail.y ),
                               ImGuiInputTextFlags_ReadOnly );

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
