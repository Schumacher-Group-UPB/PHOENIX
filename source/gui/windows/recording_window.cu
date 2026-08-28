#ifdef SFML_RENDER

#include "gui/windows/recording_window.hpp"

#include "imgui.h"
#include "gui/core/gui_context.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void RecordingWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    // See SnapshotsWindow::render for why the first-use geometry is set here.
    ImGui::SetNextWindowSize( ImVec2( 300, 130 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 310, 380 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Recording##rec", &open ) ) {
        endWindow();
        return;
    }

    auto& rec = ctx.timeline_recorder;

    // Arming the recorder only makes sense against a run that can still produce
    // events. Stopping it must stay possible after a Stop, though, or a recorder
    // armed during the run could never be disarmed again — hence the asymmetric
    // guard instead of a flat BeginDisabled( !ctx.hasSolver() ).
    const bool can_toggle = ctx.hasSolver() || rec.recording;

    ImGui::BeginDisabled( !can_toggle );
    if ( rec.recording ) {
        if ( dangerButton( "Stop Recording##rec" ) )
            rec.toggleRecording();
    } else {
        if ( accentButton( "Start Recording##rec" ) )
            rec.toggleRecording();
    }
    ImGui::EndDisabled();
    attachTooltip( "Record parameter edits, envelope applies and snapshots into the change timeline." );

    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if ( rec.recording )
        ImGui::TextColored( ImVec4( 0.90f, 0.30f, 0.30f, 1.f ), "\xe2\x97\x8f recording" ); // ●
    else
        ImGui::TextDisabled( "idle" );

    ImGui::Separator();

    // attached() is always true here (the recorder is bound to the session's
    // SystemParameters::timeline); guarded because the binding is rebindable.
    ImGui::TextUnformatted( "Events" );
    ImGui::SameLine();
    ImGui::Text( "%zu", rec.attached() ? rec.timeline->eventCount() : (size_t)0 );

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
