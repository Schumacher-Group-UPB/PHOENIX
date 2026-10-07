#ifdef SFML_RENDER

#include "gui/windows/history_matrix_window.hpp"

#include <cstring>
#include "imgui.h"
#include "imspinner.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

void renderHistoryLabel( const ParameterDescriptor& d ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( d.display_name );
    if ( d.tooltip && ImGui::IsItemHovered() )
        ImGui::SetTooltip( "%s", d.tooltip );
}

} // namespace

void HistoryMatrixWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys = ctx.system();

    ImGui::SetNextWindowSize( ImVec2( 660, 700 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "History Matrix##histmat", &open );

    // The container window keeps the id "History Matrix##histmat" unchanged
    // (users' imgui.ini dock layouts reference it); the tabs make the content
    // obvious. request_browse_ (set by the Record tab's jump button) is passed
    // as the force index.
    tabBar( ctx, "##histtabs", tabs( ctx ), request_browse_ ? 1 : -1 );
    request_browse_ = false;

    endWindow();
}

std::vector<TabPage> HistoryMatrixWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Record", [this]( GuiContext& c ) { renderRecordTab( c ); } },
        { "Browse", [this]( GuiContext& c ) {
            // Refresh the index whenever the user opens the Browse tab, so a
            // freshly recorded history set appears without hunting for the
            // "Browse recorded frames" button. (request_browse_, set by that
            // button on the Record tab, already triggers a rescan too.)
            if ( ImGui::IsItemClicked() )
                viewer_.requestRescan();
            viewer_.renderBody( c ); // only runs while this tab is visible
        } },
    };
}

void HistoryMatrixWindow::renderRecordTab( GuiContext& ctx ) {
    auto& sys = ctx.system();

    // One-click jump to the browser: switches to the Browse tab and re-scans
    // the output directory so freshly recorded frames show up.
    if ( ghostButton( ICON_EXPAND "  Browse recorded frames##histbrowse" ) ) {
        request_browse_ = true;
        viewer_.requestRescan();
    }
    attachTooltip( "Open the Browse tab and refresh the frame index" );
    ImGui::Separator();

    const ParamEditContext edit_ctx = ctx.paramEditContext();

    // Curated display order: enable toggle, region, subsample, time gate. The
    // write cadence is the `history` output channel, edited in the Control window.
    static const char* kOrder[] = {
        "--historyMatrix",
        "--historyStartX", "--historyStartY", "--historyEndX", "--historyEndY",
        "--historySubsample",
        "--historyStartTime", "--historyEndTime",
    };

    for ( const char* key : kOrder ) {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( key );
        if ( !d ) continue;
        if ( !editableIn( *d, edit_ctx ) ) continue;

        renderHistoryLabel( *d );
        ImGui::SameLine();

        std::optional<ParamValue> newval;
        {
            bool invalid = false;
            newval = editParameterValue( *d, sys, invalid );
            if ( newval ) {
                if ( edit_ctx == ParamEditContext::Setup ) {
                    d->set( sys, *newval );
                } else {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    d->set( sys, *newval );
                    ctx.solver_ctl.markParametersDirtyDebounced();
                    ctx.timeline_recorder.record( EventCategory::Parameter, d->cli_key,
                                                  paramValueToString( *newval ),
                                                  sys.iteration, sys.p.t );
                }
            }
        }

        // Active-history spinner next to the enable toggle: spins while the
        // simulation time is inside the configured output window.
        if ( std::strcmp( key, "--historyMatrix" ) == 0 ) {
            const bool in_window = sys.p.t >= sys.output_history_start_time &&
                                   ( sys.output_history_end_time <= 0.0 || sys.p.t <= sys.output_history_end_time );
            if ( sys.do_output_history_matrix && in_window ) {
                ImGui::SameLine();
                spinner_nextdot_ -= 0.07f;
                ImSpinner::SpinnerDots( "##history_spinner", &spinner_nextdot_, 8.f, 3.f,
                                        ImColor( Theme::success() ), 2.5f, 8 );
                if ( ImGui::IsItemHovered() )
                    ImGui::SetTooltip( "History output active" );
            }
        }

        // After the region end rows: one-click reset to the full grid.
        if ( std::strcmp( key, "--historyEndY" ) == 0 ) {
            if ( ghostButton( "Reset History Matrix Region##hist" ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                sys.history_matrix_start_x = 0;
                sys.history_matrix_start_y = 0;
                sys.history_matrix_end_x   = sys.p.N_c;
                sys.history_matrix_end_y   = sys.p.N_r;
                ctx.solver_ctl.markParametersDirty();
            }
            attachTooltip( "Reset the history-matrix region to the full grid" );
        }
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
