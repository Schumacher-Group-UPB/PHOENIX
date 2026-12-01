/**
 * @file history_matrix_window.cpp
 * @brief The History Matrix tab container and its Record tab controls.
 */

#ifdef SFML_RENDER

#include "gui/windows/history_matrix_window.hpp"

#include <initializer_list>
#include <optional>
#include <string>
#include "imgui.h"
#include "imspinner.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/layout_widgets.hpp"

namespace PHOENIX::Gui {

void HistoryMatrixWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    beginWindow( ctx, "History Matrix##histmat", &open, 0, WindowSize::Medium );

    tabBar( ctx, "##histtabs", tabs( ctx ), request_browse_ ? 1 : -1 );
    request_browse_ = false;

    endWindow();
}

std::vector<TabPage> HistoryMatrixWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Record", [this]( GuiContext& c ) { renderRecordTab( c ); } },
        { "Browse", [this]( GuiContext& c ) {
            if ( ImGui::IsItemClicked() )
                viewer_.requestRescan();
            viewer_.renderBody( c );
        } },
    };
}

bool HistoryMatrixWindow::renderParameterRow( GuiContext& ctx, const char* key ) {
    const ParameterDescriptor* d = ParameterRegistry::findParameter( key );
    if ( !d || !editableIn( *d, ctx.paramEditContext() ) ) return false;

    auto&             sys = ctx.system();
    const std::string full( d->display_name );
    const size_t      bracket = full.find( " [" );
    const std::string name    = bracket == std::string::npos ? full : full.substr( 0, bracket );
    const std::string unit    = bracket == std::string::npos ? std::string() : full.substr( bracket + 2, full.size() - bracket - 3 );

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( name.c_str() );
    if ( d->tooltip && ImGui::IsItemHovered() ) showTooltipf( "%s", d->tooltip );
    ImGui::TableSetColumnIndex( 1 );
    bool                      invalid = false;
    std::optional<ParamValue> newval  = editParameterValue( *d, sys, invalid );
    ImGui::TableSetColumnIndex( 2 );
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled( "%s", unit.c_str() );
    if ( !newval ) return true;

    if ( ctx.paramEditContext() == ParamEditContext::Setup ) {
        d->set( sys, *newval );
    } else {
        ScopedSolverPause pause( ctx.solver_ctl );
        d->set( sys, *newval );
        ctx.solver_ctl.markParametersDirtyDebounced();
        ctx.timeline_recorder.record( EventCategory::Parameter, d->cli_key, paramValueToString( *newval ), sys.iteration, sys.p.t );
    }
    return true;
}

void HistoryMatrixWindow::renderRecordingState( GuiContext& ctx ) {
    auto& sys = ctx.system();
    if ( !sys.do_output_history_matrix ) {
        ImGui::TextDisabled( "Recording is off. Switch on Output history matrix below to write frames while the run advances." );
        return;
    }
    const bool in_window = sys.p.t >= sys.output_history_start_time &&
                           ( sys.output_history_end_time <= 0.0 || sys.p.t <= sys.output_history_end_time );
    if ( in_window ) {
        spinner_nextdot_ -= 0.07f;
        ImSpinner::SpinnerDots( "##history_spinner", &spinner_nextdot_, Layout::px( 8.f ), Layout::px( 3.f ),
                                ImColor( Theme::success() ), 2.5f, 8 );
        ImGui::SameLine();
        ImGui::TextColored( Theme::success(), "Recording now" );
    } else {
        ImGui::TextColored( Theme::warning(), "Recording is on, waiting for the time window to open." );
    }
    ImGui::TextDisabled( "The write interval is the History channel in the Control window." );
}

void HistoryMatrixWindow::renderRecordTab( GuiContext& ctx ) {
    auto& sys = ctx.system();

    if ( accentButton( ICON_EXPAND "  Browse recorded frames##histbrowse" ) ) {
        request_browse_ = true;
        viewer_.requestRescan();
    }
    attachTooltip( "Open the Browse tab and refresh the frame index" );

    sectionHeader( "Recording" );
    renderRecordingState( ctx );

    const auto section = [&]( const char* id, std::initializer_list<const char*> keys ) {
        if ( !beginDataTable( id, { { "Setting", ImGuiTableColumnFlags_WidthFixed, 220.f }, { "Value" },
                                    { "Unit", ImGuiTableColumnFlags_WidthFixed, 50.f } } ) )
            return;
        for ( const char* key : keys ) (void)renderParameterRow( ctx, key );
        endDataTable();
    };

    section( "##hist_enable", { "--historyMatrix", "--historySubsample" } );

    sectionHeader( "Region" );
    section( "##hist_region", { "--historyStartX", "--historyStartY", "--historyEndX", "--historyEndY" } );
    if ( ghostButton( "Use the full grid##hist" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.history_matrix_start_x = 0;
        sys.history_matrix_start_y = 0;
        sys.history_matrix_end_x   = sys.p.N_c;
        sys.history_matrix_end_y   = sys.p.N_r;
        ctx.solver_ctl.markParametersDirty();
    }
    attachTooltip( "Reset the history-matrix region to the full grid. You can also drag a region on a matrix view (More, Pick region)." );

    sectionHeader( "Time window" );
    section( "##hist_time", { "--historyStartTime", "--historyEndTime" } );
}

}

#endif
