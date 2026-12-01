/**
 * @file setup_window.cpp
 * @brief The Setup window frame, its tab bar and the Configure tab layout.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include "imgui.h"

#include "session/simulation_session.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Gui::setup_form;

void SetupWindow::setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings ) {
    report_ok_       = ok;
    report_errors_   = std::move( errors );
    report_warnings_ = std::move( warnings );
    have_report_     = true;
}

void SetupWindow::render( GuiContext& ctx ) {
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Setup##setup", nullptr, 0, WindowSize::Small );

    auto& sys = ctx.system();
    ctx.setup.ensureSeeded( sys );

    const bool want_project    = ctx.goto_setup_project_tab;
    ctx.goto_setup_project_tab = false;
    int force_tab              = -1;
    if ( want_project )                                          force_tab = 1;
    else if ( !tabs_initialized_ && ctx.screenshot_force_tab < 0 ) force_tab = 0;
    if ( ctx.screenshot_force_tab < 0 ) tabs_initialized_ = true;

    if ( ctx.session && ctx.session->state() == SimulationSession::State::Finished ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::success() );
        ImGui::TextWrapped( "The previous run finished. Its panels, plots and tracked series are kept as "
                            "results; launching again replaces them." );
        ImGui::PopStyleColor();
        ImGui::Separator();
    }

    refreshRunstring( ctx );
    renderLaunchBar( ctx );

    if ( !ctx.capturing ) ImGui::BeginChild( "##setup_body", ImVec2( 0, 0 ), ImGuiChildFlags_None );
    tabBar( ctx, "##setup_tabs", tabs( ctx ), force_tab );
    if ( !ctx.capturing ) ImGui::EndChild();

    endWindow();
}

std::vector<TabPage> SetupWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Configure", [this]( GuiContext& c ) { renderConfigureTab( c ); } },
        { "Project", [this]( GuiContext& c ) { renderProjectTab( c ); } },
    };
}

bool SetupWindow::beginSection( Section section, const char* id, const char* label ) {
    bool& open = section_open_[static_cast<std::size_t>( section )];
    open       = collapsibleSection( id, label, open ).open;
    return open;
}

void SetupWindow::renderConfigureTab( GuiContext& ctx ) {
    ImGui::Dummy( ImVec2( 0.f, ImGui::GetStyle().ItemSpacing.y ) );

    if ( beginSection( Section::System, "setup_sec_system", "System & workspace" ) ) {
        renderSystemSection( ctx );
        renderWorkspaceSection( ctx );
    }
    if ( beginSection( Section::Grid, "setup_sec_grid", "Grid" ) ) renderGridSection( ctx );
    if ( beginSection( Section::Initial, "setup_sec_initial", "Initial state & envelopes" ) )
        renderInitialStateSection( ctx );
    if ( beginSection( Section::Solver, "setup_sec_solver", "Time & solver" ) ) {
        renderTimeRows( ctx );
        stagedSolverSection( ctx );
    }
    if ( beginSection( Section::Output, "setup_sec_output", "Output & processing" ) ) renderOutputSection( ctx );
    if ( beginSection( Section::Hardware, "setup_sec_hardware", "Hardware" ) ) {
        renderDeviceSection( ctx );
        stagedLaunchShapeSection( ctx );
    }
    if ( beginSection( Section::Runstring, "setup_sec_runstring", "Runstring" ) )
        renderRunstringSection( ctx );
}

}

#endif
