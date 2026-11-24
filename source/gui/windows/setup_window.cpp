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
    ImGui::SetNextWindowSize( ImVec2( 460, 640 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Setup##setup", nullptr );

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

    tabBar( ctx, "##setup_tabs", tabs( ctx ), force_tab );

    endWindow();
}

std::vector<TabPage> SetupWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Configure", [this]( GuiContext& c ) { renderConfigureTab( c ); } },
        { "Project", [this]( GuiContext& c ) { renderProjectTab( c ); } },
    };
}

void SetupWindow::renderConfigureTab( GuiContext& ctx ) {
    sectionHeader( "System" );
    renderSystemSection( ctx );

    sectionHeader( "Workspace" );
    renderWorkspaceSection( ctx );

    sectionHeader( "Grid & allocation" );
    renderGridSection( ctx );

    sectionHeader( "Initial state" );
    renderInitialStateSection( ctx );

    sectionHeader( "Output" );
    renderOutputSection( ctx );

    sectionHeader( "Hardware, solver & launch shape" );
    renderDeviceSection( ctx );
    stagedSolverSection( ctx );

    sectionHeader( "Launch" );
    renderLaunchSection( ctx );
}

}

#endif
