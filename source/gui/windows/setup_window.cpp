/**
 * @file setup_window.cpp
 * @brief Staged-launch content of the Properties window: the dispatch of its custom rows.
 */

#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"
#include "gui/windows/detail/setup_form.hpp"

#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/widgets/controls.hpp"
#include "session/simulation_session.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Gui::setup_form;

void SetupWindow::setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings ) {
    report_ok_       = ok;
    report_errors_   = std::move( errors );
    report_warnings_ = std::move( warnings );
    have_report_     = true;
}

void SetupWindow::prepare( GuiContext& ctx ) {
    if ( ctx.mode != AppMode::Setup ) return;
    ctx.setup.ensureSeeded( ctx.system() );
    refreshRunstring( ctx );
}

void SetupWindow::requestLaunch( GuiContext& ctx ) {
    prepare( ctx );
    ctx.pending_launch = effective_runstring_;
    have_report_       = false;
}

void SetupWindow::renderCustom( GuiContext& ctx, CustomRow row, int arg ) {
    switch ( row ) {
        case CustomRow::SystemCards:   renderSystemCards( ctx ); break;
        case CustomRow::Workspace:     renderWorkspace( ctx ); break;
        case CustomRow::GridPoints:
        case CustomRow::GridSpacing:
        case CustomRow::GridSize:      renderGridRow( ctx, row ); break;
        case CustomRow::Boundary:      renderBoundary( ctx ); break;
        case CustomRow::Zones:         renderZones( ctx ); break;
        case CustomRow::ZoneSubsteps:
            if ( const int steps = stagedZoneSubsteps( ctx ) )
                valueRow( "Substeps per base step", std::to_string( steps ),
                          nullptr, "Steps the finest refinement level takes per base step (4^L for the finest staged level x2^L)." );
            break;
        case CustomRow::InitRandom:    renderInitRandom( ctx, arg ); break;
        case CustomRow::EnvelopeHint:
            callout( CalloutKind::Info,
                     "Envelopes (initial states, pumps, potentials) are `--envelope` clauses: edit them in the Runstring "
                     "(Run tab), or open the envelope editor after launching with Start paused." );
            break;
        case CustomRow::SolverScheme:  stagedSolverSection( ctx ); break;
        case CustomRow::LaunchShape:   stagedLaunchShapeSection( ctx ); break;
        case CustomRow::OutputFiles:   renderOutputFiles( ctx ); break;
        case CustomRow::Backend:       renderBackend( ctx ); break;
        case CustomRow::Device:        renderDevice( ctx ); break;
        case CustomRow::LaunchBar:     renderLaunchBar( ctx ); break;
        case CustomRow::StartPaused:
            propertyRow( "Start paused",
                         { nullptr, launchOnlyState( ctx ),
                           "Create the solver and stop before the first step, so pumps, envelopes and views can be set up "
                           "against a real grid before time advances." },
                         [&]( float ) { return switchControl( "##setup_startpaused", ctx.setup.start_paused ); } );
            break;
        case CustomRow::RunFinished:
            if ( ctx.session && ctx.session->state() == SimulationSession::State::Finished )
                callout( CalloutKind::Success, "The previous run finished. Its panels, plots and tracked series are kept as results; launching again replaces them." );
            break;
        case CustomRow::GridReset:
            propertyRow( "Reset", { nullptr, launchOnlyState( ctx ), "Discard the staged grid edits and read the points, size and boundary back from the loaded configuration.", nullptr, true },
                         [&]( float ) {
                             if ( buttonSecondary( ( std::string( Icon::kDiscard ) + "  Reset grid fields" ).c_str() ) ) ctx.setup.seedFrom( ctx.system() );
                             return false;
                         } );
            break;
        case CustomRow::LaunchPreview: renderLaunchPreview(); break;
        case CustomRow::Runstring:     renderRunstring( ctx ); break;
        default: break;
    }
}

void SetupWindow::renderProjectSection( GuiContext& ctx ) {
    if ( sectionBegin( "##sec_project", Icon::kData, "Project import & export", { true } ) ) renderProjectTab( ctx );
    sectionEnd();
}

}

#endif
