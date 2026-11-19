/**
 * @file gui_app_project.cpp
 * @brief GuiApp project persistence: writing a .phoenix archive and staging an import.
 */

#ifdef SFML_RENDER

#include "gui/sfml/detail/gui_app.hpp"

#include "system/definition/active_system.hpp"

namespace PHOENIX::Gui {

void GuiApp::attachProjectExtras( PHOENIX::PhoenixSaveData& data ) {
    const auto layout = captureLayout( ctx_ );
    data.layout_ini  = layout.imgui_ini_snapshot;
    data.panels_json = serializePortableLayout( layout );

    if ( timeline_recorder_.timeline && !timeline_recorder_.timeline->events.empty() )
        data.timeline_json = timeline_recorder_.timeline->toJson();

    data.snapshots.clear();
    for ( const auto& s : snapshots_.snapshots )
        data.snapshots.push_back( toPhoenixSnapshot( s ) );
}

void GuiApp::performProjectSave( const ProjectSaveRequest& req ) {
    PHOENIX::PhoenixSaveData data;
    std::string              err;

    {
        ScopedSolverPause pause( solver_ctl_ );
        if ( !PHOENIX::buildProjectSaveData( *session_, req.profile, data, err ) ) {
            notifications_.push( NotificationLevel::Error, "Project save failed", err );
            return;
        }
    }
    if ( !req.staged_content.empty() ) data.runstring = req.staged_content;

    if ( req.profile == PhoenixProfile::Full )
        attachProjectExtras( data );

    if ( PHOENIX::PhoenixProject::save( req.path, data, err ) )
        notifications_.push( NotificationLevel::Info, "Project saved", req.path );
    else
        notifications_.push( NotificationLevel::Error, "Project save failed", err );
}

void GuiApp::stageProjectImport( const SetupImportRequest& req, bool run_now ) {
    PHOENIX::PhoenixLoadData project;
    std::string               err;
    if ( !PHOENIX::PhoenixProject::load( req.directive.file, project, err ) ) {
        notifications_.push( NotificationLevel::Error, "Project import failed", err );
        return;
    }

    if ( !project.system_definition.empty() && !project.system_name.empty() ) {
        std::string reg_err;
        if ( !PHOENIX::System::registerSystemText( project.system_name, project.system_definition, reg_err ) ) {
            notifications_.push( NotificationLevel::Error, "Project import rejected", reg_err );
            return;
        }
        catalog_.noteActive( project.system_name, project.system_definition );
    }

    const std::string base = composeImportedRunstring( project.config_runstring, boot_tokens_ );
    LaunchCandidate    cand = prepareLaunch( base );
    if ( !cand.ok() ) {
        notifications_.push( NotificationLevel::Error, "Project import rejected",
                             cand.errors.empty() ? "Configuration is invalid." : cand.errors.front() );
        return;
    }

    ProjectDirective d = req.directive;
    d.verb = ProjectDirective::Verb::Import;
    if ( !req.restore_matrices ) d.exclude.push_back( "matrices" );
    if ( !req.restore_state )    d.exclude.push_back( "state" );
    if ( !req.restore_layout )   d.exclude.push_back( "layout" );
    if ( !req.restore_snapshots ) d.exclude.push_back( "snapshots" );
    if ( !req.restore_timeline ) d.exclude.push_back( "timeline" );

    const std::string current = composeLaunchRunstring( ctx_.system(), setup_.staged );
    const auto        diff    = PHOENIX::buildProjectDiff( project.config_runstring, current );

    setup_.imported         = std::move( project );
    setup_.import_directive = d;
    setup_.import_runstring = base;
    setup_.import_diff      = diff;
    setup_.import_staged    = true;
    setup_.seedFrom( *cand.system );

    if ( run_now ) {
        const std::string runstring = composeLaunchRunstringFromBase( setup_.import_runstring, setup_.staged );
        notifications_.push( NotificationLevel::Info, "Project imported", req.directive.file );
        ctx_.pending_launch = runstring;
    } else {
        notifications_.push( NotificationLevel::Info, "Project imported (staged)",
                             req.directive.file + " — review the diff, then Launch." );
    }
}

}

#endif
