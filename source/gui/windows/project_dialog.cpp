#ifdef SFML_RENDER

#include "gui/windows/project_dialog.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include "imgui.h"
#include "gui/core/gui_context.hpp"
#include "gui/core/layout_io.hpp"

namespace PHOENIX::Gui {

namespace {

std::string profileLabel( PhoenixProfile p ) {
    switch ( p ) {
        case PhoenixProfile::ConfigOnly: return "Config only";
        case PhoenixProfile::ConfigState: return "Config + state";
        case PhoenixProfile::Full: return "Full (config + state + layout + snapshots)";
    }
    return "Config + state";
}

std::string profileDetail( PhoenixProfile p ) {
    switch ( p ) {
        case PhoenixProfile::ConfigOnly:
            return "Config.runstring + provenance. Shareable; no state or matrices.";
        case PhoenixProfile::ConfigState:
            return "Config, live clock/RNG position and the wavefunction/reservoir matrices. Resumable.";
        case PhoenixProfile::Full:
            return "Everything: view layout, timeline and snapshots too. The complete archive.";
    }
    return "";
}

void setPath( char* buf, size_t cap, const std::string& s ) {
    std::strncpy( buf, s.c_str(), cap - 1 );
    buf[cap - 1] = '\0';
}

} // namespace

void ProjectDialogs::render( GuiContext& ctx ) {
    renderSaveConfig( ctx );
    renderSaveProject( ctx );
}

void ProjectDialogs::renderSaveConfig( GuiContext& ctx ) {
    if ( save_config_.open ) {
        ImGui::OpenPopup( "Save Config##sp" );
        save_config_.open = false;
    }
    if ( !ImGui::BeginPopupModal( "Save Config##sp", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) )
        return;

    if ( save_config_.filepath[0] == '\0' )
        setPath( save_config_.filepath, sizeof( save_config_.filepath ),
                 ctx.system().filehandler.workspacePath + "config.txt" );

    ImGui::Text( "Save current parameters to a PHOENIX config file." );
    ImGui::Separator();
    ImGui::InputText( "File path##savecfgpath", save_config_.filepath, sizeof( save_config_.filepath ) );
    ImGui::TextDisabled( "(reloadable with: --config <path>) (matrices are not included; use \"Save Project...\" for those)" );
    ImGui::Separator();

    if ( ImGui::Button( "Save" ) ) {
        std::ofstream f( save_config_.filepath );
        if ( f.is_open() ) {
            f << ( save_config_content_.empty() ? ctx.system().toRunstring() : save_config_content_ );
            f.close();
        }
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Cancel" ) ) ImGui::CloseCurrentPopup();

    ImGui::EndPopup();
}

void ProjectDialogs::renderSaveProject( GuiContext& ctx ) {
    if ( save_project_.open ) {
        ImGui::OpenPopup( "Save Project##spp" );
        save_project_.open = false;
    }
    if ( !ImGui::BeginPopupModal( "Save Project##spp", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) )
        return;

    if ( save_project_.filepath[0] == '\0' ) {
        const std::string base = ctx.system().filehandler.outputName.empty()
                                     ? std::string( "phoenix" )
                                     : ctx.system().filehandler.outputName;
        setPath( save_project_.filepath, sizeof( save_project_.filepath ),
                 ctx.system().filehandler.workspacePath + base + ".phoenix" );
    }

    ImGui::Text( "Save the active run as a .phoenix project (Zip archive)." );
    ImGui::Separator();

    ImGui::InputText( "File path##saveprojpath", save_project_.filepath, sizeof( save_project_.filepath ) );
    ImGui::SameLine();
    if ( ImGui::Button( "Browse...##saveprojbrowse" ) ) {
        const std::string p = pickProjectSavePath( ctx.system().filehandler.workspacePath,
                                                   std::filesystem::path( save_project_.filepath ).filename().string() );
        if ( !p.empty() ) setPath( save_project_.filepath, sizeof( save_project_.filepath ), p );
    }

    ImGui::Separator();
    ImGui::TextColored( ImVec4( 0.9f, 0.75f, 0.3f, 1.f ), "Profile" );
    for ( int i = 0; i < 3; i++ ) {
        const PhoenixProfile p = (PhoenixProfile)i;
        ImGui::RadioButton( profileLabel( p ).c_str(), &save_project_.profile, i );
        ImGui::TextDisabled( "%s", profileDetail( p ).c_str() );
    }

    ImGui::Separator();
    if ( ImGui::Button( "Save" ) ) {
        if ( save_project_.filepath[0] == '\0' )
            ctx.notifications.push( NotificationLevel::Error, "Project save",
                                    "Please choose a file path first." );
        else
            ctx.pending_save_project = ProjectSaveRequest{ save_project_.filepath,
                                                           (PhoenixProfile)save_project_.profile,
                                                           save_project_content_ };
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Cancel" ) ) ImGui::CloseCurrentPopup();

    ImGui::EndPopup();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
