#ifdef SFML_RENDER

#include "gui/windows/config_dialogs.hpp"

#include <fstream>
#include <sstream>
#include <vector>
#include "imgui.h"
#include "misc/commandline_io.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"

namespace PHOENIX::Gui {

void ConfigDialogs::render( GuiContext& ctx ) {
    renderSaveDialog( ctx );
    renderLoadDialog( ctx );
}

void ConfigDialogs::renderSaveDialog( GuiContext& ctx ) {
    if ( save_.open ) {
        ImGui::OpenPopup( "Save Config##sp" );
        save_.open = false;
    }

    if ( !ImGui::BeginPopupModal( "Save Config##sp", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) )
        return;

    if ( save_content_.empty() )
        ImGui::Text( "Save current parameters to a PHOENIX config file." );
    else
        ImGui::Text( "Save the STAGED runstring to a PHOENIX config file." );
    ImGui::Separator();

    ImGui::InputText( "File path##savepath", save_.filepath, sizeof( save_.filepath ) );
    // The matrices are device state, so this option only means anything with a
    // live solver. Always available today; the guard is for the solver-less
    // setup mode the next stage adds.
    ImGui::BeginDisabled( !ctx.hasSolver() );
    ImGui::Checkbox( "Also save matrices now", &save_include_matrices_ );
    ImGui::EndDisabled();
    ImGui::TextDisabled( "(config can be reloaded with: --config <path>)" );

    ImGui::Separator();

    if ( ImGui::Button( "Save" ) ) {
        std::ofstream f( save_.filepath );
        if ( f.is_open() ) {
            f << "# PHOENIX config — saved from GUI\n";
            // An explicitly staged runstring wins over the live one; see
            // openSaveDialog( std::string ).
            f << ( save_content_.empty() ? ctx.system().toRunstring() : save_content_ );
            f.close();
            save_.status_msg = std::string( "Saved: " ) + save_.filepath;
        } else {
            save_.status_msg = "ERROR: could not open file for writing";
        }
        if ( save_include_matrices_ && ctx.hasSolver() ) {
            // outputMatrices writes the shared device_data_full staging buffer —
            // must run with the solver parked (see control_window.cu comment).
            ScopedSolverPause pause( ctx.solver_ctl );
            auto& sys = ctx.system();
            ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, "_config_save" );
            save_.status_msg += "  + matrices saved";
        }
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Cancel" ) ) {
        save_.status_msg.clear();
        ImGui::CloseCurrentPopup();
    }

    if ( !save_.status_msg.empty() )
        ImGui::TextUnformatted( save_.status_msg.c_str() );

    ImGui::EndPopup();
}

void ConfigDialogs::renderLoadDialog( GuiContext& ctx ) {
    if ( load_.open ) {
        ImGui::OpenPopup( "Load Config##lp" );
        load_.open = false;
    }

    if ( !ImGui::BeginPopupModal( "Load Config##lp", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) )
        return;

    ImGui::Text( "Apply physics/time parameters from a PHOENIX config file." );
    ImGui::Separator();

    ImGui::InputText( "File path##loadpath", load_.filepath, sizeof( load_.filepath ) );
    ImGui::TextDisabled( "(i)" );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Only updatable parameters (physics, time control) are loaded.\n"
                           "Grid, boundary, and envelope changes require a full CLI restart\n"
                           "with --config <file>." );

    ImGui::Separator();

    if ( ImGui::Button( "Load" ) ) {
        applyUpdatableParamsFromFile( ctx, load_.filepath );
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Cancel" ) ) {
        load_.status_msg.clear();
        ImGui::CloseCurrentPopup();
    }

    if ( !load_.status_msg.empty() )
        ImGui::TextUnformatted( load_.status_msg.c_str() );

    ImGui::EndPopup();
}

void ConfigDialogs::applyUpdatableParamsFromFile( GuiContext& ctx, const char* filepath ) {
    load_.status_msg.clear();

    std::ifstream f( filepath );
    if ( !f.is_open() ) {
        load_.status_msg = std::string( "ERROR: cannot open " ) + filepath;
        return;
    }

    std::vector<std::string> token_strings;
    token_strings.push_back( "phoenix" ); // dummy argv[0]
    std::string line;
    while ( std::getline( f, line ) ) {
        std::istringstream iss( line );
        std::string word;
        while ( iss >> word ) {
            if ( word[0] == '#' ) break;
            token_strings.push_back( word );
        }
    }

    // Pass string_view-style access to the CLI helpers. The callees only read
    // argv; C++17 string::data() gives a non-const char* without const_cast.
    std::vector<char*> argv;
    for ( auto& s : token_strings )
        argv.push_back( s.data() );
    int argc = static_cast<int>( argv.size() );

    auto& sys = ctx.system();

    // Detect structural params → generate warning. The test is `structural`, not
    // `!runtime_updatable`: the latter is also true for the documentation-only
    // entries and for launch directives like -start, none of which change the
    // allocation shape (see the flag's comment in parameter_registry.hpp).
    bool has_structural = false;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.structural ) continue;
        if ( d.cli_key && CLIO::findInArgv( d.cli_key, argc, argv.data() ) != -1 ) {
            has_structural = true;
            break;
        }
    }

    // Apply all single-value updatable params through the registry setters (the
    // same DRY path as CLI startup). Restart-required and multi-token args
    // (--rkvdt, --historyMatrix, --dt-adaptive, ...) are skipped here; rkvdt is
    // handled explicitly below.
    bool any_applied = false;
    {
        ScopedSolverPause pause( ctx.solver_ctl );

        any_applied = ParameterRegistry::applyParametersFromArgv( sys, argc, argv.data(), /*include_restart_required=*/false ) > 0;

        // --rkvdt takes 2 values (dt_min, dt_max) — apply both registered entries.
        const int rk_idx = CLIO::findInArgv( "--rkvdt", argc, argv.data() );
        if ( rk_idx != -1 ) {
            int val_idx = rk_idx + 1;
            for ( const auto& d : ParameterRegistry::all() ) {
                if ( d.cli_key && std::string( d.cli_key ) == "--rkvdt" && d.set && val_idx < argc )
                    d.set( sys, parseParamValue( d.type, argv[val_idx++] ) );
            }
            any_applied = true;
        }

        if ( any_applied )
            ctx.solver_ctl.markParametersDirty();
    }

    if ( any_applied )
        load_.status_msg = "Applied physics/time params from: " + std::string( filepath );
    else
        load_.status_msg = "No updatable params found in: " + std::string( filepath );

    if ( has_structural )
        load_.status_msg += "\n(Grid/envelope/boundary changes need --config restart)";
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
