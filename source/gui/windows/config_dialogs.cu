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

    ImGui::Text( "Save current parameters to a PHOENIX config file." );
    ImGui::Separator();

    ImGui::InputText( "File path##savepath", save_.filepath, sizeof( save_.filepath ) );
    ImGui::Checkbox( "Also save matrices now", &save_.include_matrices );
    ImGui::TextDisabled( "(config can be reloaded with: --config <path>)" );

    ImGui::Separator();

    if ( ImGui::Button( "Save" ) ) {
        std::ofstream f( save_.filepath );
        if ( f.is_open() ) {
            f << "# PHOENIX config — saved from GUI\n";
            f << ctx.solver.system.toRunstring();
            f.close();
            save_.status_msg = std::string( "Saved: " ) + save_.filepath;
        } else {
            save_.status_msg = "ERROR: could not open file for writing";
        }
        if ( save_.include_matrices ) {
            auto& sys = ctx.solver.system;
            ctx.solver.outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, "_config_save" );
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

    std::vector<char*> argv;
    for ( auto& s : token_strings )
        argv.push_back( const_cast<char*>( s.c_str() ) );
    int argc = static_cast<int>( argv.size() );

    auto& sys = ctx.solver.system;

    // Registry keys are stored with leading dashes ("--gammaC"); argv matching
    // needs the bare name so the prefix is applied exactly once ("--gammaC",
    // aliases without dashes, single-dash flags). The old code prefixed the
    // already-prefixed key and never matched canonical runstring keys.
    auto bare = []( const char* k ) {
        std::string s = k ? k : "";
        while ( !s.empty() && s[0] == '-' ) s.erase( s.begin() );
        return s;
    };
    auto collectKeys = [&]( const ParameterDescriptor& d ) -> std::vector<std::string> {
        std::vector<std::string> keys{ bare( d.cli_key ) };
        if ( d.aliases ) {
            std::istringstream iss( d.aliases );
            std::string alias;
            while ( iss >> alias ) keys.push_back( bare( alias.c_str() ) );
        }
        return keys;
    };

    // Detect structural (non-updatable) params → generate warning
    bool has_structural = false;
    for ( const auto& d : ParameterRegistry::all() ) {
        if ( d.runtime_updatable ) continue;
        if ( CLIO::findInArgv( d.cli_key, argc, argv.data() ) != -1 ) {
            has_structural = true;
            break;
        }
    }

    // Apply all single-value updatable params through the registry setters.
    // Restart-required and multi-token args (--rkvdt, --historyMatrix,
    // --dt-adaptive, ...) are skipped here; the scalar ones below cover rkvdt.
    bool any_applied = false;
    {
        ScopedSolverPause pause( ctx.solver_ctl );

        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.runtime_updatable || d.requires_restart || d.multi_value || !d.set ) continue;

            const std::string prefix = d.is_flag ? "-" : "--";
            const int idx = CLIO::findInArgv( collectKeys( d ), argc, argv.data(), 0, prefix );
            if ( idx == -1 ) continue;

            if ( d.is_flag ) {
                d.set( sys, ParamValue{ true } );
            } else {
                if ( idx + 1 >= argc ) continue;
                try {
                    d.set( sys, parseParamValue( d.type, argv[idx + 1] ) );
                } catch ( const std::exception& ex ) {
                    load_.status_msg = std::string( "ERROR: " ) + ex.what();
                    return;
                }
            }
            any_applied = true;
        }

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
