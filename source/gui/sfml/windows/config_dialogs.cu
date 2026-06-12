#ifdef SFML_RENDER

#include "source/gui/sfml/windows/config_dialogs.hpp"

#include <fstream>
#include <sstream>
#include <vector>
#include "imgui.h"
#include "misc/commandline_io.hpp"
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/core/solver_control.hpp"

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

    // --- Read file into tokens (same logic as readConfigFromFile) ---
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
            if ( word[0] == '#' ) break; // rest of line is a comment
            token_strings.push_back( word );
        }
    }

    // Build char* array (tokens own their storage via token_strings)
    std::vector<char*> argv;
    for ( auto& s : token_strings )
        argv.push_back( const_cast<char*>( s.c_str() ) );
    int argc = static_cast<int>( argv.size() );

    auto& sys = ctx.solver.system;
    auto& p   = sys.kernel_parameters;

    // --- Detect non-updatable params and warn ---
    bool has_structural = false;
    for ( const auto& key : { "--N", "--L", "--subgrids", "--boundary", "--pump", "--potential",
                               "--pulse", "--fftMask", "--initState", "--initialState",
                               "--initReservoir", "--initialReservoir", "-tetm", "-dense" } ) {
        if ( CLIO::findInArgv( key, argc, argv.data() ) != -1 ) {
            has_structural = true;
            break;
        }
    }

    // --- Apply updatable physics params under pause ---
    bool any_applied = false;
    int idx = 0;

    auto tryReal = [&]( const std::vector<std::string>& keys, Type::real& target ) -> bool {
        if ( ( idx = CLIO::findInArgv( keys, argc, argv.data(), 0, "--" ) ) != -1 ) {
            target = CLIO::getNextInput( argv.data(), argc, keys.front().c_str(), ++idx );
            return true;
        }
        return false;
    };
    auto tryRealSingle = [&]( const char* key, Type::real& target ) -> bool {
        if ( ( idx = CLIO::findInArgv( key, argc, argv.data() ) ) != -1 ) {
            target = CLIO::getNextInput( argv.data(), argc, key, ++idx );
            return true;
        }
        return false;
    };

    {
        ScopedSolverPause pause( ctx.solver_ctl );

        any_applied |= tryReal( { "gammaC", "gamma_C", "gammac", "gamma_c" }, p.gamma_c );
        any_applied |= tryReal( { "gammaR", "gamma_R", "gammar", "gamma_r" }, p.gamma_r );
        any_applied |= tryReal( { "gc", "g_c" }, p.g_c );
        any_applied |= tryReal( { "gr", "g_r" }, p.g_r );
        any_applied |= tryRealSingle( "--R", p.R );
        any_applied |= tryReal( { "g_pm", "gpm", "g_PM" }, p.g_pm );
        any_applied |= tryReal( { "deltaLT", "delta_LT", "deltalt", "dlt" }, p.delta_LT );
        any_applied |= tryReal( { "meff", "m_eff" }, p.m_eff );
        any_applied |= tryRealSingle( "--dw", p.stochastic_amplitude );

        // Time params
        any_applied |= tryReal( { "tmax", "tend" }, sys.t_max );
        any_applied |= tryRealSingle( "--outEvery", sys.output_every );
        any_applied |= tryRealSingle( "--fftEvery", sys.fft_every );
        any_applied |= tryRealSingle( "--tol", sys.tolerance );
        if ( ( idx = CLIO::findInArgv( "--rkvdt", argc, argv.data() ) ) != -1 ) {
            sys.dt_min = CLIO::getNextInput( argv.data(), argc, "dt_min", ++idx );
            sys.dt_max = CLIO::getNextInput( argv.data(), argc, "dt_max", idx );
            any_applied = true;
        }
        if ( ( idx = CLIO::findInArgv( { "tstep", "dt" }, argc, argv.data(), 0, "--" ) ) != -1 ) {
            p.dt = CLIO::getNextInput( argv.data(), argc, "dt", ++idx );
            any_applied = true;
        }

        if ( any_applied )
            ctx.solver_ctl.markParametersDirty();
    }

    // --- Build status message ---
    if ( any_applied )
        load_.status_msg = "Applied physics/time params from: " + std::string( filepath );
    else
        load_.status_msg = "No updatable params found in: " + std::string( filepath );

    if ( has_structural )
        load_.status_msg += "\n(Grid/envelope/boundary changes need --config restart)";
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
