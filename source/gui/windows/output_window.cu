#ifdef SFML_RENDER

#include "gui/windows/output_window.hpp"

#include <algorithm>
#include <optional>
#include <variant>
#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void OutputWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    // See SnapshotsWindow::render for why the first-use geometry is set here.
    ImGui::SetNextWindowSize( ImVec2( 300, 140 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 620, 40 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Output##out", &open ) ) {
        endWindow();
        return;
    }

    auto& sys = ctx.system();

    // outputMatrices writes the shared device_data_full staging buffer that the
    // solver thread also uses — must run with the solver parked.
    // Disabled without a solver: the matrices to write are device-owned and do
    // not exist yet.
    ImGui::BeginDisabled( !ctx.hasSolver() );
    if ( accentButton( "Save matrices now" ) && ctx.hasSolver() ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, "_manual" );
    }
    ImGui::EndDisabled();
    attachTooltip( "Write every output matrix once, right now, with a \"_manual\" suffix." );

    ImGui::SeparatorText( "Automatic" );

    {
        const auto* d = ParameterRegistry::findParameter( "--outEvery" );
        if ( d && d->get && d->set ) {
            double out_every_d = 0.0;
            const ParamValue cur = d->get( sys );
            if ( auto* v = std::get_if<Type::real>( &cur ) )
                out_every_d = (double)*v;
            std::optional<double> new_val;

            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( "Every (ps)" );
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 110.f );
            // Apply on Enter/de-focus only, so typing a multi-digit value
            // doesn't pause the solver (and recapture CUDA graphs) per keystroke.
            if ( ImGui::InputDouble( "##outevery", &out_every_d, 0.0, 0.0, "%.6g",
                                     ImGuiInputTextFlags_EnterReturnsTrue ) )
                new_val = out_every_d;
            attachTooltip( "Output matrices every N ps (0 = disabled)" );
            ImGui::SameLine();
            if ( ImGui::Button( "\xc3\x97 2##out" ) ) {
                if ( out_every_d == 0.0 ) out_every_d = (double)sys.p.dt;
                new_val = out_every_d * 2.0;
            }
            ImGui::SameLine();
            if ( ImGui::Button( "\xc3\xb7 2##out" ) )
                new_val = std::max( (double)sys.p.dt, out_every_d / 2.0 );

            if ( out_every_d == 0.0 )
                ImGui::TextDisabled( "Automatic output disabled." );

            if ( new_val ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                d->set( sys, ParamValue{ (Type::real)*new_val } );
                ctx.solver_ctl.markParametersDirty();
            }
        }
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
