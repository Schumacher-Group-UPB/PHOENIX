#ifdef SFML_RENDER

#include "source/gui/sfml/windows/parameters_window.hpp"

#include "imgui.h"
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/core/parameter_registry.hpp"
#include "source/gui/sfml/core/solver_control.hpp"
#include "source/gui/sfml/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void ParametersWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys = ctx.solver.system;
    auto& kp  = sys.kernel_parameters;

    ImGui::SetNextWindowSize( ImVec2( 300, 520 ), ImGuiCond_FirstUseEver );
    ImGui::Begin( "Parameters", &open );

    ParamCategory current_cat = static_cast<ParamCategory>( -1 );
    bool section_open = false;

    for ( const auto& d : ParameterRegistry::all() ) {
        if ( !d.runtime_updatable ) continue;

        if ( d.category != current_cat ) {
            if ( section_open ) ImGui::Separator();
            current_cat = d.category;
            section_open = ImGui::CollapsingHeader( [&]() -> const char* {
                switch ( d.category ) {
                    case ParamCategory::Time:    return "Time Control";
                    case ParamCategory::Physics: return "Physics";
                    case ParamCategory::Solver:  return "Solver";
                    default:                     return "Other";
                }
            }() );
        }

        if ( !section_open ) continue;

        Type::real& val = d.kernel_member ? kp.*(d.kernel_member) : sys.*(d.system_member);
        const Type::real old_val = val;

        if ( inputReal( d.display_name, val ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            ctx.solver_ctl.markParametersDirty();
            ctx.timeline_recorder.record(
                EventCategory::Parameter, d.cli_key,
                std::to_string( (double)val ),
                sys.iteration, sys.p.t );
        }
        if ( d.tooltip && ImGui::IsItemHovered() )
            ImGui::SetTooltip( "%s", d.tooltip );
    }

    if ( section_open ) ImGui::Separator();

    if ( ImGui::Button( "Save as Default" ) )
        saved = kp;
    ImGui::SameLine();
    if ( ImGui::Button( "Revert to Default" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        kp = saved;
        ctx.solver_ctl.markParametersDirty();
    }

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
