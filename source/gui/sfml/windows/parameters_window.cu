#ifdef SFML_RENDER

#include "source/gui/sfml/windows/parameters_window.hpp"

#include "imgui.h"
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/core/solver_control.hpp"
#include "source/gui/sfml/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

void ParametersWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& sys = ctx.solver.system;
    auto& p   = sys.kernel_parameters;

    // Each section collects edits into a dirty flag; when anything changed the
    // solver is paused and told to re-read its kernel parameters.
    auto section = [&]( const char* header, auto&& body ) {
        if ( !ImGui::CollapsingHeader( header ) ) return;
        bool dirty = false;
        body( dirty );
        if ( dirty ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            ctx.solver_ctl.markParametersDirty();
        }
    };

    ImGui::SetNextWindowSize( ImVec2( 300, 520 ), ImGuiCond_FirstUseEver );
    ImGui::Begin( "Parameters", &open );

    section( "Time Control", [&]( bool& dirty ) {
        dirty |= inputReal( "dt", p.dt );
        { double d = sys.t_max;        if ( ImGui::InputDouble( "t_max",     &d, 0, 0, "%.4f" ) ) sys.t_max        = d; }
        { double d = sys.output_every; if ( ImGui::InputDouble( "out_every", &d, 0, 0, "%.6f" ) ) sys.output_every = d; }
        { double d = sys.fft_every;    if ( ImGui::InputDouble( "fft_every", &d, 0, 0, "%.6f" ) ) sys.fft_every    = d; }
        { double d = sys.dt_min;       if ( ImGui::InputDouble( "dt_min",    &d, 0, 0, "%.8f" ) ) sys.dt_min       = d; }
        { double d = sys.dt_max;       if ( ImGui::InputDouble( "dt_max",    &d, 0, 0, "%.6f" ) ) sys.dt_max       = d; }
        { double d = sys.tolerance;    if ( ImGui::InputDouble( "tolerance", &d, 0, 0, "%.2e" ) ) sys.tolerance    = d; }
    } );

    section( "Physics", [&]( bool& dirty ) {
        dirty |= inputReal( "gamma_c",  p.gamma_c );
        attachTooltip( "Polariton decay rate [ps\xe2\x81\xbb\xc2\xb9], must be \xe2\x89\xa5 0" );
        dirty |= inputReal( "gamma_r",  p.gamma_r );
        attachTooltip( "Reservoir decay rate [ps\xe2\x81\xbb\xc2\xb9], must be \xe2\x89\xa5 0" );
        dirty |= inputReal( "g_c",      p.g_c );
        attachTooltip( "Polariton-polariton interaction strength [ps\xe2\x81\xbb\xc2\xb9 \xce\xbcm\xc2\xb2], can be negative" );
        dirty |= inputReal( "g_r",      p.g_r );
        attachTooltip( "Polariton-reservoir interaction strength [ps\xe2\x81\xbb\xc2\xb9 \xce\xbcm\xc2\xb2]" );
        dirty |= inputReal( "R",        p.R );
        attachTooltip( "Stimulated scattering rate from reservoir to polariton mode [ps\xe2\x81\xbb\xc2\xb9 \xce\xbcm\xc2\xb2]" );
        dirty |= inputReal( "g_pm",     p.g_pm );
        attachTooltip( "TE-TM cross-polarisation coupling (only active in twin mode)" );
        dirty |= inputReal( "delta_LT", p.delta_LT );
        attachTooltip( "TE-TM energy splitting [meV] (only active in twin mode)" );
    } );

    section( "Effective Mass", [&]( bool& dirty ) {
        dirty |= inputReal( "m_eff", p.m_eff );
        attachTooltip( "Effective mass ratio relative to free exciton-polariton mass (1 = standard), must be \xe2\x89\xa0 0" );
    } );

    section( "Stochastic", [&]( bool& dirty ) {
        const bool disabled = ( saved.stochastic_amplitude == 0 );
        if ( disabled ) ImGui::BeginDisabled();
        dirty |= inputReal( "stochastic_amplitude", p.stochastic_amplitude );
        if ( ImGui::IsItemHovered() && !disabled )
            ImGui::SetTooltip( "Amplitude of the stochastic noise term added at each timestep; 0 = no noise" );
        if ( disabled ) ImGui::EndDisabled();
    } );

    ImGui::Separator();
    if ( ImGui::Button( "Save as Default" ) )
        saved = sys.kernel_parameters;
    ImGui::SameLine();
    if ( ImGui::Button( "Revert to Default" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        sys.kernel_parameters = saved;
        ctx.solver_ctl.markParametersDirty();
    }

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
