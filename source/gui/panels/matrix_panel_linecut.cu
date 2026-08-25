#ifdef SFML_RENDER

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <vector>
#include "implot.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Start recording the panel's current line cut as a kymograph and open the
// Kymograph window. Shared by the Track button and the right-click menu.
void makeTrackedCut( GuiContext& ctx, const MatrixPanel& p ) {
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    auto& sys = ctx.solver.system;
    const auto& tdesc = ctx.matrices[p.selected];

    TrackedCut tc;
    tc.matrix_idx  = p.selected;
    tc.slice_axis  = p.slice_axis;
    tc.slice_index = p.slice_index;
    tc.slice_len   = ( p.slice_axis == 0 ) ? (int)sys.p.N_r : (int)sys.p.N_c;
    tc.is_complex  = tdesc.isComplex();
    char lbuf[160];
    const char axis_ch = ( p.slice_axis == 0 ) ? 'X' : 'Y';
    std::snprintf( lbuf, sizeof( lbuf ), "%s | %c-cut @ %d  t\xe2\x82\x80=%.1fps",
                   tdesc.label.c_str(), axis_ch, p.slice_index,
                   (double)sys.p.t );
    tc.label = lbuf;
    ctx.tracked_cuts.cuts.push_back( std::move( tc ) );
    ctx.windows.tracked_cuts.open = true;
}

} // namespace

void renderMatrixPanelLineCut( GuiContext& ctx, MatrixPanel& p, ImVec2 avail ) {
    auto& sys = ctx.solver.system;
    const int N_c = (int)sys.p.N_c;
    const int N_r = (int)sys.p.N_r;

    // Axis selector + index slider
    ImGui::RadioButton( "X##slax", &p.slice_axis, 0 );
    ImGui::SameLine();
    ImGui::RadioButton( "Y##slax", &p.slice_axis, 1 );
    ImGui::SameLine();
    const int max_idx = ( p.slice_axis == 0 ) ? std::max( 0, N_c - 1 )
                                              : std::max( 0, N_r - 1 );
    p.slice_index = std::clamp( p.slice_index, 0, max_idx );
    ImGui::SetNextItemWidth( -70.f );
    ImGui::SliderInt( "##sliceidx", &p.slice_index, 0, max_idx );
    ImGui::SameLine();
    if ( ImGui::Button( "Track##tc" ) )
        makeTrackedCut( ctx, p );
    attachTooltip( "Record this line cut over time\n(opens the Kymograph window)" );

    // Build slice arrays from already-synced host data
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    const auto& desc     = ctx.matrices[p.selected];
    const bool  is_cmplx = desc.isComplex();

    const int slice_len = ( p.slice_axis == 0 ) ? N_r : N_c;
    if ( slice_len <= 0 ) return;
    std::vector<float> abs_v( slice_len ), re_v( slice_len ), im_v( slice_len ), arg_v( slice_len );

    {
        // Host data is written by the solver thread under display_mutex — read
        // it under the same lock (see panel_manager.cu blit comment).
        auto lock = ctx.solver_ctl.displayLock();
        const Type::complex* cdata = is_cmplx && desc.complex_mat ? desc.complex_mat->getHostData().data() : nullptr;
        const Type::real*    rdata = ( !is_cmplx && desc.real_mat ) ? desc.real_mat->getHostData().data() : nullptr;
        if ( !cdata && !rdata ) return;

        for ( int i = 0; i < slice_len; i++ ) {
            // axis==0: fixed column (X), vary row  → data[row * N_c + col]
            // axis==1: fixed row   (Y), vary col  → data[row * N_c + col]
            int si = i, scol = p.slice_index, srow = p.slice_index;
            if ( p.fft_shift ) {
                si   = fftShiftCoord( i, slice_len, true );
                scol = fftShiftCoord( p.slice_index, N_c, true );
                srow = fftShiftCoord( p.slice_index, N_r, true );
            }
            const int didx = ( p.slice_axis == 0 )
                ? ( si * N_c + scol )
                : ( srow * N_c + si );
            if ( cdata ) {
                abs_v[i] = (float)Math::sqrt( Math::abs2( cdata[didx] ) );
                re_v[i]  = (float)Math::real( cdata[didx] );
                im_v[i]  = (float)Math::imag( cdata[didx] );
                arg_v[i] = (float)Math::arg( cdata[didx] );
            } else {
                abs_v[i] = (float)rdata[didx];
                re_v[i]  = (float)rdata[didx];
                im_v[i]  = 0.f;
                arg_v[i] = 0.f;
            }
        }
    }

    // Compute common y-range from visible curves only (respects Fix range)
    float gmin, gmax;
    if ( p.use_manual_range ) {
        gmin = (float)p.manual_min;
        gmax = (float)p.manual_max;
    } else {
        gmin = FLT_MAX;
        gmax = -FLT_MAX;
        auto expand = [&]( const std::vector<float>& v ) {
            gmin = std::min( gmin, *std::min_element( v.begin(), v.end() ) );
            gmax = std::max( gmax, *std::max_element( v.begin(), v.end() ) );
        };
        if ( !is_cmplx || p.show_abs_curve ) expand( abs_v );
        if ( is_cmplx && p.show_re_curve  ) expand( re_v );
        if ( is_cmplx && p.show_im_curve  ) expand( im_v );
        if ( is_cmplx && p.show_arg_curve ) expand( arg_v );
        if ( gmin > gmax ) { gmin = 0.f; gmax = 1.f; } // nothing visible fallback
    }
    if ( gmax - gmin < 1e-30f ) gmax = gmin + 1e-30f;

    avail = ImGui::GetContentRegionAvail();
    const ImVec2 plot_sz( -1.f, std::max( 10.f, avail.y ) );

    const double coord_min = -0.5 * (double)( p.slice_axis == 0 ? sys.p.L_y : sys.p.L_x );
    const double coord_max =  0.5 * (double)( p.slice_axis == 0 ? sys.p.L_y : sys.p.L_x );
    char overlay[128];
    snprintf( overlay, sizeof( overlay ), "abs=%.3e  [%.2f, %.2f]",
              abs_v.back(), coord_min, coord_max );
    ImGui::TextUnformatted( overlay );

    if ( ImPlot::BeginPlot( "##sl_cut", plot_sz,
                            ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                            ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect ) ) {
        ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations );
        ImPlot::SetupAxisLimits( ImAxis_Y1, gmin, gmax, ImPlotCond_Always );
        if ( p.show_abs_curve ) {
            ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 1.f );
            ImPlot::PlotLine( "##sl_abs", abs_v.data(), slice_len, 1.0, 0.0, _s );
        }
        if ( is_cmplx ) {
            if ( p.show_re_curve ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.3f, 1.f, 0.3f, 1.f );
                ImPlot::PlotLine( "##sl_re", re_v.data(), slice_len, 1.0, 0.0, _s );
            }
            if ( p.show_im_curve ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 0.5f, 0.1f, 1.f );
                ImPlot::PlotLine( "##sl_im", im_v.data(), slice_len, 1.0, 0.0, _s );
            }
            if ( p.show_arg_curve ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.4f, 0.8f, 1.f, 1.f );
                ImPlot::PlotLine( "##sl_arg", arg_v.data(), slice_len, 1.0, 0.0, _s );
            }
        }
        if ( ImPlot::IsPlotHovered() && ImGui::IsMouseReleased( ImGuiMouseButton_Right ) )
            ImGui::OpenPopup( "##lcctx" );
        ImPlot::EndPlot();
    }
    if ( ImGui::BeginPopup( "##lcctx" ) ) {
        if ( ImGui::MenuItem( "Track This Cut" ) )
            makeTrackedCut( ctx, p );
        ImGui::EndPopup();
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
