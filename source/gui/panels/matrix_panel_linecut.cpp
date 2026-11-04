#ifdef SFML_RENDER

#include <algorithm>
#include <cfloat>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <vector>
#include "implot.h"
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/image_overlays.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Start recording the panel's current line cut as a kymograph and open the
// Kymograph window. Shared by the Track button and the right-click menu.
void makeTrackedCut( GuiContext& ctx, const MatrixPanel& p ) {
    if ( !ctx.matrices.validIndex( p.selected ) ) return;
    auto& sys = ctx.system();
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
    ctx.tracked_cuts.add( std::move( tc ), &ctx );
    ctx.windows.tracked_cuts.open = true;
}

} // namespace

void renderMatrixPanelLineCut( GuiContext& ctx, MatrixPanel& p, ImVec2 avail ) {
    auto& sys = ctx.system();

    // A result panel samples the buffer it retained at stop, on the grid that
    // buffer was captured with. Reading the live grid here would size the slice
    // for whatever run is loaded now, which need not be the one on screen.
    const bool is_result = p.is_result;
    const int  N_c       = is_result ? p.result_N_c : (int)sys.p.N_c;
    const int  N_r       = is_result ? p.result_N_r : (int)sys.p.N_r;
    if ( N_c <= 0 || N_r <= 0 ) return;

    const SegmentItem axis_items[] = { { "X", Theme::accent() }, { "Y", Theme::accent() } };
    (void)segmentedSingle( "##slax", axis_items, 2, p.slice_axis );
    ImGui::SameLine();

    // Track is the entry point to the whole Kymograph feature: green accent,
    // fixed width, sitting right after the axis radios. When this exact cut is
    // already being tracked, the button reads as pressed and focuses the
    // Kymograph instead of adding a duplicate.
    const bool already_tracked = [&]() {
        for ( const auto& tc : ctx.tracked_cuts.cuts )
            if ( tc.matrix_idx == p.selected && tc.slice_axis == p.slice_axis &&
                 tc.slice_index == p.slice_index )
                return true;
        return false;
    }();
    { ScopedDisabled lock( is_result );
      if ( already_tracked ) {
          if ( ghostButton( "\xe2\x8f\xba Track##tc", ImVec2( 80.f, 0.f ) ) )
              ctx.windows.tracked_cuts.open = true;
          attachTooltip( "Already tracked \xe2\x80\x94 opens the Kymograph" );
      } else {
          if ( accentButton( "\xe2\x8f\xba Track##tc", ImVec2( 80.f, 0.f ) ) )
              makeTrackedCut( ctx, p );
          attachTooltip( is_result ? "Not available on a result panel: the run has ended."
                                   : "Record this line cut over time\n(opens the Kymograph window)" );
      } }

    ImGui::SameLine();
    const int max_idx = ( p.slice_axis == 0 ) ? std::max( 0, N_c - 1 )
                                              : std::max( 0, N_r - 1 );
    p.slice_index = std::clamp( p.slice_index, 0, max_idx );
    ImGui::SetNextItemWidth( -1.f );
    ImGui::SliderInt( "##sliceidx", &p.slice_index, 0, max_idx );

    bool is_cmplx = false;
    if ( is_result ) {
        is_cmplx = p.result_is_complex;
    } else {
        if ( !ctx.matrices.validIndex( p.selected ) ) return;
        is_cmplx = ctx.matrices[p.selected].isComplex();
    }

    const int slice_len = ( p.slice_axis == 0 ) ? N_r : N_c;
    if ( slice_len <= 0 ) return;

    const double L_along = is_result ? (double)( p.slice_axis == 0 ? p.result_L_y : p.result_L_x )
                                     : (double)( p.slice_axis == 0 ? sys.p.L_y : sys.p.L_x );

    // Freezing pins the DATA, not the cut selection — the key below includes
    // slice_index, so moving the slider while frozen takes one fresh sample at
    // the new position. Live panels only; result panels read their retained
    // buffer every frame and never cache.
    const MatrixPanel::LineCutKey key{ p.selected, p.slice_axis, p.slice_index, p.fft_shift, N_c, N_r };
    const bool use_frozen = p.frozen && !is_result && key == p.linecut_cache_key &&
                            p.frozen_slice_len == slice_len;

    std::vector<float> abs_v, re_v, im_v, arg_v;
    if ( !use_frozen ) {
        abs_v.assign( slice_len, 0.f );
        re_v.assign( slice_len, 0.f );
        im_v.assign( slice_len, 0.f );
        arg_v.assign( slice_len, 0.f );

        // Exactly one of the two pointers is non-null; the real branch never
        // touches a complex buffer and vice versa.
        const auto fillSlices = [&]( const Type::complex* cdata, const Type::real* rdata ) {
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
        };

        const std::size_t need = (std::size_t)N_c * (std::size_t)N_r;
        if ( is_result ) {
            // Retained data: no display lock, nothing is writing it any more.
            if ( is_cmplx ) {
                if ( p.result_complex.size() < need ) return;
                fillSlices( p.result_complex.data(), nullptr );
            } else {
                if ( p.result_real.size() < need ) return;
                fillSlices( nullptr, p.result_real.data() );
            }
        } else {
            // Host data is written by the solver thread under display_mutex -
            // read it under the same lock (see panel_manager.cpp blit comment).
            // Non-blocking: skip this frame's cut while a solver frame publishes
            // rather than freezing the GUI.
            std::unique_lock<std::mutex> lock;
            if ( !ctx.solver_ctl.lockDisplay( lock ) ) return;
            const auto& desc = ctx.matrices[p.selected];
            const Type::complex* cdata = nullptr;
            const Type::real*    rdata = nullptr;
            if ( is_cmplx && desc.complex_mat ) {
                const auto& hd = desc.complex_mat->getDisplayData();
                if ( hd.size() < need ) return;
                fillSlices( hd.data(), nullptr );
                cdata = hd.data();
            } else if ( !is_cmplx && desc.real_mat ) {
                const auto& hd = desc.real_mat->getDisplayData();
                if ( hd.size() < need ) return;
                fillSlices( nullptr, hd.data() );
                rdata = hd.data();
            } else {
                return;
            }

            // Keep the freeze cache fresh (so Freeze grabs the latest data) and
            // rebuild the whole-matrix minimap thumbnail. The thumbnail applies
            // the same display transform as the 2D blit, downsampled to ≤128×128
            // so the per-tick pass is trivial.
            p.frozen_abs = abs_v; p.frozen_re = re_v;
            p.frozen_im  = im_v;  p.frozen_arg = arg_v;
            p.frozen_slice_len = slice_len;
            p.frozen_L_along   = L_along;
            p.linecut_cache_key = key;

            if ( p.linecut_minimap && p.download_counter != p.minimap_tick ) {
                p.minimap_tick = p.download_counter;
                const int  mw = std::min( N_c, 128 );
                const int  mh = std::min( N_r, 128 );
                const bool phase_mode = isPhase( p.display_mode );
                p.minimap_w = mw; p.minimap_h = mh;
                p.minimap_thumb.resize( (size_t)mh * (size_t)mw );
                for ( int ri = 0; ri < mh; ri++ ) {
                    // Centre-of-cell mapping: every output cell samples a distinct
                    // source region, so the last row/column is never duplicated
                    // (which used to show a stretched band at the far edge).
                    const int src_r = std::min( (int)( ( ri + 0.5 ) * (double)N_r / (double)mh ), N_r - 1 );
                    for ( int ci = 0; ci < mw; ci++ ) {
                        const int src_c = std::min( (int)( ( ci + 0.5 ) * (double)N_c / (double)mw ), N_c - 1 );
                        const int src = fftShiftIndex( src_r, src_c, N_c, N_r, p.fft_shift );
                        const double raw = cdata ? complexComponent( cdata[src], p.display_mode )
                                                 : (double)rdata[src];
                        p.minimap_thumb[(size_t)ri * (size_t)mw + ci] =
                            (float)displayValue( raw, p.log_scale, phase_mode );
                    }
                }
            }
        }
    }

    // The slice data to plot: the frozen snapshot while frozen (key matched
    // above), the freshly sampled vectors otherwise.
    const std::vector<float>& a = use_frozen ? p.frozen_abs : abs_v;
    const std::vector<float>& r = use_frozen ? p.frozen_re : re_v;
    const std::vector<float>& i = use_frozen ? p.frozen_im : im_v;
    const std::vector<float>& g = use_frozen ? p.frozen_arg : arg_v;
    const double L_plot   = use_frozen ? p.frozen_L_along : L_along;
    const double coord_min = -0.5 * L_plot;
    const double coord_max =  0.5 * L_plot;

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
        if ( !is_cmplx || p.show_abs_curve ) expand( a );
        if ( is_cmplx && p.show_re_curve  ) expand( r );
        if ( is_cmplx && p.show_im_curve  ) expand( i );
        if ( is_cmplx && p.show_arg_curve ) expand( g );
        if ( gmin > gmax ) { gmin = 0.f; gmax = 1.f; } // nothing visible fallback
    }
    if ( gmax - gmin < 1e-30f ) gmax = gmin + 1e-30f;

    avail = ImGui::GetContentRegionAvail();
    const ImVec2 plot_sz( -1.f, std::max( 10.f, avail.y ) );

    char overlay[128];
    snprintf( overlay, sizeof( overlay ), "abs=%.3e  [%.2f, %.2f]",
              a.back(), coord_min, coord_max );
    ImGui::TextUnformatted( overlay );

    // Physical abscissa: sample index → physical coordinate.
    const double xscale = L_plot / (double)slice_len;
    const double xstart = coord_min + 0.5 * xscale;
    // The cut runs along the OTHER axis: slice_axis==0 fixes a column (vary
    // row) so the abscissa is y; slice_axis==1 fixes a row (vary col) → x.
    const char* axis_label = ( p.slice_axis == 0 ) ? "y (\xc2\xb5m)" : "x (\xc2\xb5m)";

    // Series colours from the canonical table so they can never drift from the
    // component toggles / Time Evolution.
    const auto comps = standardComponents();

    ImPlotAxisFlags xf = 0, yf = 0;
    applyAxisFollow( p.linecut_follow, xf, yf );

    ImVec2 plot_pos, plot_size;
    if ( ImPlot::BeginPlot( "##sl_cut", plot_sz, ImPlotFlags_NoTitle ) ) {
        ImPlot::SetupAxes( axis_label, "value", xf, yf );
        // A fixed range must win over autoscale; otherwise the computed
        // gmin/gmax is only the INITIAL fit and AutoFit (via AxisFollow) or the
        // user's own zoom takes over from there.
        ImPlot::SetupAxisLimits( ImAxis_Y1, gmin, gmax,
                                 p.use_manual_range ? ImPlotCond_Always : ImPlotCond_Once );
        ImPlot::SetupAxisLimits( ImAxis_X1, coord_min, coord_max, ImPlotCond_Once );

        if ( p.show_abs_curve ) {
            ImPlotSpec _s; _s.LineColor = comps[CompAbs].col;
            ImPlot::PlotLine( "|z|", a.data(), (int)a.size(), (float)xscale, (float)xstart, _s );
        }
        if ( is_cmplx ) {
            if ( p.show_re_curve ) {
                ImPlotSpec _s; _s.LineColor = comps[CompRe].col;
                ImPlot::PlotLine( "Re", r.data(), (int)r.size(), (float)xscale, (float)xstart, _s );
            }
            if ( p.show_im_curve ) {
                ImPlotSpec _s; _s.LineColor = comps[CompIm].col;
                ImPlot::PlotLine( "Im", i.data(), (int)i.size(), (float)xscale, (float)xstart, _s );
            }
            if ( p.show_arg_curve ) {
                ImPlotSpec _s; _s.LineColor = comps[CompArg].col;
                ImPlot::PlotLine( "arg", g.data(), (int)g.size(), (float)xscale, (float)xstart, _s );
            }
        }
        breakFollowOnInteraction( p.linecut_follow );
        if ( ImPlot::IsPlotHovered() && ImGui::IsMouseReleased( ImGuiMouseButton_Right ) )
            ImGui::OpenPopup( "##lcctx" );
        plot_pos  = ImPlot::GetPlotPos();
        plot_size = ImPlot::GetPlotSize();
        ImPlot::EndPlot();
    }

    if ( p.linecut_minimap && p.minimap_w > 0 && p.minimap_h > 0 &&
         (int)p.minimap_thumb.size() == p.minimap_w * p.minimap_h ) {
        const double L_x_full = is_result ? (double)p.result_L_x : (double)sys.p.L_x;
        const double L_y_full = is_result ? (double)p.result_L_y : (double)sys.p.L_y;
        const int cmap_id = ctx.colormaps.implotColormap( p.colormap_idx );
        const ImPlotColormap cmap = ( cmap_id >= 0 ) ? static_cast<ImPlotColormap>( cmap_id )
                                                     : ImPlotColormap_Viridis;
        const float tvmin = *std::min_element( p.minimap_thumb.begin(), p.minimap_thumb.end() );
        float       tvmax = *std::max_element( p.minimap_thumb.begin(), p.minimap_thumb.end() );
        if ( tvmax - tvmin < 1e-30f ) tvmax = tvmin + 1e-30f;

        ImGui::PushID( "lcmini" );
        // Viewport == full extent: the line cut has no sub-viewport, so this
        // degenerates to a plain thumbnail of the whole matrix.
        const MinimapRect rect = drawPlotMinimap(
            plot_pos, plot_size, p.minimap_thumb.data(), p.minimap_h, p.minimap_w,
            (double)tvmin, (double)tvmax, cmap,
            -0.5 * L_x_full, 0.5 * L_x_full, -0.5 * L_y_full, 0.5 * L_y_full,
            -0.5 * L_x_full, 0.5 * L_x_full, -0.5 * L_y_full, 0.5 * L_y_full );
        ImGui::PopID();

        // Bright line at the current cut (1 px black underlay + white on top).
        const int   cut_size = ( p.slice_axis == 0 ) ? N_c : N_r;
        const int   disp_idx = fftShiftCoord( p.slice_index, cut_size, p.fft_shift );
        const float frac     = ( disp_idx + 0.5f ) / (float)cut_size;
        ImDrawList* dl       = ImGui::GetWindowDrawList();
        if ( p.slice_axis == 0 ) {   // fixed column → vertical line
            const float x = rect.p0.x + frac * ( rect.p1.x - rect.p0.x );
            dl->AddLine( ImVec2( x, rect.p0.y ), ImVec2( x, rect.p1.y ), IM_COL32( 0, 0, 0, 255 ), 3.f );
            dl->AddLine( ImVec2( x, rect.p0.y ), ImVec2( x, rect.p1.y ), IM_COL32( 255, 255, 255, 255 ), 2.f );
        } else {                     // fixed row → horizontal line
            const float y = rect.p0.y + frac * ( rect.p1.y - rect.p0.y );
            dl->AddLine( ImVec2( rect.p0.x, y ), ImVec2( rect.p1.x, y ), IM_COL32( 0, 0, 0, 255 ), 3.f );
            dl->AddLine( ImVec2( rect.p0.x, y ), ImVec2( rect.p1.x, y ), IM_COL32( 255, 255, 255, 255 ), 2.f );
        }
    }

    if ( ImGui::BeginPopup( "##lcctx" ) ) {
        // makeTrackedCut() already no-ops on a detached row; disabling it makes
        // that visible instead of silently doing nothing.
        { ScopedDisabled lock( is_result );
          if ( ImGui::MenuItem( "Track This Cut" ) )
              makeTrackedCut( ctx, p ); }
        ImGui::EndPopup();
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
