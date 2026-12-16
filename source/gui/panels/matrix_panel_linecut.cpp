/**
 * @file matrix_panel_linecut.cpp
 * @brief The line-cut panel: axis controls, the cut plot, and its whole-matrix minimap.
 */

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
#include "gui/core/layout_tokens.hpp"
#include "gui/core/icons.hpp"
#include "gui/render/grid_sampling.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Starts recording the panel's current line cut as a kymograph and opens its window.
 * @param[in,out] ctx [GuiContext&] GUI context; receives the new tracked cut and its window is opened.
 * @param[in] p [const MatrixPanel&] Panel whose selected matrix, slice axis and slice index define the cut.
 */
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


/**
 * @brief Draws the X/Y axis switch, the Track button and the slice slider of the line cut.
 * @param[in,out] ctx [GuiContext&] GUI context; Track records a tracked cut.
 * @param[in,out] p [MatrixPanel&] Panel whose slice axis and index are edited.
 * @param[in] N_c [int] Columns of the shown matrix.
 * @param[in] N_r [int] Rows of the shown matrix.
 */
void renderCutControls( GuiContext& ctx, MatrixPanel& p, int N_c, int N_r ) {
    const bool is_result = p.is_result;
    const SegmentItem axis_items[] = { { "X", Theme::accent() }, { "Y", Theme::accent() } };
    (void)segmentedSingle( "##slax", axis_items, 2, p.slice_axis );
    ImGui::SameLine();

    const bool already_tracked = [&]() {
        for ( const auto& tc : ctx.tracked_cuts.cuts )
            if ( tc.matrix_idx == p.selected && tc.slice_axis == p.slice_axis &&
                 tc.slice_index == p.slice_index )
                return true;
        return false;
    }();
    { ScopedDisabled lock( is_result );
      if ( already_tracked ) {
          if ( ghostButton( ICON_CIRCLE_DOT " Track##tc", Layout::buttonSm() ) )
              ctx.windows.tracked_cuts.open = true;
          attachTooltip( "Already tracked \xe2\x80\x94 opens the Kymograph" );
      } else {
          if ( accentButton( ICON_CIRCLE_DOT " Track##tc", Layout::buttonSm() ) )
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
}

/**
 * @brief The four curves of one line cut.
 */
struct CutVectors {
    std::vector<float> abs; ///< Magnitude along the cut.
    std::vector<float> re;  ///< Real part along the cut.
    std::vector<float> im;  ///< Imaginary part along the cut.
    std::vector<float> arg; ///< Phase along the cut.
};

/**
 * @brief Samples the cut from the display data (or the retained result), stores it as the frozen cut and refreshes the minimap thumbnail.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the matrix registry and display lock.
 * @param[in,out] p [MatrixPanel&] Panel receiving the frozen cut, the cache key and the thumbnail.
 * @param[in] N_c [int] Columns of the shown matrix.
 * @param[in] N_r [int] Rows of the shown matrix.
 * @param[in] slice_len [int] Samples along the cut.
 * @param[in] is_cmplx [bool] Whether the matrix is complex.
 * @param[in] L_along [double] Physical length of the cut in micrometres.
 * @param[in] key [const MatrixPanel::LineCutKey&] Cache key of this cut.
 * @param[out] v [CutVectors&] Receives the sampled curves.
 * @return [bool] false when the data is not available this frame.
 */
bool extractCutVectors( GuiContext& ctx, MatrixPanel& p, int N_c, int N_r, int slice_len, bool is_cmplx,
                        double L_along, const MatrixPanel::LineCutKey& key, CutVectors& v ) {
    const bool is_result = p.is_result;
    auto& abs_v = v.abs;
    auto& re_v  = v.re;
    auto& im_v  = v.im;
    auto& arg_v = v.arg;
    abs_v.assign( slice_len, 0.f );
    re_v.assign( slice_len, 0.f );
    im_v.assign( slice_len, 0.f );
    arg_v.assign( slice_len, 0.f );

    const auto fillSlices = [&]( const Type::complex* cdata, const Type::real* rdata ) {
        for ( int i = 0; i < slice_len; i++ ) {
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
        if ( is_cmplx ) {
            if ( p.result_complex.size() < need ) return false;
            fillSlices( p.result_complex.data(), nullptr );
        } else {
            if ( p.result_real.size() < need ) return false;
            fillSlices( nullptr, p.result_real.data() );
        }
    } else {
        const auto display_guard = ctx.solver_ctl.scopedDisplay();
        if ( !display_guard ) return false;
        const auto& desc = ctx.matrices[p.selected];
        const Type::complex* cdata = nullptr;
        const Type::real*    rdata = nullptr;
        if ( is_cmplx && desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getDisplayData();
            if ( hd.size() < need ) return false;
            fillSlices( hd.data(), nullptr );
            cdata = hd.data();
        } else if ( !is_cmplx && desc.real_mat ) {
            const auto& hd = desc.real_mat->getDisplayData();
            if ( hd.size() < need ) return false;
            fillSlices( nullptr, hd.data() );
            rdata = hd.data();
        } else {
            return false;
        }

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
            p.minimap_thumb = downsampleNearest<float>(
                [&]( std::size_t r, std::size_t c ) {
                    const int    src = fftShiftIndex( (int)r, (int)c, N_c, N_r, p.fft_shift );
                    const double raw = cdata ? complexComponent( cdata[src], p.display_mode )
                                             : (double)rdata[src];
                    return (float)displayValue( raw, p.log_scale, phase_mode );
                },
                (std::size_t)N_c, (std::size_t)N_r, mw, mh );
        }
    }
    return true;
}

/**
 * @brief Value range of the visible curves, or the manual range when it is set.
 * @param[in] p [const MatrixPanel&] Panel supplying the curve visibility and manual range.
 * @param[in] is_cmplx [bool] Whether the matrix is complex.
 * @param[in] a [const std::vector<float>&] Magnitude curve.
 * @param[in] r [const std::vector<float>&] Real-part curve.
 * @param[in] i [const std::vector<float>&] Imaginary-part curve.
 * @param[in] g [const std::vector<float>&] Phase curve.
 * @param[out] gmin [float&] Lower bound.
 * @param[out] gmax [float&] Upper bound, always above gmin.
 */
void cutValueRange( const MatrixPanel& p, bool is_cmplx, const std::vector<float>& a, const std::vector<float>& r,
                    const std::vector<float>& i, const std::vector<float>& g, float& gmin, float& gmax ) {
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
        if ( gmin > gmax ) { gmin = 0.f; gmax = 1.f; }
    }
    if ( gmax - gmin < 1e-30f ) gmax = gmin + 1e-30f;
}

/**
 * @brief Draws the value readout line and the plot of the visible curves.
 * @param[in,out] p [MatrixPanel&] Panel supplying the curve visibility, range and follow state.
 * @param[in] curves [const std::vector<const std::vector<float>*>&] Curves in the order |z|, Re, Im, arg.
 * @param[in] is_cmplx [bool] Whether the matrix is complex.
 * @param[in] L_plot [double] Physical length of the cut in micrometres.
 * @param[in] slice_len [int] Samples along the cut.
 * @param[in] gmin [float] Lower value bound.
 * @param[in] gmax [float] Upper value bound.
 * @param[out] plot_pos [ImVec2&] Screen position of the plot area.
 * @param[out] plot_size [ImVec2&] Screen size of the plot area.
 */
void drawCutPlot( MatrixPanel& p, const std::vector<const std::vector<float>*>& curves, bool is_cmplx, double L_plot,
                  int slice_len, float gmin, float gmax, ImVec2& plot_pos, ImVec2& plot_size ) {
    const std::vector<float>& a = *curves[0];
    const std::vector<float>& r = *curves[1];
    const std::vector<float>& i = *curves[2];
    const std::vector<float>& g = *curves[3];
    const double coord_min = -0.5 * L_plot;
    const double coord_max =  0.5 * L_plot;
    const auto   axis      = PHOENIX::Analysis::GridAxis::of( L_plot, slice_len );
    const ImVec2 avail = ImGui::GetContentRegionAvail();
    const ImVec2 plot_sz( -1.f, std::max( 10.f, avail.y ) );

    char overlay[128];
    snprintf( overlay, sizeof( overlay ), "abs=%.3e  [%.2f, %.2f]",
              a.back(), coord_min, coord_max );
    ImGui::TextUnformatted( overlay );

    const double xscale = axis.step;
    const double xstart = axis.origin;
    const char* axis_label = ( p.slice_axis == 0 ) ? "y (\xc2\xb5m)" : "x (\xc2\xb5m)";

    const auto comps = standardComponents();

    ImPlotAxisFlags xf = 0, yf = 0;
    applyAxisFollow( p.linecut_follow, xf, yf );

    if ( ImPlot::BeginPlot( "##sl_cut", plot_sz, ImPlotFlags_NoTitle ) ) {
        ImPlot::SetupAxes( axis_label, "value", xf, yf );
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
}

/**
 * @brief Draws the whole-matrix minimap over the plot with the current cut marked on it.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps and system size.
 * @param[in] p [const MatrixPanel&] Panel supplying the thumbnail and slice.
 * @param[in] N_c [int] Columns of the shown matrix.
 * @param[in] N_r [int] Rows of the shown matrix.
 * @param[in] plot_pos [ImVec2] Screen position of the plot area.
 * @param[in] plot_size [ImVec2] Screen size of the plot area.
 */
void drawCutMinimap( GuiContext& ctx, const MatrixPanel& p, int N_c, int N_r, ImVec2 plot_pos, ImVec2 plot_size ) {
    auto& sys = ctx.system();
    const bool is_result = p.is_result;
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
        const MinimapRect rect = drawPlotMinimap(
            plot_pos, plot_size, p.minimap_thumb.data(), p.minimap_h, p.minimap_w,
            (double)tvmin, (double)tvmax, cmap,
            imageCoord( 0.0, N_c, L_x_full ), imageCoord( 1.0, N_c, L_x_full ),
            imageCoord( 0.0, N_r, L_y_full ), imageCoord( 1.0, N_r, L_y_full ),
            imageCoord( 0.0, N_c, L_x_full ), imageCoord( 1.0, N_c, L_x_full ),
            imageCoord( 0.0, N_r, L_y_full ), imageCoord( 1.0, N_r, L_y_full ) );
        ImGui::PopID();

        const int   cut_size = ( p.slice_axis == 0 ) ? N_c : N_r;
        const int   disp_idx = fftShiftCoord( p.slice_index, cut_size, p.fft_shift );
        const float frac     = ( disp_idx + 0.5f ) / (float)cut_size;
        ImDrawList* dl       = ImGui::GetWindowDrawList();
        if ( p.slice_axis == 0 ) {
            const float x = rect.p0.x + frac * ( rect.p1.x - rect.p0.x );
            dl->AddLine( ImVec2( x, rect.p0.y ), ImVec2( x, rect.p1.y ), Theme::overlayU32( Theme::Overlay::GuideEdge ), 3.f );
            dl->AddLine( ImVec2( x, rect.p0.y ), ImVec2( x, rect.p1.y ), Theme::overlayU32( Theme::Overlay::Guide ), 2.f );
        } else {
            const float y = rect.p0.y + frac * ( rect.p1.y - rect.p0.y );
            dl->AddLine( ImVec2( rect.p0.x, y ), ImVec2( rect.p1.x, y ), Theme::overlayU32( Theme::Overlay::GuideEdge ), 3.f );
            dl->AddLine( ImVec2( rect.p0.x, y ), ImVec2( rect.p1.x, y ), Theme::overlayU32( Theme::Overlay::Guide ), 2.f );
        }
    }
}

}

void renderMatrixPanelLineCut( GuiContext& ctx, MatrixPanel& p, [[maybe_unused]] ImVec2 avail ) {
    auto& sys = ctx.system();

    const bool is_result = p.is_result;
    const int  N_c       = is_result ? p.result_N_c : (int)sys.p.N_c;
    const int  N_r       = is_result ? p.result_N_r : (int)sys.p.N_r;
    if ( N_c <= 0 || N_r <= 0 ) return;

    renderCutControls( ctx, p, N_c, N_r );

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

    const MatrixPanel::LineCutKey key{ p.selected, p.slice_axis, p.slice_index, p.fft_shift, N_c, N_r };
    const bool use_frozen = p.frozen && !is_result && key == p.linecut_cache_key &&
                            p.frozen_slice_len == slice_len;

    CutVectors v;
    if ( !use_frozen && !extractCutVectors( ctx, p, N_c, N_r, slice_len, is_cmplx, L_along, key, v ) ) return;

    const std::vector<float>& a = use_frozen ? p.frozen_abs : v.abs;
    const std::vector<float>& r = use_frozen ? p.frozen_re : v.re;
    const std::vector<float>& i = use_frozen ? p.frozen_im : v.im;
    const std::vector<float>& g = use_frozen ? p.frozen_arg : v.arg;
    const double L_plot = use_frozen ? p.frozen_L_along : L_along;

    float gmin, gmax;
    cutValueRange( p, is_cmplx, a, r, i, g, gmin, gmax );

    ImVec2 plot_pos, plot_size;
    drawCutPlot( p, { &a, &r, &i, &g }, is_cmplx, L_plot, slice_len, gmin, gmax, plot_pos, plot_size );
    drawCutMinimap( ctx, p, N_c, N_r, plot_pos, plot_size );

    if ( ImGui::BeginPopup( "##lcctx" ) ) {
        { ScopedDisabled lock( is_result );
          if ( ImGui::MenuItem( "Track This Cut" ) )
              makeTrackedCut( ctx, p ); }
        ImGui::EndPopup();
    }
}

}

#endif