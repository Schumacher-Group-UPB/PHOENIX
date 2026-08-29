#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include "implot.h"
#include "nfd.h"
#include "solver/solver.hpp"
#include "analysis/spectrum.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;

void TrackedPointsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 720, 580 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, kTimeEvolutionWindowId, &open );

    auto& points = ctx.tracked_points.points;

    renderControlsRow( ctx );

    // ---- Sliders row: Window | Max ----
    int& max_hist = ctx.tracked_points.max_hist;
    max_hist     = std::clamp( max_hist, 10, TrackedPoint::kMaxHist );
    hist_window_ = std::clamp( hist_window_, 10, max_hist );
    {
        char wlabel[32];
        std::snprintf( wlabel, sizeof( wlabel ),
                       hist_window_ >= max_hist ? "Window: All" : "Window: %d",
                       hist_window_ );
        ImGui::SetNextItemWidth( -160.f );
        const int prev_win = hist_window_;
        ImGui::SliderInt( "##tev_win", &hist_window_, 10, max_hist, wlabel );
        if ( hist_window_ != prev_win ) {
            autoscale_ts_  = true;
            autoscale_fft_ = true;
        }
        attachTooltip( "Samples shown in the plot and used for FFT" );

        ImGui::SameLine();
        ImGui::SetNextItemWidth( 80.f );
        ImGui::InputInt( "Max##tev_mxh", &max_hist, 0, 0 );
        attachTooltip( "Maximum samples stored per tracked point\n(FIFO depth; reducing discards oldest data)" );
    }

    if ( show_window_fn_ )
        renderWindowFnPanel();

    ImGui::Separator();

    if ( points.empty() ) {
        ImGui::TextDisabled( "No points tracked yet. Right-click a 2D image view to start." );
        endWindow();
        return;
    }

    renderPointList( ctx );

    ImGui::Separator();

    // Collect active (enabled + has data) indices
    std::vector<int> active;
    for ( int i = 0; i < (int)points.size(); ++i )
        if ( points[i].enabled && !points[i].values_abs.empty() )
            active.push_back( i );

    if ( active.empty() ) {
        ImGui::TextDisabled( "All tracked points are disabled or have no data yet." );
        endWindow();
        return;
    }

    // Abs^2 computed on-the-fly
    auto sliceAbs2 = [&]( const TrackedPoint& tp ) {
        auto v = lastN( tp.values_abs, hist_window_ );
        for ( auto& x : v ) x *= x;
        return v;
    };
    // Short legend name
    auto shortName = [&]( const TrackedPoint& tp ) -> std::string {
        const std::string& mat = ctx.matrices.validIndex( tp.matrix_idx )
                                     ? ctx.matrices[tp.matrix_idx].label
                                     : std::string( "?" );
        char buf[64];
        std::snprintf( buf, sizeof( buf ), "%s(%d,%d)", mat.c_str(), tp.col, tp.row );
        return buf;
    };

    const ImVec2 avail_tev  = ImGui::GetContentRegionAvail();
    const float  fft_frac   = show_fft_ ? 0.38f : 0.f;
    const float  ts_height  = std::max( 80.f, avail_tev.y * ( 1.f - fft_frac ) - 8.f );
    const float  fft_height = std::max( 80.f, avail_tev.y * fft_frac - 8.f );

    // ---- Autoscale interaction detection — disable if user drags or scrolls ----
    {
        const auto& io = ImGui::GetIO();
        const bool interacting = io.MouseWheel != 0.f ||
                                 ImGui::IsMouseDragging( ImGuiMouseButton_Left ) ||
                                 ImGui::IsMouseDragging( ImGuiMouseButton_Right );
        if ( autoscale_ts_  && ts_hovered  && interacting ) autoscale_ts_  = false;
        if ( autoscale_fft_ && fft_hovered_ && interacting ) autoscale_fft_ = false;
    }
    ts_hovered  = false; // reset; set inside each TS BeginPlot block
    fft_hovered_ = false; // reset; set inside each FFT BeginPlot block

    const ImPlotAxisFlags kAxisFlagsTs  = autoscale_ts_  ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;
    const ImPlotAxisFlags kAxisFlagsFft = autoscale_fft_ ? ImPlotAxisFlags_AutoFit : ImPlotAxisFlags_None;

    // Plot every visible time-series component of one point. The time vector
    // and optional preview window are rebuilt per point.
    auto plotPointSeries = [&]( const TrackedPoint& tp, bool use_point_color, const std::string& sn ) {
        auto tv = lastN( tp.times, hist_window_ );
        const int n = (int)tv.size();
        if ( n < 1 ) return;

        std::vector<float> wfn_prev;
        if ( smooth_preview_ && n > 0 )
            buildWindowFn( wfn_prev, n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
        auto applyWin = [&]( std::vector<float>& v ) {
            for ( int i = 0; i < (int)v.size() && i < (int)wfn_prev.size(); ++i ) v[i] *= wfn_prev[i];
        };

        auto plotComp = [&]( const std::vector<float>& yv, const CompInfo& ci ) {
            if ( (int)yv.size() < n ) return;
            ImPlotSpec _s;
            if ( use_point_color ) {
                // Overlay: per-point color so multiple points are visually distinct
                _s.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.9f );
                std::string lbl = sn + " " + ci.suffix;
                ImPlot::PlotLine( lbl.c_str(), tv.data(), yv.data(), n, _s );
            } else {
                _s.LineColor = ImVec4( ci.col.x, ci.col.y, ci.col.z, 0.9f );
                ImPlot::PlotLine( ci.suffix, tv.data(), yv.data(), n, _s );
            }
        };

        if ( tp.show_abs  ) { auto v = lastN( tp.values_abs, hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[0] ); }
        if ( tp.show_abs2 ) { auto v = sliceAbs2( tp );                           applyWin( v ); plotComp( v, standardComponents()[1] ); }
        if ( tp.show_re   ) { auto v = lastN( tp.values_re,  hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[2] ); }
        if ( tp.show_im   ) { auto v = lastN( tp.values_im,  hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[3] ); }
        if ( tp.show_arg  ) { auto v = lastN( tp.values_arg, hist_window_ ); applyWin( v ); plotComp( v, standardComponents()[4] ); }
    };

    // Plot every enabled FFT component of one point and cache the first
    // plotted spectrum for the peak-analysis window.
    auto plotPointFfts = [&]( const TrackedPoint& tp, int idx, bool use_point_color, const std::string& sn ) {
        const int fft_w = std::min( hist_window_, (int)tp.times.size() );
        auto tv = lastN( tp.times, fft_w );
        const int n = (int)tv.size();
        if ( n < 2 ) return;
        // Use full history for mean_dt so the frequency axis stays stable
        // regardless of how the window slider is positioned.
        float mean_dt = ( tp.times.size() >= 2 )
            ? ( tp.times.back() - tp.times.front() ) / (float)( (int)tp.times.size() - 1 )
            : ( n >= 2 ? ( tv.back() - tv.front() ) / (float)std::max( 1, n - 1 ) : 0.f );

        std::vector<float> wfn_buf;
        const float* wfn_ptr = nullptr;
        if ( apply_smoothing_ && n > 0 ) {
            buildWindowFn( wfn_buf, n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
            wfn_ptr = wfn_buf.data();
        }

        auto absv    = lastN( tp.values_abs, fft_w );
        auto abs2src = absv; for ( auto& x : abs2src ) x *= x;
        auto rev     = lastN( tp.values_re,  fft_w );
        auto imv     = lastN( tp.values_im,  fft_w );
        auto argv    = lastN( tp.values_arg, fft_w );

        // Track the first plotted FFT for peak caching (highest-priority component)
        bool cached = false;
        auto plotSpectrum = [&]( const std::vector<float>& ffreq, const std::vector<float>& fmag, const CompInfo& ci ) {
            ImPlotSpec _s;
            if ( use_point_color ) {
                _s.LineColor = ImVec4( tp.color.x, tp.color.y, tp.color.z, 0.9f );
                std::string lbl = sn + " " + ci.suffix;
                ImPlot::PlotLine( lbl.c_str(), ffreq.data(), fmag.data(), (int)fmag.size(), _s );
            } else {
                _s.LineColor = ImVec4( ci.col.x, ci.col.y, ci.col.z, 0.9f );
                ImPlot::PlotLine( ci.suffix, ffreq.data(), fmag.data(), (int)fmag.size(), _s );
            }
            if ( !cached ) {
                peak_ui_.cache[idx] = { ffreq, fmag, sn, tp.color };
                cached = true;
            }
        };
        auto doFftLine = [&]( bool show, const std::vector<float>& dat, const CompInfo& ci ) {
            if ( !show || (int)dat.size() < 2 ) return;
            std::vector<float> ffreq, fmag;
            computeSpectrum( dat.data(), (int)dat.size(), mean_dt, ffreq, fmag, wfn_ptr );
            if ( fmag.empty() ) return;
            plotSpectrum( ffreq, fmag, ci );
        };
        doFftLine( tp.fft_show_abs,  absv,    standardComponents()[0] );
        doFftLine( tp.fft_show_abs2, abs2src, standardComponents()[1] );
        doFftLine( tp.fft_show_re,   rev,     standardComponents()[2] );
        doFftLine( tp.fft_show_im,   imv,     standardComponents()[3] );
        doFftLine( tp.fft_show_arg,  argv,    standardComponents()[4] );
        if ( tp.fft_show_z && (int)rev.size() >= 2 && (int)imv.size() >= 2 ) {
            std::vector<float> ffreq, fmag;
            computeComplexSpectrum( rev.data(), imv.data(), (int)rev.size(), mean_dt, ffreq, fmag, wfn_ptr );
            if ( !fmag.empty() )
                plotSpectrum( ffreq, fmag, standardComponents()[5] );
        }
        // Annotate detected peaks on the plot
        if ( peak_ui_.show && peak_ui_.cache.count( idx ) ) {
            const auto& c = peak_ui_.cache[idx];
            auto peaks = findSpectralPeaks( c.freq, c.mag, peak_ui_.threshold, peak_ui_.max_peaks );
            for ( auto& [f, a] : peaks ) {
                char ann[32]; std::snprintf( ann, sizeof( ann ), "%.3f", (double)f );
                ImPlot::Annotation( f, a, ImVec4( c.col.x, c.col.y, c.col.z, 1.f ),
                                    ImVec2( 0.f, -6.f ), true, "%s", ann );
            }
        }
    };

    // Peaks toggle button (shared shape between modes)
    auto peaksButton = [&]( const char* id ) {
        const bool was = peak_ui_.show;
        if ( was ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.7f, 0.5f, 0.1f, 0.9f ) );
        if ( ImGui::Button( id ) ) peak_ui_.show = !peak_ui_.show;
        if ( was ) ImGui::PopStyleColor();
    };

    if ( overlay_mode_ ) {
        if ( ImPlot::BeginPlot( "##tev_ts", ImVec2( -1.f, ts_height ) ) ) {
            ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", kAxisFlagsTs );
            ImPlot::SetupAxis( ImAxis_Y1, "Value",     kAxisFlagsTs );
            ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
            if ( ImPlot::IsPlotHovered() ) ts_hovered = true;

            for ( int idx : active )
                plotPointSeries( points[idx], true, shortName( points[idx] ) );
            ImPlot::EndPlot();
        }

        if ( show_fft_ ) {
            peak_ui_.cache.clear();
            if ( ImPlot::BeginPlot( "##tev_fft_ovl", ImVec2( -1.f, fft_height ) ) ) {
                ImPlot::SetupAxis( ImAxis_X1, "Frequency (1/ps)", kAxisFlagsFft );
                ImPlot::SetupAxis( ImAxis_Y1, "|Amplitude|",      kAxisFlagsFft );
                ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
                if ( ImPlot::IsPlotHovered() ) fft_hovered_ = true;

                for ( int idx : active )
                    plotPointFfts( points[idx], idx, true, shortName( points[idx] ) );
                ImPlot::EndPlot();
            }
            peaksButton( "Peaks##tev_pk_ovl" );
            attachTooltip( "Show peak analysis window" );
        }

    // Individual mode
    } else {
        const int   n_active = (int)active.size();
        const float each_ts  = std::max( 60.f, ts_height  / (float)n_active - 4.f );
        const float each_fft = show_fft_
                               ? std::max( 40.f, fft_height / (float)n_active - 4.f )
                               : 0.f;

        for ( int pi = 0; pi < n_active; ++pi ) {
            const int idx = active[pi];
            auto& tp      = points[idx];

            ImGui::PushID( idx );

            {
                char plt_id[32]; std::snprintf( plt_id, sizeof( plt_id ), "##tev_ind_%d", idx );
                if ( ImPlot::BeginPlot( plt_id, ImVec2( -1.f, each_ts ) ) ) {
                    ImPlot::SetupAxis( ImAxis_X1, "Time (ps)",      kAxisFlagsTs );
                    ImPlot::SetupAxis( ImAxis_Y1, tp.label.c_str(), kAxisFlagsTs );
                    ImPlot::SetupAxisFormat( ImAxis_Y1, "%.3e" );
                    if ( ImPlot::IsPlotHovered() ) ts_hovered = true;

                    plotPointSeries( tp, false, {} );
                    ImPlot::EndPlot();
                }
            }

            if ( show_fft_ ) {
                char fft_id[32]; std::snprintf( fft_id, sizeof( fft_id ), "##tev_ifft_%d", idx );
                if ( ImPlot::BeginPlot( fft_id, ImVec2( -1.f, each_fft ) ) ) {
                    ImPlot::SetupAxis( ImAxis_X1, "Frequency (1/ps)", kAxisFlagsFft );
                    ImPlot::SetupAxis( ImAxis_Y1, "|Amplitude|",      kAxisFlagsFft );
                    ImPlot::SetupAxisFormat( ImAxis_Y1, "%.2e" );
                    if ( ImPlot::IsPlotHovered() ) fft_hovered_ = true;

                    plotPointFfts( tp, idx, false, shortName( tp ) );
                    ImPlot::EndPlot();
                }
                char pk_id[32]; std::snprintf( pk_id, sizeof( pk_id ), "Peaks##tev_pk_%d", idx );
                peaksButton( pk_id );
            }

            ImGui::PopID();
        }
    }

    if ( peak_ui_.show )
        renderPeakAnalysisWindow();

    endWindow();
}

void TrackedPointsWindow::renderControlsRow( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    ImGui::Checkbox( "Overlay##tev_ovl", &overlay_mode_ );
    attachTooltip( "All points in one graph (on) vs individual graphs per point (off)" );
    ImGui::SameLine();
    ImGui::Checkbox( "FFT##tev_fft", &show_fft_ );
    attachTooltip( "Show magnitude spectrum below time series\n"
                   "(Hann-windowed radix-2 FFT; assumes ~uniform dt)" );
    ImGui::SameLine();
    if ( ImGui::Button( "Clear All##tev_clr" ) )
        points.clear();
    ImGui::SameLine();
    // Autoscale buttons — highlighted green when active
    {
        const bool was = autoscale_ts_;
        if ( was ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.6f, 0.2f, 0.9f ) );
        if ( ImGui::Button( "Autoscale TS##tev_as_ts" ) ) autoscale_ts_ = !autoscale_ts_;
        if ( was ) ImGui::PopStyleColor();
        attachTooltip( "Autoscale time-series axes (re-enable after manual zoom/pan)" );
    }
    ImGui::SameLine();
    {
        const bool was = autoscale_fft_;
        if ( was ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.6f, 0.2f, 0.9f ) );
        if ( ImGui::Button( "Autoscale FFT##tev_as_fft" ) ) autoscale_fft_ = !autoscale_fft_;
        if ( was ) ImGui::PopStyleColor();
        attachTooltip( "Autoscale FFT axes (re-enable after manual zoom/pan)" );
    }
    ImGui::SameLine();
    {
        const bool was = show_window_fn_;
        if ( was ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.5f, 0.3f, 0.8f, 0.9f ) );
        if ( ImGui::Button( "Window Fn##tev_wfn" ) ) show_window_fn_ = !show_window_fn_;
        if ( was ) ImGui::PopStyleColor();
        attachTooltip( "Show the windowing function panel and apply it to the FFT\n"
                       "(replaces the default Hann window)" );
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Export CSV##tev_exp" ) && !points.empty() ) {
        // Ask for a destination and write there, with the solver parked so the
        // tracked series (fed by the solver thread's display sync) stay stable
        // for the duration of the dialog + write.
        nfdchar_t* out = nullptr;
        nfdfilteritem_t filter = { "CSV", "csv" };
        char def_name[64];
        std::snprintf( def_name, sizeof( def_name ), "tracked_t%d.csv", (int)ctx.system().p.t );
        ScopedSolverPause pause( ctx.solver_ctl );
        if ( NFD_SaveDialog( &out, &filter, 1, nullptr, def_name ) == NFD_OKAY ) {
            exportCsv( ctx, out );
            NFD_FreePath( out );
        }
    }
    attachTooltip( "Write all enabled point time series to CSV" );
}

void TrackedPointsWindow::exportCsv( GuiContext& ctx, const std::string& path ) {
    auto& points = ctx.tracked_points.points;

    FILE* f = std::fopen( path.c_str(), "w" );
    if ( !f ) return;

    std::fprintf( f, "time_ps" );
    for ( auto& tp : points )
        if ( tp.enabled )
            std::fprintf( f, ",%s_abs,%s_re,%s_im,%s_arg",
                          tp.label.c_str(), tp.label.c_str(),
                          tp.label.c_str(), tp.label.c_str() );
    std::fprintf( f, "\n" );
    size_t min_len = 0;
    for ( auto& tp : points )
        if ( tp.enabled && !tp.times.empty() )
            min_len = ( min_len == 0 ) ? tp.times.size()
                                       : std::min( min_len, tp.times.size() );
    const TrackedPoint* ref = nullptr;
    for ( auto& tp : points ) if ( tp.enabled && !tp.times.empty() ) { ref = &tp; break; }
    for ( size_t i = 0; i < min_len; ++i ) {
        std::fprintf( f, "%g", ref ? (double)ref->times[i] : (double)i );
        for ( auto& tp : points ) {
            if ( !tp.enabled ) continue;
            if ( i < tp.times.size() )
                std::fprintf( f, ",%g,%g,%g,%g",
                              (double)tp.values_abs[i], (double)tp.values_re[i],
                              (double)tp.values_im[i],  (double)tp.values_arg[i] );
        }
        std::fprintf( f, "\n" );
    }
    std::fclose( f );
}

void TrackedPointsWindow::renderWindowFnPanel() {
    ImGui::Separator();
    static const char* kWinTypeNames[] = { "Gaussian", "Hann", "Blackman", "Flat" };

    // Controls row: type | sigma (Gaussian only) | power (Gaussian only) | Apply buttons
    ImGui::SetNextItemWidth( 110.f );
    ImGui::Combo( "##tev_wftype", &window_fn_type_, kWinTypeNames, 4 );
    attachTooltip( "Window function shape" );
    if ( window_fn_type_ == 0 ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 130.f );
        ImGui::SliderFloat( "##tev_wfsig", &window_fn_sigma_, 0.05f, 0.99f, "σ=%.2f" );
        attachTooltip( "Gaussian width as fraction of half-window (0.4 = standard)" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 55.f );
        ImGui::InputInt( "##tev_wfpow", &window_fn_power_, 0, 0 );
        window_fn_power_ = std::clamp( window_fn_power_, 1, 20 );
        attachTooltip( "Super-Gaussian order N: exp(-(x²/σ²)^N)\nN=1: standard Gaussian  N≫1: flat-top" );
    }
    ImGui::SameLine();
    {
        const bool on = apply_smoothing_;
        if ( on ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.7f, 0.3f, 0.9f ) );
        if ( ImGui::Button( "Apply Smoothing##tev_wfapp" ) ) apply_smoothing_ = !apply_smoothing_;
        if ( on ) ImGui::PopStyleColor();
        attachTooltip( "Apply this window function to the data before computing the FFT" );
    }
    ImGui::SameLine();
    {
        const bool on = smooth_preview_;
        if ( on ) ImGui::PushStyleColor( ImGuiCol_Button, ImVec4( 0.2f, 0.5f, 0.8f, 0.9f ) );
        if ( ImGui::Button( "Apply to Preview##tev_wfprev" ) ) smooth_preview_ = !smooth_preview_;
        if ( on ) ImGui::PopStyleColor();
        attachTooltip( "Also multiply the time-series plots by the window function" );
    }

    // Preview plot: only the window function shape
    const int wfn_n = std::max( 2, hist_window_ );
    std::vector<float> wfn_curve, wfn_x( wfn_n );
    buildWindowFn( wfn_curve, wfn_n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
    for ( int i = 0; i < wfn_n; ++i ) wfn_x[i] = (float)i;

    if ( ImPlot::BeginPlot( "##tev_wfn_prev", ImVec2( -1.f, 130.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Sample index", ImPlotAxisFlags_None );
        ImPlot::SetupAxis( ImAxis_Y1, "Weight",       ImPlotAxisFlags_None );
        ImPlot::SetupAxisLimits( ImAxis_Y1, -0.05, 1.05, ImGuiCond_Always );
        { ImPlotSpec _s; _s.LineColor = ImVec4( 0.9f, 0.7f, 0.2f, 1.f ); _s.LineWeight = 2.f;
          ImPlot::PlotLine( kWinTypeNames[window_fn_type_],
                            wfn_x.data(), wfn_curve.data(), wfn_n, _s ); }
        ImPlot::EndPlot();
    }
}

void TrackedPointsWindow::renderPointList( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;

    int to_delete = -1;
    for ( int i = 0; i < (int)points.size(); ++i ) {
        auto& tp = points[i];
        ImGui::PushID( i );

        // "Jump To" from a matrix-view crosshair (subplan 02, Task 7): scroll
        // this row into view. Subplan 04 expands the card and flashes its
        // border here; for now a scroll-to is enough for the feature to work.
        // The request is reset once the list has rendered this frame.
        if ( ctx.tracked_points.focus_point_request == i )
            ImGui::SetScrollHereY( 0.5f );

        ImGui::Checkbox( "##tev_en", &tp.enabled );
        ImGui::SameLine();
        {
            float cw[4] = { tp.color.x, tp.color.y, tp.color.z, tp.color.w };
            if ( ImGui::ColorEdit4( "##tpc", cw,
                    ImGuiColorEditFlags_NoInputs | ImGuiColorEditFlags_NoLabel |
                    ImGuiColorEditFlags_NoTooltip ) )
                tp.color = ImVec4( cw[0], cw[1], cw[2], cw[3] );
        }
        ImGui::SameLine();
        ImGui::TextUnformatted( tp.label.c_str() );
        attachTooltip( "x=%.3f  y=%.3f  col=%d  row=%d\n%s\n\nRight-click for options",
                       (double)tp.x_phys, (double)tp.y_phys, tp.col, tp.row,
                       tp.is_complex ? "complex matrix" : "real matrix" );

        // Right-click context menu
        if ( ImGui::BeginPopupContextItem( "##tp_ctx" ) ) {
            if ( ImGui::MenuItem( "Rename..." ) ) {
                rename_idx_ = i;
                std::strncpy( rename_buf_, tp.label.c_str(), sizeof( rename_buf_ ) - 1 );
                rename_buf_[sizeof( rename_buf_ ) - 1] = '\0';
                ImGui::OpenPopup( "Rename Point##tp_ren" );
            }
            if ( ImGui::MenuItem( "Delete" ) )
                to_delete = i;
            if ( ImGui::MenuItem( "Go to pixel" ) ) {
                // Focus the first panel that shows the matrix this point is from
                for ( auto& pan : ctx.panels.panels ) {
                    if ( pan.selected == tp.matrix_idx && pan.image.width > 0 && pan.image.height > 0 ) {
                        // Pan so the tracked pixel is visible
                        const float u = ( tp.col + 0.5f ) / (float)pan.image.width;
                        const float v = ( tp.row + 0.5f ) / (float)pan.image.height;
                        const float uv_sz = std::min( 1.0f / pan.zoom_scale, 1.0f );
                        pan.pan_u = std::clamp( u - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
                        pan.pan_v = std::clamp( v - uv_sz * 0.5f, 0.0f, 1.0f - uv_sz );
                        break;
                    }
                }
            }
            ImGui::EndPopup();

            // Rename popup (opened above)
            if ( rename_idx_ == i && ImGui::BeginPopupModal( "Rename Point##tp_ren", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
                ImGui::SetNextItemWidth( 280.f );
                ImGui::InputText( "##renin", rename_buf_, sizeof( rename_buf_ ) );
                if ( ImGui::Button( "OK##ren_ok" ) ) {
                    points[rename_idx_].label = rename_buf_;
                    rename_idx_ = -1;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::SameLine();
                if ( ImGui::Button( "Cancel##ren_can" ) ) {
                    rename_idx_ = -1;
                    ImGui::CloseCurrentPopup();
                }
                ImGui::EndPopup();
            }
        }

        ImGui::SameLine();
        if ( ImGui::SmallButton( "x##tev_del" ) ) to_delete = i;

        // Time-series component selectors
        ImGui::Indent( 22.f );
        ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[0].col );
        ImGui::Checkbox( "|z|##tc_abs",  &tp.show_abs  );  ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[1].col );
        ImGui::Checkbox( "|z|²##tc_ab2", &tp.show_abs2 );  ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[2].col );
        ImGui::Checkbox( "Re##tc_re",    &tp.show_re   );  ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[3].col );
        ImGui::Checkbox( "Im##tc_im",    &tp.show_im   );  ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[4].col );
        ImGui::Checkbox( "arg##tc_arg",  &tp.show_arg  );  ImGui::PopStyleColor();
        ImGui::Unindent( 22.f );

        // FFT component selectors (only visible when FFT sub-plot is enabled)
        if ( show_fft_ ) {
            ImGui::Indent( 22.f );
            ImGui::TextDisabled( "FFT:" );
            ImGui::SameLine();
            ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[0].col );
            ImGui::Checkbox( "|z|##fft_abs",  &tp.fft_show_abs  );  ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[1].col );
            ImGui::Checkbox( "|z|²##fft_ab2", &tp.fft_show_abs2 );  ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[5].col );
            if ( !tp.is_complex ) ImGui::BeginDisabled();
            ImGui::Checkbox( "z##fft_z", &tp.fft_show_z );
            if ( !tp.is_complex ) ImGui::EndDisabled();
            ImGui::PopStyleColor();
            if ( ImGui::IsItemHovered( ImGuiHoveredFlags_AllowWhenDisabled ) )
                ImGui::SetTooltip( "|FFT(Re + i\xc2\xb7Im)| — complex-input FFT%s",
                                   tp.is_complex ? "" : " (unavailable for real matrices)" );
            ImGui::SameLine();
            ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[2].col );
            ImGui::Checkbox( "Re##fft_re",    &tp.fft_show_re   );  ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[3].col );
            ImGui::Checkbox( "Im##fft_im",    &tp.fft_show_im   );  ImGui::PopStyleColor();
            ImGui::SameLine();
            ImGui::PushStyleColor( ImGuiCol_Text, standardComponents()[4].col );
            ImGui::Checkbox( "arg##fft_arg",  &tp.fft_show_arg  );  ImGui::PopStyleColor();
            ImGui::Unindent( 22.f );
        }

        ImGui::PopID();
    }
    if ( to_delete >= 0 )
        points.erase( points.begin() + to_delete );

    // Consumed by the render loop above (SetScrollHereY on the matching row).
    ctx.tracked_points.focus_point_request = -1;
}

void TrackedPointsWindow::renderPeakAnalysisWindow() {
    ImGui::SetNextWindowSize( ImVec2( 340.f, 260.f ), ImGuiCond_FirstUseEver );
    if ( ImGui::Begin( "Peak Analysis##pk_win", &peak_ui_.show ) ) {
        ImGui::SetNextItemWidth( 180.f );
        ImGui::SliderFloat( "Threshold##pk_thr", &peak_ui_.threshold, 0.01f, 0.5f, "%.2f x max" );
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 60.f );
        ImGui::InputInt( "Max##pk_mx", &peak_ui_.max_peaks, 0, 0 );
        peak_ui_.max_peaks = std::clamp( peak_ui_.max_peaks, 1, 32 );
        ImGui::Separator();
        if ( ImGui::BeginTable( "##pk_tbl", 3,
                ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY ) ) {
            ImGui::TableSetupScrollFreeze( 0, 1 );
            ImGui::TableSetupColumn( "Point" );
            ImGui::TableSetupColumn( "Freq (1/ps)" );
            ImGui::TableSetupColumn( "|Amp|" );
            ImGui::TableHeadersRow();
            for ( auto& [entry_idx, c] : peak_ui_.cache ) {
                auto peaks = findSpectralPeaks( c.freq, c.mag, peak_ui_.threshold, peak_ui_.max_peaks );
                for ( auto& [f, a] : peaks ) {
                    ImGui::TableNextRow();
                    ImGui::TableSetColumnIndex( 0 );
                    ImGui::PushStyleColor( ImGuiCol_Text, c.col );
                    ImGui::TextUnformatted( c.point_name.c_str() );
                    ImGui::PopStyleColor();
                    ImGui::TableSetColumnIndex( 1 ); ImGui::Text( "%.5f", (double)f );
                    ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%.3e", (double)a );
                }
            }
            ImGui::EndTable();
        }
    }
    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
