#ifdef SFML_RENDER

#include "gui/windows/overview_window.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "system/envelope.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

// ---- Envelope histories (moved from the retired "Envelope Temporal" window) ----

void EnvelopeHistorySet::build( SystemParameters& sys ) {
    histories.clear();
    if ( sys.use_pumps )
        histories.push_back( { "pump",      {}, {} } );
    if ( sys.use_pulses )
        histories.push_back( { "pulse",     {}, {} } );
    if ( sys.use_potentials )
        histories.push_back( { "potential", {}, {} } );
}

void EnvelopeHistorySet::sample( SystemParameters& sys, SolverControl& ctl ) {
    const float t = (float)sys.p.t;

    // temporal_envelope is rewritten by the solver thread every iteration
    // (updateTemporal). Resizing only happens under ScopedSolverPause (apply/
    // startup), so guarding the read with the display mutex prevents torn reads.
    auto lock = ctl.displayLock();

    const size_t cap = (size_t)std::max( 10, max_hist );

    auto record = [&]( EnvelopeHistory& h, const Envelope& env ) {
        if ( env.temporal_envelope.empty() ) return;
        float val_abs = 0.0f, val_re = 0.0f, val_im = 0.0f;
        for ( const auto& v : env.temporal_envelope ) {
            val_abs += (float)std::sqrt( (double)Math::abs2( v ) );
            val_re  += (float)Math::real( v );
            val_im  += (float)Math::imag( v );
        }
        h.times.push_back( t );
        h.values.push_back( val_abs );
        h.values_re.push_back( val_re );
        h.values_im.push_back( val_im );
        trimFront( h.times,     cap );
        trimFront( h.values,    cap );
        trimFront( h.values_re, cap );
        trimFront( h.values_im, cap );
    };

    for ( auto& h : histories ) {
        if      ( h.label == "pump"      ) record( h, sys.pump );
        else if ( h.label == "pulse"     ) record( h, sys.pulse );
        else if ( h.label == "potential" ) record( h, sys.potential );
    }
}

void EnvelopeHistorySet::trimTo( int cap ) {
    const size_t c = (size_t)std::max( 10, cap );
    for ( auto& h : histories ) {
        trimFront( h.times,     c );
        trimFront( h.values,    c );
        trimFront( h.values_re, c );
        trimFront( h.values_im, c );
    }
}

// ---- Matrix stats ----

void MatrixStatsSeries::rebuild( GuiContext& ctx ) {
    entries.clear();
    for ( int i = 0; i < ctx.matrices.count(); i++ ) {
        MatrixStatsEntry e;
        e.label = ctx.matrices[i].label;
        entries.push_back( std::move( e ) );
    }
}

void MatrixStatsSeries::sample( GuiContext& ctx ) {
    if ( entries.empty() ) return;
    if ( ++counter_ % kSampleEvery != 0 ) return;

    const float t = (float)ctx.system().p.t;
    // Host mirrors are written by the solver thread under display_mutex.
    auto lock = ctx.solver_ctl.displayLock();

    const int n = std::min( (int)entries.size(), ctx.matrices.count() );
    for ( int i = 0; i < n; i++ ) {
        const auto& desc = ctx.matrices[i];
        auto&       e    = entries[i];
        if ( !desc.available ) continue;

        double max_abs = 0.0, max_abs2 = 0.0, min_re = 0.0, max_re = 0.0;
        double min_im = 0.0, max_im = 0.0, sum_abs = 0.0;
        size_t cnt = 0;
        bool   first = true;
        auto   visit = [&]( double re, double im ) {
            const double a2 = re * re + im * im;
            const double a  = std::sqrt( a2 );
            if ( first ) {
                max_abs = a; max_abs2 = a2; min_re = max_re = re; min_im = max_im = im;
                first = false;
            } else {
                max_abs  = std::max( max_abs,  a );
                max_abs2 = std::max( max_abs2, a2 );
                min_re   = std::min( min_re, re );   max_re = std::max( max_re, re );
                min_im   = std::min( min_im, im );   max_im = std::max( max_im, im );
            }
            sum_abs += a;
            ++cnt;
        };
        // Strided scan so big grids stay cheap (~128^2 samples per matrix).
        if ( desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getDisplayData();
            const size_t n  = hd.size();
            const size_t st = std::max<size_t>( 1, n / ( 128u * 128u ) );
            for ( size_t k = 0; k < n; k += st )
                visit( (double)Math::real( hd[k] ), (double)Math::imag( hd[k] ) );
        } else if ( desc.real_mat ) {
            const auto& hd = desc.real_mat->getDisplayData();
            const size_t n  = hd.size();
            const size_t st = std::max<size_t>( 1, n / ( 128u * 128u ) );
            for ( size_t k = 0; k < n; k += st )
                visit( (double)hd[k], 0.0 );
        }
        if ( cnt == 0 ) continue;

        e.times.push_back( t );
        e.max_abs.push_back( (float)max_abs );
        e.max_abs2.push_back( (float)max_abs2 );
        e.min_re.push_back( (float)min_re );
        e.max_re.push_back( (float)max_re );
        e.min_im.push_back( (float)min_im );
        e.max_im.push_back( (float)max_im );
        e.mean_abs.push_back( (float)( sum_abs / (double)cnt ) );

        const auto trim = []( std::deque<float>& q ) {
            while ( q.size() > MatrixStatsEntry::kMaxHist ) q.pop_front();
        };
        trim( e.times );    trim( e.max_abs );   trim( e.max_abs2 );
        trim( e.min_re );   trim( e.max_re );    trim( e.min_im );
        trim( e.max_im );   trim( e.mean_abs );
    }
}

// ---- Overview window ----

void OverviewWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 620, 540 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Overview##ovw", &open );

    if ( ImGui::BeginTabBar( "##ovw_tabs" ) ) {
        if ( ImGui::BeginTabItem( "Envelopes##ovw_env" ) ) {
            renderEnvelopes( ctx );
            ImGui::EndTabItem();
        }
        if ( ImGui::BeginTabItem( "Panels##ovw_pan" ) ) {
            renderPanels( ctx );
            ImGui::EndTabItem();
        }
        if ( ImGui::BeginTabItem( "Matrices##ovw_mat" ) ) {
            renderMatrices( ctx );
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    endWindow();
}

void OverviewWindow::renderEnvelopes( GuiContext& ctx ) {
    auto& histories = ctx.env_histories.histories;
    if ( histories.empty() ) {
        ImGui::TextDisabled( "No time-dependent envelopes detected." );
        return;
    }

    // ---- Shared ring-buffer capacity + memory readout (plan 07 / D-A2-17) ----
    // Every envelope history shares one retained cap; each still owns its own
    // display-window slider below (a distinct feature). No hard ceiling on cap.
    int& cap = ctx.env_histories.max_hist;
    {
        const int old_cap = cap;
        ImGui::PushID( "env_cap" );
        const bool cap_changed = bufferCapRow( cap );
        ImGui::PopID();

        size_t bytes = 0, samples_used = 0;
        for ( const auto& h : histories ) {
            bytes += ( h.times.size() + h.values.size() + h.values_re.size() + h.values_im.size() )
                     * sizeof( float );
            if ( samples_used == 0 && !h.values.empty() ) samples_used = h.values.size();
        }
        ImGui::TextDisabled( "%s",
                             bufferMemoryText( samples_used, bytes, std::max( 10, cap ) ).c_str() );

        // Shrink under the display lock — a paused solver otherwise keeps the
        // oversized deques until the next sample() push (same rule the Time
        // Evolution window's trimHistoryLocked follows).
        if ( cap_changed && cap < old_cap ) {
            auto lock = ctx.solver_ctl.displayLock();
            ctx.env_histories.trimTo( cap );
        }
        ImGui::Separator();
    }

    for ( auto& h : histories ) {
        if ( h.values.empty() ) continue;

        const int eff_cap = std::max( 10, cap );
        h.hist_window = std::clamp( h.hist_window, 10, eff_cap );
        const int env_total  = (int)h.values.size();
        const int env_window = std::min( h.hist_window, env_total );
        const int env_offset = env_total - env_window;
        histWindowSlider( ( "##hw_env_" + h.label ).c_str(), h.hist_window, 10, eff_cap );

        std::vector<float> abs_v( h.values.begin()    + env_offset, h.values.end()    );
        std::vector<float> re_v ( h.values_re.begin() + env_offset, h.values_re.end() );
        std::vector<float> im_v ( h.values_im.begin() + env_offset, h.values_im.end() );
        const int n = (int)abs_v.size();

        float gmin = *std::min_element( abs_v.begin(), abs_v.end() );
        float gmax = *std::max_element( abs_v.begin(), abs_v.end() );
        if ( !re_v.empty() ) {
            gmin = std::min( gmin, *std::min_element( re_v.begin(), re_v.end() ) );
            gmax = std::max( gmax, *std::max_element( re_v.begin(), re_v.end() ) );
        }
        if ( !im_v.empty() ) {
            gmin = std::min( gmin, *std::min_element( im_v.begin(), im_v.end() ) );
            gmax = std::max( gmax, *std::max_element( im_v.begin(), im_v.end() ) );
        }
        if ( gmax - gmin < 1e-30f ) gmax = gmin + 1e-30f;

        ImGui::Text( "%s:", h.label.c_str() );
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 1.f, 1.f, 1.f, 1.f ) );
        ImGui::Text( "abs" );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 0.3f, 1.f, 0.3f, 1.f ) );
        ImGui::Text( "re" );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, ImVec4( 1.f, 0.5f, 0.1f, 1.f ) );
        ImGui::Text( "im" );
        ImGui::PopStyleColor();

        char overlay[64];
        snprintf( overlay, sizeof( overlay ), "abs=%.3e", abs_v.back() );
        ImGui::TextUnformatted( overlay );

        std::vector<float> t_v( h.times.begin() + env_offset, h.times.end() );
        const float  t_lo  = t_v.empty() ? 0.f : t_v.front();
        const float  t_hi  = t_v.empty() ? 1.f : t_v.back();
        const double t_now = (double)ctx.system().p.t;

        const std::string plot_id = "##env_plot_" + h.label;
        if ( ImPlot::BeginPlot( plot_id.c_str(), ImVec2( -1, 80 ),
                                ImPlotFlags_NoTitle | ImPlotFlags_NoLegend | ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect ) ) {
            ImPlot::SetupAxes( "t (ps)", nullptr, ImPlotAxisFlags_None, ImPlotAxisFlags_NoDecorations );
            ImPlot::SetupAxisLimits( ImAxis_X1, t_lo, t_hi, ImPlotCond_Always );
            ImPlot::SetupAxisLimits( ImAxis_Y1, gmin, gmax, ImPlotCond_Always );
            { ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 1.f );
              ImPlot::PlotLine( ( "abs##" + h.label ).c_str(), t_v.data(), abs_v.data(), n, _s ); }
            if ( !re_v.empty() ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.3f, 1.f, 0.3f, 1.f );
                ImPlot::PlotLine( ( "re##" + h.label ).c_str(), t_v.data(), re_v.data(), n, _s );
            }
            if ( !im_v.empty() ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 0.5f, 0.1f, 1.f );
                ImPlot::PlotLine( ( "im##" + h.label ).c_str(), t_v.data(), im_v.data(), n, _s );
            }
            if ( t_now >= t_lo && t_now <= t_hi ) {
                const double now_d = t_now;
                ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 0.f, 0.7f ); _s.LineWeight = 1.f;
                ImPlot::PlotInfLines( ( "##now_" + h.label ).c_str(), &now_d, 1, _s );
            }
            ImPlot::EndPlot();
        }

        ImGui::Separator();
    }
}

void OverviewWindow::renderPanels( GuiContext& ctx ) {
    histWindowSlider( "##hw_plots", hist_window_, 10, MatrixPanel::kMaxHist );
    attachTooltip( "Number of history samples to display for all panels" );
    ImGui::Separator();

    int shown = 0;
    for ( auto& p : ctx.panels.panels ) {
        if ( p.hist_max.empty() ) continue;
        ++shown;
        const auto maxv = lastN( p.hist_max, (size_t)hist_window_ );
        const auto minv = lastN( p.hist_min, (size_t)hist_window_ );
        char overlay[96];
        if ( minv.size() == maxv.size() && !minv.empty() )
            snprintf( overlay, sizeof( overlay ), "max=%.3e  min=%.3e", maxv.back(), minv.back() );
        else
            snprintf( overlay, sizeof( overlay ), "max=%.3e", maxv.back() );
        ImGui::Text( "%s  %s", stripImGuiId( p.title ).c_str(), overlay );
        const std::string plt_id = "##plt_" + p.title;
        if ( ImPlot::BeginPlot( plt_id.c_str(), ImVec2( -1, 55 ),
                                ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                                ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect ) ) {
            ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_AutoFit );
            { ImPlotSpec _s; _s.LineColor = ImVec4( 1.f, 1.f, 1.f, 1.f );
              ImPlot::PlotLine( ( "##plt_max_" + p.title ).c_str(), maxv.data(), (int)maxv.size(), 1.0, 0.0, _s ); }
            if ( minv.size() == maxv.size() ) {
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.6f, 0.6f, 0.9f, 1.f );
                ImPlot::PlotLine( ( "##plt_min_" + p.title ).c_str(), minv.data(), (int)minv.size(), 1.0, 0.0, _s );
            }
            ImPlot::EndPlot();
        }
        ImGui::Separator();
    }
    if ( shown == 0 )
        ImGui::TextDisabled( "No open panels with history yet." );
}

void OverviewWindow::renderMatrices( GuiContext& ctx ) {
    if ( ctx.matrix_stats.entries.empty() ) {
        ImGui::TextDisabled( "No matrices available." );
        return;
    }

    ImGui::Checkbox( "Show histories##ovw_hist", &show_matrix_history_ );
    attachTooltip( "Draw a max-|z| history mini-plot under each matrix row" );
    if ( show_matrix_history_ ) {
        ImGui::SameLine();
        ImGui::SetNextItemWidth( 160.f );
        ImGui::SliderFloat( "##ovw_mwin", &matrix_hist_window_, 16.f,
                            (float)MatrixStatsEntry::kMaxHist, "window %.0f" );
    }
    ImGui::Separator();

    const int shown_max = std::min( (int)ctx.matrix_stats.entries.size(), ctx.matrices.count() );
    for ( int i = 0; i < shown_max; i++ ) {
        const auto& e = ctx.matrix_stats.entries[i];

        if ( e.max_abs.empty() ) {
            ImGui::TextDisabled( "%s  n/a", e.label.c_str() );
            continue;
        }
        char line[160];
        snprintf( line, sizeof( line ),
                  "%s  |z|max=%.3e  |z|²max=%.3e  Re[%.3e, %.3e]  Im[%.3e, %.3e]  mean=%.3e",
                  e.label.c_str(), e.max_abs.back(), e.max_abs2.back(),
                  e.min_re.back(), e.max_re.back(), e.min_im.back(), e.max_im.back(),
                  e.mean_abs.back() );
        ImGui::TextUnformatted( line );

        if ( show_matrix_history_ ) {
            const int n_win = std::min( (int)matrix_hist_window_, (int)e.max_abs.size() );
            const auto hv   = lastN( e.max_abs, (size_t)n_win );
            const std::string plt_id = "##mstat_" + e.label;
            if ( ImPlot::BeginPlot( plt_id.c_str(), ImVec2( -1, 45 ),
                                    ImPlotFlags_NoTitle | ImPlotFlags_NoLegend |
                                    ImPlotFlags_NoMouseText | ImPlotFlags_NoBoxSelect ) ) {
                ImPlot::SetupAxes( nullptr, nullptr, ImPlotAxisFlags_NoDecorations, ImPlotAxisFlags_NoDecorations | ImPlotAxisFlags_AutoFit );
                ImPlotSpec _s; _s.LineColor = ImVec4( 0.3f, 0.9f, 0.7f, 1.f );
                ImPlot::PlotLine( "##mstat_hm", hv.data(), (int)hv.size(), 1.0, 0.0, _s );
                ImPlot::EndPlot();
            }
        }
    }
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
