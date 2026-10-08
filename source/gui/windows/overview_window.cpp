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
#include "system/definition/envelope_registry.hpp"
#include "analysis/analysis_engine.hpp"
#include "analysis/matrix_stats.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/window_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

void EnvelopeHistorySet::build( SystemParameters& sys ) {
    histories.clear();

    // One history per declared temporal envelope slot. The label is the slot
    // name; the amplitude vector is read back from the system's envelope
    // registry in sample().
    const auto& reg = sys.envelope_registry;
    for ( int i : reg.temporalSlots() ) {
        EnvelopeHistory h;
        h.label = reg.slot( (std::size_t)i ).name;
        histories.push_back( std::move( h ) );
    }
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
        PHOENIX::Analysis::envelopeSums( env.temporal_envelope.data(),
                                         env.temporal_envelope.size(),
                                         &val_abs, &val_re, &val_im );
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
        Envelope* env = sys.envelope_registry.envelope( h.label );
        if ( env ) record( h, *env );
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

void MatrixStatsSeries::rebuild( GuiContext& ctx ) {
    entries.clear();
    auto* eng = ctx.analysisEngine();

    // Register a device-reducible stats channel per registry row, but only for
    // the matrices the Overview actually displays while it is open; matrices the
    // solver cannot reduce on device keep engine_idx = -1 and fall back to the
    // display mirror in sample(). registered_ stays false while the window is
    // closed, so the first open re-registers (sample()).
    registered_ = ( eng && ctx.windows.overview.open );
    if ( registered_ ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        for ( int i = 0; i < ctx.matrices.count(); i++ ) {
            MatrixStatsEntry e;
            e.label = ctx.matrices[i].label;
            if ( eng->canStats( ctx.matrices[i].name ) ) {
                PHOENIX::Analysis::MatrixStatsSpec spec;
                spec.matrix = ctx.matrices[i].name;
                spec.tag    = e.label;
                spec.every  = 1;
                e.engine_idx = eng->addStats( spec );
            }
            entries.push_back( std::move( e ) );
        }
        return;
    }

    for ( int i = 0; i < ctx.matrices.count(); i++ ) {
        MatrixStatsEntry e;
        e.label = ctx.matrices[i].label;
        entries.push_back( std::move( e ) );
    }
}

void MatrixStatsSeries::sample( GuiContext& ctx ) {
    if ( entries.empty() ) return;
    // Only the Overview shows these stats: skip the mirror copies/scan entirely
    // while it is closed (E1 subplan 05).
    if ( !ctx.windows.overview.open ) return;
    // First frame after opening (or after a launch with it closed): register the
    // device stats channels for the displayed matrices now.
    if ( !registered_ && ctx.analysisEngine() ) rebuild( ctx );

    auto  lock = ctx.solver_ctl.displayLock();
    auto* eng  = ctx.analysisEngine();
    const float t = (float)ctx.system().p.t;
    const bool mirror_scan = ( ++counter_ % kSampleEvery == 0 );

    const int n = std::min( (int)entries.size(), ctx.matrices.count() );
    for ( int i = 0; i < n; i++ ) {
        auto& e = entries[i];

        // Preferred source: the shared store, sampled on the `stats` channel.
        if ( eng && e.engine_idx >= 0 ) {
            if ( const PHOENIX::Analysis::MatrixStatsSeries* s = eng->statsAt( e.engine_idx ) ) {
                if ( !s->times.empty() ) {
                    // Skip the copy when the store has not appended since last frame.
                    const std::uint64_t v = eng->statsVersion( e.engine_idx );
                    if ( v == e.engine_version ) continue;
                    e.engine_version = v;
                    e.times = s->times; e.max_abs = s->max_abs; e.max_abs2 = s->max_abs2;
                    e.min_re = s->min_re; e.max_re = s->max_re; e.min_im = s->min_im;
                    e.max_im = s->max_im; e.mean_abs = s->mean_abs;
                    const auto trim = []( std::deque<float>& q ) {
                        while ( q.size() > MatrixStatsEntry::kMaxHist ) q.pop_front();
                    };
                    trim( e.times ); trim( e.max_abs ); trim( e.max_abs2 ); trim( e.min_re );
                    trim( e.max_re ); trim( e.min_im ); trim( e.max_im ); trim( e.mean_abs );
                    continue;
                }
            }
        }

        // Fallback: strided scan of the display mirror (bounded cadence).
        if ( !mirror_scan ) continue;
        const auto& desc = ctx.matrices[i];
        if ( !desc.available ) continue;

        PHOENIX::Analysis::MatrixStatsFrame f;
        if ( desc.complex_mat ) {
            const auto& hd = desc.complex_mat->getDisplayData();
            if ( !PHOENIX::Analysis::scanMatrixStats( hd.data(), nullptr, hd.size(), f ) ) continue;
        } else if ( desc.real_mat ) {
            const auto& hd = desc.real_mat->getDisplayData();
            if ( !PHOENIX::Analysis::scanMatrixStats( nullptr, hd.data(), hd.size(), f ) ) continue;
        } else { continue; }

        e.times.push_back( t );
        e.max_abs.push_back( (float)f.max_abs );
        e.max_abs2.push_back( (float)f.max_abs2 );
        e.min_re.push_back( (float)f.min_re );
        e.max_re.push_back( (float)f.max_re );
        e.min_im.push_back( (float)f.min_im );
        e.max_im.push_back( (float)f.max_im );
        e.mean_abs.push_back( (float)f.mean_abs );

        const auto trim = []( std::deque<float>& q ) {
            while ( q.size() > MatrixStatsEntry::kMaxHist ) q.pop_front();
        };
        trim( e.times );    trim( e.max_abs );   trim( e.max_abs2 );
        trim( e.min_re );   trim( e.max_re );    trim( e.min_im );
        trim( e.max_im );   trim( e.mean_abs );
    }
}

void OverviewWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 620, 540 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Overview##ovw", &open );

    tabBar( ctx, "##ovw_tabs", tabs( ctx ) );

    endWindow();
}

std::vector<TabPage> OverviewWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    // Labels keep their "##id" suffixes so the ImGui tab item IDs are unchanged.
    return {
        { "Envelopes##ovw_env", [this]( GuiContext& c ) { renderEnvelopes( c ); } },
        { "Panels##ovw_pan",    [this]( GuiContext& c ) { renderPanels( c ); } },
        { "Matrices##ovw_mat",  [this]( GuiContext& c ) { renderMatrices( c ); } },
    };
}

void OverviewWindow::renderEnvelopes( GuiContext& ctx ) {
    auto& histories = ctx.env_histories.histories;
    if ( histories.empty() ) {
        ImGui::TextDisabled( "No time-dependent envelopes detected." );
        return;
    }

    // Shared ring-buffer capacity + memory readout.
    // Every envelope history shares one retained cap; each still owns its own
    // display-window slider below (a distinct feature). No hard ceiling on cap.
    int& cap = ctx.env_histories.max_hist;
    auto body_cap = [&]() {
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
    };

    // --- collapsed control group (bubble toolbar) ----------------------------
    toolbarBubbleBarBegin( ToolbarExpandMode::InlineOriginal );
    auto item = [&]( const char* name, bool* flag, const char* icon, const char* label, auto&& body ) {
        if ( !*flag ) {
            if ( toolbarBubble( icon, label ) ) *flag = true;
        } else {
            toolbarCard( icon, name );
            body();
            if ( toolbarCardEnd() ) *flag = false;
        }
    };
    item( "Capacity", &card_cap_, ICON_DATABASE, "Capacity##bb_ovw_cap", body_cap );
    toolbarBubbleBarEnd();

    // Draggable divider: the capacity controls stay pinned above, the history
    // list below scrolls in its own resizable pane.
    const float list_max  = std::max( 60.f, ImGui::GetContentRegionAvail().y - 8.f );
    float       list_pane = ( list_h_ > 0.f ) ? list_h_ : list_max;
    if ( draggableSplitterV( "##ovw_env_split", list_pane, 60.f, list_max, /*pane_below=*/true ) )
        list_h_ = list_pane;
    ImGui::BeginChild( "##ovw_env_list", ImVec2( 0.f, list_pane ), ImGuiChildFlags_None );

    // Canonical component colours (|z|, Re, Im) so the legend text and the
    // envelope curves can never drift from the shared component table.
    const auto comps = standardComponents();

    for ( auto& h : histories ) {
        if ( h.values.empty() ) continue;

        const int eff_cap = std::max( 10, cap );
        h.hist_window = std::clamp( h.hist_window, 10, eff_cap );
        const int env_total  = (int)h.values.size();
        const int env_window = std::min( h.hist_window, env_total );
        const int env_offset = env_total - env_window;
        (void)histWindowSlider( ( "##hw_env_" + h.label ).c_str(), h.hist_window, 10, eff_cap );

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
        ImGui::PushStyleColor( ImGuiCol_Text, comps[CompAbs].col );
        ImGui::Text( "abs" );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, comps[CompRe].col );
        ImGui::Text( "re" );
        ImGui::PopStyleColor();
        ImGui::SameLine();
        ImGui::PushStyleColor( ImGuiCol_Text, comps[CompIm].col );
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
            { ImPlotSpec _s; _s.LineColor = comps[CompAbs].col;
              ImPlot::PlotLine( ( "abs##" + h.label ).c_str(), t_v.data(), abs_v.data(), n, _s ); }
            if ( !re_v.empty() ) {
                ImPlotSpec _s; _s.LineColor = comps[CompRe].col;
                ImPlot::PlotLine( ( "re##" + h.label ).c_str(), t_v.data(), re_v.data(), n, _s );
            }
            if ( !im_v.empty() ) {
                ImPlotSpec _s; _s.LineColor = comps[CompIm].col;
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

    ImGui::EndChild();
}

void OverviewWindow::renderPanels( GuiContext& ctx ) {
    auto body_win = [&]() {
        (void)histWindowSlider( "##hw_plots", hist_window_, 10, MatrixPanel::kMaxHist );
        attachTooltip( "Number of history samples to display for all panels" );
    };

    // --- collapsed control group (bubble toolbar) ----------------------------
    toolbarBubbleBarBegin( ToolbarExpandMode::InlineOriginal );
    auto item = [&]( const char* name, bool* flag, const char* icon, const char* label, auto&& body ) {
        if ( !*flag ) {
            if ( toolbarBubble( icon, label ) ) *flag = true;
        } else {
            toolbarCard( icon, name );
            body();
            if ( toolbarCardEnd() ) *flag = false;
        }
    };
    item( "Window", &card_win_, ICON_CHART_SIMPLE, "Window##bb_ovw_win", body_win );
    toolbarBubbleBarEnd();

    // Draggable divider: controls pinned above, the panel list scrolls below.
    const float list_max  = std::max( 60.f, ImGui::GetContentRegionAvail().y - 8.f );
    float       list_pane = ( list_h_ > 0.f ) ? list_h_ : list_max;
    if ( draggableSplitterV( "##ovw_pan_split", list_pane, 60.f, list_max, /*pane_below=*/true ) )
        list_h_ = list_pane;
    ImGui::BeginChild( "##ovw_pan_list", ImVec2( 0.f, list_pane ), ImGuiChildFlags_None );

    const auto comps = standardComponents(); // canonical series colours (|z| …)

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
            { ImPlotSpec _s; _s.LineColor = comps[CompAbs].col;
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

    ImGui::EndChild();
}

void OverviewWindow::renderMatrices( GuiContext& ctx ) {
    if ( ctx.matrix_stats.entries.empty() ) {
        ImGui::TextDisabled( "No matrices available." );
        return;
    }

    auto body_hist = [&]() {
        (void)toggleChip( "Show histories##ovw_hist", show_matrix_history_, Theme::accent() );
        attachTooltip( "Draw a max-|z| history mini-plot under each matrix row" );
        if ( show_matrix_history_ ) {
            ImGui::SameLine();
            // inlineInt needs an int field, but the layout field stays float; edit a
            // copy and write it back, clamping to [16, kMaxHist] as the old slider did.
            int window_samples = (int)matrix_hist_window_;
            if ( inlineInt( "Window", "##ovw_mwin", &window_samples, 16,
                            (int)MatrixStatsEntry::kMaxHist, 160.f, "window %d" ) )
                matrix_hist_window_ =
                    (float)std::clamp( window_samples, 16, (int)MatrixStatsEntry::kMaxHist );
        }
    };

    // --- collapsed control group (bubble toolbar) ----------------------------
    toolbarBubbleBarBegin( ToolbarExpandMode::InlineOriginal );
    auto item = [&]( const char* name, bool* flag, const char* icon, const char* label, auto&& body ) {
        if ( !*flag ) {
            if ( toolbarBubble( icon, label ) ) *flag = true;
        } else {
            toolbarCard( icon, name );
            body();
            if ( toolbarCardEnd() ) *flag = false;
        }
    };
    item( "History", &card_hist_, ICON_CHART_LINE, "History##bb_ovw_hist", body_hist );
    toolbarBubbleBarEnd();

    // Draggable divider: the controls stay pinned above, the matrix rows scroll
    // in their own resizable pane.
    const float list_max  = std::max( 60.f, ImGui::GetContentRegionAvail().y - 8.f );
    float       list_pane = ( list_h_ > 0.f ) ? list_h_ : list_max;
    if ( draggableSplitterV( "##ovw_mat_split", list_pane, 60.f, list_max, /*pane_below=*/true ) )
        list_h_ = list_pane;
    ImGui::BeginChild( "##ovw_mat_list", ImVec2( 0.f, list_pane ), ImGuiChildFlags_None );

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

    ImGui::EndChild();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
