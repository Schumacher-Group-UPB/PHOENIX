#ifdef SFML_RENDER

#include "gui/windows/dt_schedule_window.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include "imgui.h"
#include "implot.h"
#include "system/system_parameters.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui {

namespace {

// The registry key of the schedule; one lookup shared by load + commit.
constexpr const char* kScheduleKey = "--dt-adaptive";

// Sort on the full (trigger, dt) pair so ties are deterministic and match
// system_initialization.cpp (the CLI parser sorts the same way).
void sortSchedule( std::vector<std::pair<Type::real, Type::real>>& v ) {
    std::sort( v.begin(), v.end(), []( const auto& a, const auto& b ) {
        if ( a.first != b.first ) return a.first < b.first;
        return a.second < b.second;
    } );
}

} // namespace

void DtScheduleWindow::loadFromSystem( SystemParameters& sys ) {
    edit_.clear();
    if ( const ParameterDescriptor* d = findParameter( kScheduleKey ) ) {
        if ( d->get ) {
            const ParamValue cur = d->get( sys );
            if ( const auto* s = std::get_if<std::string>( &cur ) )
                edit_ = decodeDtSchedule( *s );
        }
    }
    sortSchedule( edit_ );
    selected_ = -1;
    synced_   = true;
}

void DtScheduleWindow::commit( GuiContext& ctx ) {
    auto& sys = ctx.system();

    const ParameterDescriptor* d = findParameter( kScheduleKey );
    if ( !d || !d->set ) return;

    sortSchedule( edit_ );

    const std::string encoded = encodeDtSchedule( edit_ );

    // Same apply path as the Parameters window: registry setter under a solver
    // pause (a no-op without a solver), debounced dirty marker so a drag does
    // not trigger a recompile per frame, then record the change on the timeline.
    {
        ScopedSolverPause pause( ctx.solver_ctl );
        d->set( sys, ParamValue{ encoded } );
        ctx.solver_ctl.markParametersDirtyDebounced();
        ctx.timeline_recorder.record( EventCategory::Parameter, d->cli_key ? d->cli_key : "",
                                      encoded, sys.iteration, sys.p.t );
    }
}

void DtScheduleWindow::render( GuiContext& ctx ) {
    if ( !open ) {
        was_open_ = false;
        return;
    }

    auto& sys = ctx.system();

    // Seed on first use and on each fresh open: the live value may have changed
    // (config load, Revert to Default) while the window was closed.
    if ( !synced_ || !was_open_ ) {
        loadFromSystem( sys );
        was_open_ = true;
    }

    ImGui::SetNextWindowSize( ImVec2( 760, 520 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowSizeConstraints( ImVec2( 440, 300 ), ImVec2( 10000, 10000 ) );
    if ( !beginWindow( ctx, "\xCE\x94t Schedule##dtsched", &open ) ) {
        endWindow();
        return;
    }

    bool changed = false;

    // --- actions -------------------------------------------------------------
    if ( ghostButton( "Add point##dtadd" ) ) {
        // New point at the current simulation time, inheriting the dt in force
        // there (never a stray (0,0) that would jump to the top after sorting).
        const Type::real t_new = (Type::real)sys.p.t;
        Type::real       dt_new = (Type::real)( sys.base_dt > 0.0 ? sys.base_dt : sys.p.dt );
        for ( const auto& e : edit_ )
            if ( e.first <= t_new ) dt_new = e.second;
        edit_.emplace_back( t_new, dt_new );
        selected_ = (int)edit_.size() - 1;
        changed   = true;
    }
    attachTooltip( "Add a trigger at the current simulation time (t = %.5g ps),\n"
                   "inheriting the \xCE\x94t in force there.", (double)sys.p.t );

    ImGui::SameLine();
    if ( ghostButton( "Load current##dtload" ) )
        loadFromSystem( sys );
    attachTooltip( "Discard the editor buffer and re-read the applied schedule." );

    ImGui::SameLine();
    if ( dangerButton( "Clear##dtclear" ) ) {
        edit_.clear();
        selected_ = -1;
        changed   = true;
    }
    attachTooltip( "Remove every trigger (the solver then keeps its un-scheduled \xCE\x94t)." );

    ImGui::SameLine();
    if ( ghostButton( "Reset view##dtfit" ) )
        fit_next_ = true;
    attachTooltip( "Re-fit the timeline axes (left-double-click adds a point,\n"
                   "middle-double-click also fits)." );

    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if ( edit_.empty() ) {
        ImGui::TextDisabled( "no triggers" );
    } else {
        Type::real dt_lo = edit_.front().second, dt_hi = edit_.front().second;
        for ( const auto& e : edit_ ) {
            dt_lo = std::min( dt_lo, e.second );
            dt_hi = std::max( dt_hi, e.second );
        }
        ImGui::TextDisabled( "%zu point%s  \xc2\xb7  \xCE\x94t %.4g .. %.4g ps", edit_.size(),
                             edit_.size() == 1 ? "" : "s", (double)dt_lo, (double)dt_hi );
    }

    // --- timeline ------------------------------------------------------------
    const double t_now = (double)sys.p.t;

    double x_hi = std::max<double>( (double)sys.t_max, t_now );
    if ( !edit_.empty() ) x_hi = std::max( x_hi, (double)edit_.back().first );
    if ( x_hi <= 0.0 ) x_hi = 1.0;
    x_hi *= 1.05;

    double y_hi = std::max<double>( (double)( sys.base_dt > 0.0 ? sys.base_dt : sys.p.dt ), 1e-9 );
    for ( const auto& e : edit_ ) y_hi = std::max( y_hi, (double)e.second );
    y_hi *= 1.15;

    const float plot_h = std::max( 180.f, ImGui::GetContentRegionAvail().y * 0.5f );

    // Free the left-double-click binding so it can add a point; middle-double
    // click still fits. Restored unconditionally right after the plot.
    ImPlotInputMap&          imap      = ImPlot::GetInputMap();
    const ImGuiMouseButton   saved_fit = imap.Fit;
    imap.Fit                            = ImGuiMouseButton_Middle;

    const ImPlotCond lim_cond = fit_next_ ? ImPlotCond_Always : ImPlotCond_Once;
    fit_next_                 = false;

    ImPlotPoint ctx_pt{ 0.0, 0.0 };
    bool        open_ctx   = false;
    int         hover_pt   = -1;
    int         erase_idx  = -1;
    bool        add_here   = false;

    if ( ImPlot::BeginPlot( "##dtsched_plot", ImVec2( -1.f, plot_h ), ImPlotFlags_NoTitle ) ) {
        ImPlot::SetupAxes( "time (ps)", "\xCE\x94t (ps)" );
        ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, x_hi, lim_cond );
        ImPlot::SetupAxisLimits( ImAxis_Y1, 0.0, y_hi, lim_cond );

        // Grey band = the part of the schedule the solver cursor has passed
        // (only strictly-future triggers can take effect this run).
        if ( t_now > 0.0 ) {
            const ImVec2 pos = ImPlot::GetPlotPos();
            const ImVec2 sz  = ImPlot::GetPlotSize();
            const float  xn  = ImPlot::PlotToPixels( std::min( t_now, x_hi ), 0.0 ).x;
            ImGui::GetWindowDrawList()->AddRectFilled(
                pos, ImVec2( xn, pos.y + sz.y ), IM_COL32( 150, 150, 150, 30 ) );
        }

        // Staircase: hold each dt until the next trigger, starting at t=0 with
        // the un-scheduled (base) dt.
        {
            std::vector<double> xs, ys;
            const double        base = (double)( sys.base_dt > 0.0 ? sys.base_dt : sys.p.dt );
            double              cur  = base;
            xs.push_back( 0.0 );
            ys.push_back( cur );
            for ( const auto& e : edit_ ) {
                xs.push_back( (double)e.first );
                ys.push_back( cur );
                cur = (double)e.second;
                xs.push_back( (double)e.first );
                ys.push_back( cur );
            }
            xs.push_back( x_hi );
            ys.push_back( cur );

            ImPlotSpec spec;
            spec.LineColor  = Theme::accent();
            spec.LineWeight = 2.0f;
            ImPlot::PlotLine( "schedule", xs.data(), ys.data(), (int)xs.size(), spec );
        }

        // Un-scheduled (base) dt reference line.
        {
            double base = (double)( sys.base_dt > 0.0 ? sys.base_dt : sys.p.dt );
            ImPlotSpec spec;
            spec.LineColor  = Theme::withAlpha( Theme::textDim(), 0.7f );
            spec.LineWeight = 1.0f;
            spec.Flags      = ImPlotInfLinesFlags_Horizontal;
            ImPlot::PlotInfLines( "base \xCE\x94t", &base, 1, spec );
        }

        // Current simulation time.
        {
            double t_n = t_now;
            ImPlotSpec spec;
            spec.LineColor  = ImVec4( 1.f, 0.2f, 0.2f, 0.9f );
            spec.LineWeight = 1.5f;
            ImPlot::PlotInfLines( "t_now", &t_n, 1, spec );
        }

        // Draggable handles. ImPlot draws the marker itself.
        for ( int i = 0; i < (int)edit_.size(); ++i ) {
            double px = (double)edit_[i].first;
            double py = (double)edit_[i].second;

            const bool passed = px < t_now;
            ImVec4     col    = passed ? ImVec4( 0.55f, 0.55f, 0.58f, 0.9f ) : Theme::accent();
            if ( i == selected_ ) col = ImVec4( 0.30f, 0.80f, 1.0f, 1.0f );

            if ( ImPlot::DragPoint( i, &px, &py, col, ( i == selected_ ) ? 6.f : 5.f,
                                    ImPlotDragToolFlags_NoCursors ) ) {
                edit_[i].first  = (Type::real)std::max( 0.0, px );
                edit_[i].second = (Type::real)std::max( 0.0, py );
                selected_       = i;
                changed         = true;
            }
        }

        // Pixel-space hit test for click/right-click handling.
        if ( ImPlot::IsPlotHovered() ) {
            const ImVec2 mouse = ImGui::GetIO().MousePos;
            float        best  = 12.f * 12.f;
            for ( int i = 0; i < (int)edit_.size(); ++i ) {
                const ImVec2 sp = ImPlot::PlotToPixels( (double)edit_[i].first,
                                                        (double)edit_[i].second );
                const float  dd = ( sp.x - mouse.x ) * ( sp.x - mouse.x ) +
                                  ( sp.y - mouse.y ) * ( sp.y - mouse.y );
                if ( dd < best ) {
                    best     = dd;
                    hover_pt = i;
                }
            }

            if ( ImGui::IsMouseClicked( ImGuiMouseButton_Left ) && hover_pt >= 0 )
                selected_ = hover_pt;

            // Double-click on empty space adds a point there.
            if ( ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ) && hover_pt < 0 ) {
                ctx_pt   = ImPlot::GetPlotMousePos();
                add_here = true;
            }

            // Right-click opens a small context menu (add / delete).
            if ( ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) {
                ctx_pt   = ImPlot::GetPlotMousePos();
                open_ctx = true;
            }
        }

        ImPlot::EndPlot();
    }
    imap.Fit = saved_fit;

    if ( add_here ) {
        edit_.emplace_back( (Type::real)std::max( 0.0, ctx_pt.x ),
                            (Type::real)std::max( 0.0, ctx_pt.y ) );
        selected_ = (int)edit_.size() - 1;
        changed   = true;
    }

    if ( open_ctx ) {
        ctx_x_        = ctx_pt.x;
        ctx_y_        = ctx_pt.y;
        ctx_hover_pt_ = hover_pt;
        ImGui::OpenPopup( "##dtsched_ctx" );
    }
    if ( ImGui::BeginPopup( "##dtsched_ctx" ) ) {
        ImGui::TextDisabled( "t = %.5g ps   \xCE\x94t = %.5g ps", ctx_x_, ctx_y_ );
        ImGui::Separator();
        if ( ImGui::MenuItem( "Add point here" ) ) {
            edit_.emplace_back( (Type::real)std::max( 0.0, ctx_x_ ),
                                (Type::real)std::max( 0.0, ctx_y_ ) );
            selected_ = (int)edit_.size() - 1;
            changed   = true;
        }
        if ( ctx_hover_pt_ >= 0 && ctx_hover_pt_ < (int)edit_.size() ) {
            if ( ImGui::MenuItem( "Delete this point" ) ) {
                edit_.erase( edit_.begin() + ctx_hover_pt_ );
                selected_ = -1;
                changed   = true;
            }
        }
        ImGui::EndPopup();
    }

    // --- row table -----------------------------------------------------------
    ImGui::SeparatorText( "Triggers" );

    const ImGuiTableFlags tflags = ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                                   ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit;
    if ( ImGui::BeginTable( "##dtsched_tbl", 4, tflags, ImVec2( 0, 200 ) ) ) {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "trigger t (ps)", ImGuiTableColumnFlags_WidthStretch );
        ImGui::TableSetupColumn( "\xCE\x94t (ps)", ImGuiTableColumnFlags_WidthStretch );
        ImGui::TableSetupColumn( "state", ImGuiTableColumnFlags_WidthFixed, 76.f );
        ImGui::TableSetupColumn( "", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFrameHeight() );
        ImGui::TableHeadersRow();

        for ( int i = 0; i < (int)edit_.size(); ++i ) {
            ImGui::PushID( i );
            ImGui::TableNextRow();

            double t  = (double)edit_[i].first;
            double dt = (double)edit_[i].second;

            ImGui::TableSetColumnIndex( 0 );
            ImGui::SetNextItemWidth( -1.f );
            const bool c1 = dragOrEditDouble( "##t", &t, 0.f, 0.0, 0.0, "%.5g" );

            ImGui::TableSetColumnIndex( 1 );
            ImGui::SetNextItemWidth( -1.f );
            const bool c2 = dragOrEditDouble( "##dtv", &dt, 0.f, 0.0, 0.0, "%.5g" );

            if ( c1 || c2 ) {
                edit_[i].first  = (Type::real)t;
                edit_[i].second = (Type::real)dt;
                changed         = true;
            }

            ImGui::TableSetColumnIndex( 2 );
            if ( i == selected_ )
                ImGui::TextColored( Theme::accent(), "selected" );
            else if ( (double)edit_[i].first < t_now )
                ImGui::TextDisabled( "passed" );
            else
                ImGui::TextDisabled( "active" );

            ImGui::TableSetColumnIndex( 3 );
            if ( dangerButton( ICON_XMARK "##del" ) ) erase_idx = i;

            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    if ( erase_idx >= 0 ) {
        edit_.erase( edit_.begin() + erase_idx );
        if ( selected_ >= (int)edit_.size() ) selected_ = (int)edit_.size() - 1;
        changed = true;
    }

    if ( changed )
        commit( ctx );

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
