/**
 * @file dt_schedule_window.cpp
 * @brief Timeline editor for the piecewise-constant timestep schedule.
 */

#ifdef SFML_RENDER

#include "gui/windows/dt_schedule_window.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include "imgui.h"
#include "implot.h"
#include "system/system_parameters.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Formats a timestep in ps, the unit of the plot axis and the table, so every readout of the window agrees.
 * @param[in] dt_ps [double] Timestep in picoseconds.
 * @return [std::string] The value with four significant digits and the unit.
 */
std::string dtText( double dt_ps ) {
    return formatNumber( dt_ps, "%.4g" ) + " " + Unit::kPs;
}

constexpr const char* kScheduleKey = "--dt-adaptive"; ///< CLI key of the adaptive time-step schedule parameter.

/**
 * @brief The timestep in force before the first trigger.
 * @param[in] sys [const PHOENIX::SystemParameters&] Parameters supplying the base and the live dt.
 * @return [double] Base dt in ps, or the live dt when no base was recorded.
 */
double baseDt( const PHOENIX::SystemParameters& sys ) {
    return (double)( sys.base_dt > 0.0 ? sys.base_dt : sys.p.dt );
}

}

void DtScheduleWindow::loadFromSystem( SystemParameters& sys ) {
    edit_.clear();
    if ( const ParameterDescriptor* d = findParameter( kScheduleKey ) ) {
        if ( d->get ) {
            const ParamValue cur = d->get( sys );
            if ( const auto* s = std::get_if<std::string>( &cur ) )
                edit_ = decodeDtSchedule( *s );
        }
    }
    sortDtSchedule( edit_ );
    selected_ = -1;
    synced_   = true;
}

void DtScheduleWindow::commit( GuiContext& ctx ) {
    auto& sys = ctx.system();

    const ParameterDescriptor* d = findParameter( kScheduleKey );
    if ( !d || !d->set ) return;

    sortDtSchedule( edit_ );

    const std::string encoded = encodeDtSchedule( edit_ );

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

    if ( !synced_ || !was_open_ ) {
        loadFromSystem( sys );
        was_open_ = true;
    }

    if ( !beginWindow( ctx, "\xCE\x94t Schedule##dtsched", &open, 0, WindowSize::Medium ) ) {
        endWindow();
        return;
    }

    bool changed = false;
    renderToolbar( ctx, changed );
    renderPlot( ctx, changed );
    renderTriggerTable( ctx, changed );

    if ( changed ) commit( ctx );

    endWindow();
}

void DtScheduleWindow::renderToolbar( GuiContext& ctx, bool& changed ) {
    auto& sys = ctx.system();

    windowToolbarBegin();
    if ( toolbarButton( ICON_LOCATION_DOT, "Add point##dtadd",
                        "Add a trigger at the current simulation time, inheriting the \xCE\x94t in force there." ) ) {
        const Type::real t_new  = (Type::real)sys.p.t;
        Type::real       dt_new = (Type::real)baseDt( sys );
        for ( const auto& e : edit_ )
            if ( e.first <= t_new ) dt_new = e.second;
        edit_.emplace_back( t_new, dt_new );
        selected_ = (int)edit_.size() - 1;
        changed   = true;
    }
    if ( toolbarButton( ICON_ROTATE_LEFT, "Load current##dtload", "Discard the editor buffer and re-read the applied schedule." ) )
        loadFromSystem( sys );
    if ( toolbarButton( ICON_EXPAND, "Reset view##dtfit",
                        "Re-fit the plot axes (left-double-click adds a point, middle-double-click also fits).",
                        ToolbarSide::Right ) )
        fit_next_ = true;
    if ( toolbarButton( ICON_XMARK, "Clear##dtclear",
                        "Remove every trigger (the solver then keeps its un-scheduled \xCE\x94t).", ToolbarSide::Right ) ) {
        edit_.clear();
        selected_ = -1;
        changed   = true;
    }
    windowToolbarEnd();

    ImGui::AlignTextToFramePadding();
    if ( edit_.empty() ) {
        ImGui::TextDisabled( "no triggers  \xc2\xb7  base \xCE\x94t %s", dtText( baseDt( sys ) ).c_str() );
        return;
    }
    Type::real dt_lo = edit_.front().second, dt_hi = edit_.front().second;
    for ( const auto& e : edit_ ) {
        dt_lo = std::min( dt_lo, e.second );
        dt_hi = std::max( dt_hi, e.second );
    }
    ImGui::TextDisabled( "%zu point%s  \xc2\xb7  \xCE\x94t %s .. %s", edit_.size(), edit_.size() == 1 ? "" : "s",
                         dtText( (double)dt_lo ).c_str(),
                         dtText( (double)dt_hi ).c_str() );
}

void DtScheduleWindow::plotCurves( GuiContext& ctx, double x_hi ) const {
    auto&        sys   = ctx.system();
    const double t_now = (double)sys.p.t;

    if ( t_now > 0.0 ) {
        const ImVec2 pos = ImPlot::GetPlotPos();
        const ImVec2 sz  = ImPlot::GetPlotSize();
        const float  xn  = ImPlot::PlotToPixels( std::min( t_now, x_hi ), 0.0 ).x;
        ImGui::GetWindowDrawList()->AddRectFilled(
            pos, ImVec2( xn, pos.y + sz.y ), ImGui::GetColorU32( Theme::withAlpha( Theme::textDim(), 0.12f ) ) );
    }

    const double        base = baseDt( sys );
    std::vector<double> xs, ys;
    double              cur = base;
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

    ImPlotSpec schedule;
    schedule.LineColor  = Theme::accent();
    schedule.LineWeight = 2.0f;
    ImPlot::PlotLine( "schedule", xs.data(), ys.data(), (int)xs.size(), schedule );

    ImPlotSpec base_line;
    base_line.LineColor  = Theme::withAlpha( Theme::textDim(), 0.7f );
    base_line.LineWeight = 1.0f;
    base_line.Flags      = ImPlotInfLinesFlags_Horizontal;
    double base_value    = base;
    ImPlot::PlotInfLines( "base \xCE\x94t", &base_value, 1, base_line );

    ImPlotSpec now_line;
    now_line.LineColor  = Theme::withAlpha( Theme::danger(), 0.9f );
    now_line.LineWeight = 1.5f;
    double t_value      = t_now;
    ImPlot::PlotInfLines( "t_now", &t_value, 1, now_line );
}

void DtScheduleWindow::renderPlot( GuiContext& ctx, bool& changed ) {
    auto&        sys   = ctx.system();
    const double t_now = (double)sys.p.t;

    double x_hi = std::max<double>( (double)sys.t_max, t_now );
    if ( !edit_.empty() ) x_hi = std::max( x_hi, (double)edit_.back().first );
    if ( x_hi <= 0.0 ) x_hi = 1.0;
    x_hi *= 1.05;

    double y_hi = std::max( baseDt( sys ), 1e-9 );
    for ( const auto& e : edit_ ) y_hi = std::max( y_hi, (double)e.second );
    y_hi *= 1.15;

    const float plot_h = std::max( Layout::px( 180.f ), ImGui::GetContentRegionAvail().y * 0.5f );

    ImPlotInputMap&        imap      = ImPlot::GetInputMap();
    const ImGuiMouseButton saved_fit = imap.Fit;
    imap.Fit                         = ImGuiMouseButton_Middle;

    const ImPlotCond lim_cond = fit_next_ ? ImPlotCond_Always : ImPlotCond_Once;
    fit_next_                 = false;

    ImPlotPoint ctx_pt{ 0.0, 0.0 };
    bool        open_ctx = false;
    bool        add_here = false;
    int         hover_pt = -1;

    if ( ImPlot::BeginPlot( "##dtsched_plot", ImVec2( -1.f, plot_h ), ImPlotFlags_NoTitle ) ) {
        ImPlot::SetupAxes( axisLabel( "time", Unit::Kind::Time ).c_str(), axisLabel( "\xCE\x94t", Unit::Kind::Time ).c_str() );
        ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, x_hi, lim_cond );
        ImPlot::SetupAxisLimits( ImAxis_Y1, 0.0, y_hi, lim_cond );
        ImPlot::SetupLegend( ImPlotLocation_East, ImPlotLegendFlags_Outside );

        plotCurves( ctx, x_hi );

        for ( int i = 0; i < (int)edit_.size(); ++i ) {
            double px = (double)edit_[i].first;
            double py = (double)edit_[i].second;

            ImVec4 col = px < t_now ? Theme::withAlpha( Theme::textDim(), 0.9f ) : Theme::accent();
            if ( i == selected_ ) col = Theme::accentBright();

            if ( ImPlot::DragPoint( i, &px, &py, col, ( i == selected_ ) ? 6.f : 5.f, ImPlotDragToolFlags_NoCursors ) ) {
                edit_[i].first  = (Type::real)std::max( 0.0, px );
                edit_[i].second = (Type::real)std::max( 0.0, py );
                selected_       = i;
                changed         = true;
            }
        }

        if ( ImPlot::IsPlotHovered() ) {
            const ImVec2 mouse = ImGui::GetIO().MousePos;
            float        best  = 12.f * 12.f;
            for ( int i = 0; i < (int)edit_.size(); ++i ) {
                const ImVec2 sp = ImPlot::PlotToPixels( (double)edit_[i].first, (double)edit_[i].second );
                const float  dd = ( sp.x - mouse.x ) * ( sp.x - mouse.x ) + ( sp.y - mouse.y ) * ( sp.y - mouse.y );
                if ( dd < best ) {
                    best     = dd;
                    hover_pt = i;
                }
            }

            if ( ImGui::IsMouseClicked( ImGuiMouseButton_Left ) && hover_pt >= 0 ) selected_ = hover_pt;

            if ( ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ) && hover_pt < 0 ) {
                ctx_pt   = ImPlot::GetPlotMousePos();
                add_here = true;
            }
            if ( ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) {
                ctx_pt   = ImPlot::GetPlotMousePos();
                open_ctx = true;
            }
        }
        ImPlot::EndPlot();
    }
    imap.Fit = saved_fit;

    if ( add_here ) {
        edit_.emplace_back( (Type::real)std::max( 0.0, ctx_pt.x ), (Type::real)std::max( 0.0, ctx_pt.y ) );
        selected_ = (int)edit_.size() - 1;
        changed   = true;
    }

    if ( open_ctx ) {
        ctx_x_        = ctx_pt.x;
        ctx_y_        = ctx_pt.y;
        ctx_hover_pt_ = hover_pt;
        ImGui::OpenPopup( "##dtsched_ctx" );
    }
    renderContextPopup( changed );
}

void DtScheduleWindow::renderContextPopup( bool& changed ) {
    if ( !ImGui::BeginPopup( "##dtsched_ctx" ) ) return;

    ImGui::TextDisabled( "t = %s   \xCE\x94t = %s", formatValue( ctx_x_, Unit::Kind::Time ).c_str(),
                         dtText( ctx_y_ ).c_str() );
    ImGui::Separator();
    if ( ImGui::MenuItem( "Add point here" ) ) {
        edit_.emplace_back( (Type::real)std::max( 0.0, ctx_x_ ), (Type::real)std::max( 0.0, ctx_y_ ) );
        selected_ = (int)edit_.size() - 1;
        changed   = true;
    }
    if ( ctx_hover_pt_ >= 0 && ctx_hover_pt_ < (int)edit_.size() && ImGui::MenuItem( "Delete this point" ) ) {
        edit_.erase( edit_.begin() + ctx_hover_pt_ );
        selected_ = -1;
        changed   = true;
    }
    ImGui::EndPopup();
}

void DtScheduleWindow::renderTriggerTable( GuiContext& ctx, bool& changed ) {
    sectionHeader( "Triggers" );

    if ( edit_.empty() ) {
        (void)emptyState( ICON_LOCATION_DOT,
                          "No triggers yet. Double-click the plot or use Add point to change the timestep at a given time." );
        return;
    }

    const double t_now = (double)ctx.system().p.t;
    if ( !beginDataTable( "##dtsched_tbl",
                          { { axisLabel( "trigger t", Unit::Kind::Time ).c_str(), ImGuiTableColumnFlags_WidthStretch, 1.f },
                            { axisLabel( "\xCE\x94t", Unit::Kind::Time ).c_str(), ImGuiTableColumnFlags_WidthStretch, 1.f },
                            { "state", ImGuiTableColumnFlags_WidthFixed, 84.f },
                            { "", ImGuiTableColumnFlags_WidthFixed, 40.f } },
                          ImGuiTableFlags_ScrollY, ImVec2( 0.f, std::max( Layout::px( 90.f ), ImGui::GetContentRegionAvail().y ) ) ) )
        return;

    int erase_idx = -1;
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
        ImGui::AlignTextToFramePadding();
        if ( i == selected_ )                         ImGui::TextColored( Theme::accent(), "selected" );
        else if ( (double)edit_[i].first < t_now )    ImGui::TextDisabled( "passed" );
        else                                          ImGui::TextDisabled( "active" );
        if ( ImGui::IsItemHovered() && (double)edit_[i].first < t_now )
            showTooltip( "The solver's cursor is monotonic: a trigger behind the current time cannot take effect this run." );

        ImGui::TableSetColumnIndex( 3 );
        if ( dangerButton( ICON_XMARK "##del" ) ) erase_idx = i;
        ImGui::PopID();
    }
    endDataTable();

    if ( erase_idx >= 0 ) {
        edit_.erase( edit_.begin() + erase_idx );
        if ( selected_ >= (int)edit_.size() ) selected_ = (int)edit_.size() - 1;
        changed = true;
    }
}

}

#endif
