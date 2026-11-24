/**
 * @file timeline_window.cpp
 * @brief Viewer and editor for the recorded parameter-change timeline.
 */

#ifdef SFML_RENDER

#include "gui/windows/timeline_window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include "imgui.h"
#include "implot.h"
#include "nfd.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Human-readable name of an event category, as shown in the table.
 * @param[in] cat [EventCategory] Event category.
 * @return [const char*] Static label; "Parameter" for categories without their own.
 */
const char* categoryLabel( EventCategory cat ) {
    switch ( cat ) {
        case EventCategory::Envelope:   return "Envelope";
        case EventCategory::Snapshot:   return "Snapshot";
        case EventCategory::ManualEdit: return "Manual Edit";
        default:                        return "Parameter";
    }
}

/**
 * @brief Unit an event's value is expressed in, from the registry descriptor for
 *        its key (the system's base unit for a dimension, else the declared
 *        `& unit`). Empty when the key has no unit.
 * @param[in] sys [const PHOENIX::SystemParameters&] System parameters supplying the active unit system.
 * @param[in] key [const std::string&] CLI key of the parameter an event changed.
 * @return [std::string] Unit name, or an empty string when the key is unknown or has no unit.
 */
std::string unitSuffixFor( const PHOENIX::SystemParameters& sys, const std::string& key ) {
    for ( const auto& d : PHOENIX::ParameterRegistry::all() ) {
        if ( !d.cli_key || key != d.cli_key ) continue;
        if ( d.unit_dim >= 0 && sys.unitsReady() )
            return PHOENIX::Units::displayUnit( sys.units().baseName( (PHOENIX::Units::Dim)d.unit_dim ) );
        if ( d.unit && *d.unit ) return PHOENIX::Units::displayUnit( d.unit );
        return {};
    }
    return {};
}

/**
 * @brief Vertical lane (row) each category is drawn in, top to bottom.
 * @param[in] cat [EventCategory] Event category.
 * @return [int] Lane index, 0 for parameter events up to 3 for manual edits.
 */
int categoryLane( EventCategory cat ) {
    switch ( cat ) {
        case EventCategory::Envelope:   return 1;
        case EventCategory::Snapshot:   return 2;
        case EventCategory::ManualEdit: return 3;
        default:                        return 0;
    }
}

/**
 * @brief Theme colour per category (also used by the strip's manual legend).
 * @param[in] cat [EventCategory] Event category.
 * @return [ImVec4] Theme colour of the category.
 */
ImVec4 categoryColor( EventCategory cat ) {
    switch ( cat ) {
        case EventCategory::Envelope:   return Theme::success();
        case EventCategory::Snapshot:   return Theme::warning();
        case EventCategory::ManualEdit: return Theme::danger();
        default:                        return Theme::accent();
    }
}

}

void TimelineWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& rec = ctx.timeline_recorder;
    auto& sys = ctx.system();

    if ( !rec.attached() ) return;

    ImGui::SetNextWindowSize( ImVec2( 700, 400 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Timeline##timeline", &open ) ) {
        endWindow();
        return;
    }

    auto body_recording = [&]() {
    const bool can_toggle = ctx.hasSolver() || rec.recording;
    {
        ScopedDisabled lock( !can_toggle );
        if ( rec.recording ) {
            if ( dangerButton( "Stop Recording##rec" ) )
                rec.toggleRecording();
        } else {
            if ( accentButton( "Start Recording##rec" ) )
                rec.toggleRecording();
        }
    }
    attachTooltip( "Record parameter edits, envelope applies and snapshots into the change timeline." );

    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if ( rec.recording )
        ImGui::TextColored( Theme::danger(), "\xe2\x97\x8f recording" );
    else
        ImGui::TextDisabled( "idle" );

    ImGui::SameLine();
    ImGui::TextDisabled( "%zu events", rec.timeline->eventCount() );
    };

    auto body_io = [&]() {
    if ( ghostButton( "Export..." ) ) {
        if ( std::strlen( export_path_buf_ ) == 0 )
            std::strncpy( export_path_buf_, "timeline.json", sizeof( export_path_buf_ ) - 1 );
        ImGui::OpenPopup( "Export Timeline##exportpop" );
    }
    ImGui::SameLine();
    if ( ghostButton( "Import..." ) ) {
        nfdchar_t* out = nullptr;
        nfdfilteritem_t filter = { "Timeline", "json" };
        if ( NFD_OpenDialog( &out, &filter, 1, nullptr ) == NFD_OKAY ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            if ( rec.timeline->loadFromFile( out ) ) {
                selected_event_ = -1;
                rec.timeline->resetReplay();
                sys.timeline_filepath = out;
            }
            NFD_FreePath( out );
        }
    }
    ImGui::SameLine();
    if ( dangerButton( "Clear##tlclear" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        rec.timeline->events.clear();
        selected_event_ = -1;
    }

    if ( ImGui::BeginPopupModal( "Export Timeline##exportpop", nullptr,
                                 ImGuiWindowFlags_AlwaysAutoResize ) ) {
        ImGui::TextUnformatted( "Export timeline to:" );
        ImGui::SetNextItemWidth( 400.f );
        ImGui::InputText( "##tlpath", export_path_buf_, sizeof( export_path_buf_ ) );
        ImGui::SameLine();
        if ( ghostButton( "Browse..." ) ) {
            nfdchar_t* out = nullptr;
            nfdfilteritem_t filter = { "Timeline", "json" };
            if ( NFD_SaveDialog( &out, &filter, 1, nullptr, "timeline.json" ) == NFD_OKAY ) {
                std::strncpy( export_path_buf_, out, sizeof( export_path_buf_ ) - 1 );
                export_path_buf_[sizeof( export_path_buf_ ) - 1] = '\0';
                NFD_FreePath( out );
            }
        }
        if ( accentButton( "Export" ) ) {
            rec.timeline->meta.dt              = sys.p.dt;
            rec.timeline->meta.t_max           = sys.t_max;
            rec.timeline->meta.N_c             = (int)sys.p.N_c;
            rec.timeline->meta.N_r             = (int)sys.p.N_r;
            rec.timeline->meta.L_x             = sys.p.L_x;
            rec.timeline->meta.L_y             = sys.p.L_y;
            rec.timeline->meta.iterator_name   = sys.iterator;
            rec.timeline->meta.phoenix_version = "v0.4.0-pre";
            rec.timeline->meta.precision       = DSL::precisionCeilingName( sys.precision );
            if ( rec.timeline->saveToFile( export_path_buf_ ) )
                ImGui::CloseCurrentPopup();
            else
                ImGui::OpenPopup( "Export failed##tlfail" );
        }
        ImGui::SameLine();
        if ( ghostButton( "Cancel" ) )
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    if ( ImGui::BeginPopupModal( "Export failed##tlfail", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
        ImGui::TextUnformatted( "Could not write to the specified path." );
        if ( accentButton( "OK" ) ) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    };

    ImGui::SeparatorText( "Recording" );
    body_recording();
    ImGui::SeparatorText( "Timeline I/O" );
    body_io();

    ImGui::SeparatorText( "Event Timeline" );
    {
        if ( ghostButton( "Reset replay##tlreset" ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            rec.timeline->resetReplay();
        }
        attachTooltip( "Clear every event's applied flag and rewind the replay cursor, so events\n"
                       "at or before the current time fire again." );
        ImGui::SameLine();
        if ( ghostButton( "Reset view##tlfit" ) )
            fit_next_ = true;
        attachTooltip( "Re-fit the timeline axes (middle-double-click also fits)." );
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        if ( rec.timeline->time_offset != Type::real( 0 ) )
            ImGui::TextDisabled( "replay offset %.4g ps", (double)rec.timeline->time_offset );
        else
            ImGui::TextDisabled( "%zu events", rec.timeline->eventCount() );

        auto&        events = rec.timeline->events;
        const double t_now  = (double)sys.p.t;
        const double head = t_now + (double)rec.timeline->time_offset;

        double x_hi = std::max<double>( (double)sys.t_max, std::max( t_now, head ) );
        for ( const auto& e : events ) x_hi = std::max( x_hi, (double)e.sim_time );
        if ( x_hi <= 0.0 ) x_hi = 1.0;
        x_hi *= 1.05;

        ImPlotInputMap&        imap      = ImPlot::GetInputMap();
        const ImGuiMouseButton saved_fit = imap.Fit;
        imap.Fit                         = ImGuiMouseButton_Middle;

        const ImPlotCond lim_cond = fit_next_ ? ImPlotCond_Always : ImPlotCond_Once;
        fit_next_                 = false;

        int  hover_pt = -1;
        int  ctx_pt   = -1;
        bool open_ctx = false;

        if ( ImPlot::BeginPlot( "##tltimeline", ImVec2( -1.f, 116.f ),
                                ImPlotFlags_NoTitle | ImPlotFlags_NoLegend ) ) {
            ImPlot::SetupAxes( "time (ps)", nullptr );
            ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, x_hi, lim_cond );
            ImPlot::SetupAxisLimits( ImAxis_Y1, -0.6, 3.6, lim_cond );

            static const double      lane_y[4]   = { 0.0, 1.0, 2.0, 3.0 };
            static const char* const lane_lbl[4] = { "Parameter", "Envelope", "Snapshot", "Manual Edit" };
            ImPlot::SetupAxisTicks( ImAxis_Y1, lane_y, 4, lane_lbl );

            if ( head > 0.0 ) {
                const ImVec2 pos = ImPlot::GetPlotPos();
                const ImVec2 sz  = ImPlot::GetPlotSize();
                const float  xn  = ImPlot::PlotToPixels( std::min( head, x_hi ), 0.0 ).x;
                ImGui::GetWindowDrawList()->AddRectFilled(
                    pos, ImVec2( xn, pos.y + sz.y ), IM_COL32( 150, 150, 150, 30 ) );
            }

            {
                double     h = head;
                ImPlotSpec spec;
                spec.LineColor  = ImVec4( 1.f, 0.2f, 0.2f, 0.9f );
                spec.LineWeight = 1.5f;
                ImPlot::PlotInfLines( "now", &h, 1, spec );
            }

            for ( int i = 0; i < (int)events.size(); ++i ) {
                double px = (double)events[i].sim_time;
                double py = (double)categoryLane( events[i].category );

                ImVec4 col = categoryColor( events[i].category );
                if ( events[i].applied || px < head ) col = Theme::withAlpha( col, 0.45f );
                if ( i == selected_event_ )           col = ImVec4( 1.f, 1.f, 1.f, 1.f );

                if ( ImPlot::DragPoint( i, &px, &py, col, ( i == selected_event_ ) ? 6.f : 4.f,
                                        ImPlotDragToolFlags_NoCursors ) ) {
                    const double nx = std::max( 0.0, px );
                    if ( nx != (double)events[i].sim_time ) {
                        ScopedSolverPause pause( ctx.solver_ctl );
                        events[i].sim_time = (Type::real)nx;
                    }
                    if ( selected_event_ != i ) {
                        selected_event_     = i;
                        scroll_to_selected_ = true;
                    }
                    dragging_event_ = i;
                }
            }

            if ( ImPlot::IsPlotHovered() ) {
                const ImVec2 mouse = ImGui::GetIO().MousePos;
                float        best  = 10.f * 10.f;
                for ( int i = 0; i < (int)events.size(); ++i ) {
                    const ImVec2 sp = ImPlot::PlotToPixels(
                        (double)events[i].sim_time, (double)categoryLane( events[i].category ) );
                    const float dd = ( sp.x - mouse.x ) * ( sp.x - mouse.x ) +
                                     ( sp.y - mouse.y ) * ( sp.y - mouse.y );
                    if ( dd < best ) {
                        best     = dd;
                        hover_pt = i;
                    }
                }

                if ( hover_pt >= 0 ) {
                    const auto& e = events[hover_pt];
                    ImGui::SetTooltip( "%s  \xc2\xb7  %s\n%s\nt = %.5g ps   %s",
                                       categoryLabel( e.category ), e.key.c_str(), e.value.c_str(),
                                       (double)e.sim_time, e.applied ? "applied" : "pending" );
                }

                if ( ImGui::IsMouseClicked( ImGuiMouseButton_Left ) && hover_pt >= 0 ) {
                    if ( selected_event_ != hover_pt ) {
                        selected_event_     = hover_pt;
                        scroll_to_selected_ = true;
                    }
                }
                if ( ImGui::IsMouseClicked( ImGuiMouseButton_Right ) ) {
                    ctx_pt   = hover_pt;
                    open_ctx = true;
                }
            }

            ImPlot::EndPlot();
        }
        imap.Fit = saved_fit;

        if ( dragging_event_ >= 0 && ImGui::IsMouseReleased( ImGuiMouseButton_Left ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            if ( dragging_event_ < (int)events.size() ) {
                const TimelineEvent moved = events[dragging_event_];
                rec.timeline->resort();
                selected_event_ = -1;
                for ( int i = 0; i < (int)events.size(); ++i ) {
                    const auto& c = events[i];
                    if ( c.sim_time == moved.sim_time && c.iteration == moved.iteration &&
                         c.category == moved.category && c.key == moved.key &&
                         c.value == moved.value ) {
                        selected_event_ = i;
                        break;
                    }
                }
            }
            dragging_event_ = -1;
        }

        if ( open_ctx )
            ImGui::OpenPopup( "##tl_ctx" );
        if ( ImGui::BeginPopup( "##tl_ctx" ) ) {
            if ( ctx_pt >= 0 && ctx_pt < (int)events.size() ) {
                selected_event_     = ctx_pt;
                scroll_to_selected_ = true;
                if ( ImGui::MenuItem( "Delete event" ) ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    events.erase( events.begin() + ctx_pt );
                    if ( selected_event_ >= (int)events.size() )
                        selected_event_ = (int)events.size() - 1;
                }
            } else {
                ImGui::TextDisabled( "No event here" );
            }
            ImGui::EndPopup();
        }

        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled( "lanes:" );
        for ( int c = 0; c < 4; ++c ) {
            ImGui::SameLine();
            ImGui::TextColored( categoryColor( (EventCategory)c ), "\xe2\x96\xa0 %s",
                                categoryLabel( (EventCategory)c ) );
        }
    }

    ImGui::Separator();

    const float avail_x = ImGui::GetContentRegionAvail().x;
    const float col_w   = avail_x * 0.52f;

    ImGui::BeginChild( "##tl_list", ImVec2( col_w, 0 ), true );
    {
        if ( ImGui::BeginTable( "##tltable", 5,
             ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
             ImGuiTableFlags_ScrollY | ImGuiTableFlags_Resizable ) ) {
            ImGui::TableSetupColumn( "Done",   ImGuiTableColumnFlags_WidthFixed, 40.f );
            ImGui::TableSetupColumn( "t [ps]", ImGuiTableColumnFlags_WidthFixed, 80.f );
            ImGui::TableSetupColumn( "Category", ImGuiTableColumnFlags_WidthFixed, 90.f );
            ImGui::TableSetupColumn( "Key", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableSetupColumn( "Value", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableHeadersRow();

            for ( int i = 0; i < (int)rec.timeline->events.size(); ++i ) {
                const auto& e = rec.timeline->events[i];
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::TextUnformatted( e.applied ? "\xe2\x9c\x93" : "\xe2\x9c\x97" );
                ImGui::TableSetColumnIndex( 1 );
                char tbuf[32];
                snprintf( tbuf, sizeof( tbuf ), "%.4g", (double)e.sim_time );
                bool is_sel = ( i == selected_event_ );
                if ( ImGui::Selectable( tbuf, &is_sel, ImGuiSelectableFlags_SpanAllColumns ) )
                    selected_event_ = i;
                if ( i == selected_event_ && scroll_to_selected_ ) {
                    ImGui::SetScrollHereY( 0.5f );
                    scroll_to_selected_ = false;
                }
                ImGui::TableSetColumnIndex( 2 );
                ImGui::TextUnformatted( categoryLabel( e.category ) );
                ImGui::TableSetColumnIndex( 3 );
                ImGui::TextUnformatted( e.key.c_str() );
                ImGui::TableSetColumnIndex( 4 );
                {
                    const std::string usuf = unitSuffixFor( ctx.system(), e.key );
                    if ( usuf.empty() ) ImGui::TextUnformatted( e.value.c_str() );
                    else                ImGui::Text( "%s %s", e.value.c_str(), usuf.c_str() );
                }
            }
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
    ImGui::SameLine();

    ImGui::BeginChild( "##tl_edit", ImVec2( 0, 0 ), true );
    {
        if ( selected_event_ >= 0 && selected_event_ < (int)rec.timeline->events.size() ) {
            TimelineEvent e = rec.timeline->events[selected_event_];

            ImGui::TextUnformatted( "Edit Event" );
            ImGui::Separator();

            ImGui::Text( "iter = %llu", (unsigned long long)e.iteration );
            ImGui::Text( "Category: %s", categoryLabel( e.category ) );

            {
                double t_val = (double)e.sim_time;
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputDouble( "t [ps]##tltime", &t_val, 0.0, 0.0, "%.6g" ) ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    e.sim_time = (Type::real)t_val;
                    rec.timeline->resort();
                    selected_event_ = -1;
                    for ( int i = 0; i < (int)rec.timeline->events.size(); ++i ) {
                        const auto& cand = rec.timeline->events[i];
                        if ( cand.sim_time == e.sim_time && cand.iteration == e.iteration &&
                             cand.category == e.category && cand.key == e.key &&
                             cand.value == e.value ) {
                            selected_event_ = i;
                            break;
                        }
                    }
                }
            }

            {
                char key_buf[256];
                std::strncpy( key_buf, e.key.c_str(), sizeof( key_buf ) - 1 );
                key_buf[sizeof( key_buf ) - 1] = '\0';
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputText( "Key##tlkey", key_buf, sizeof( key_buf ) ) ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    rec.timeline->events[selected_event_].key = key_buf;
                }
            }
            {
                char val_buf[1024];
                std::strncpy( val_buf, e.value.c_str(), sizeof( val_buf ) - 1 );
                val_buf[sizeof( val_buf ) - 1] = '\0';
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputText( "Value##tlval", val_buf, sizeof( val_buf ) ) ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    rec.timeline->events[selected_event_].value = val_buf;
                }
            }

            ImGui::Separator();

            if ( dangerButton( "Delete Event", ImVec2( -1, 0 ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                rec.timeline->events.erase( rec.timeline->events.begin() + selected_event_ );
                if ( selected_event_ >= (int)rec.timeline->events.size() )
                    selected_event_ = (int)rec.timeline->events.size() - 1;
            }

            ImGui::Separator();
            if ( accentButton( "Apply to System Now", ImVec2( -1, 0 ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                PHOENIX::applyTimelineEvent( ctx.system(), rec.timeline->events[selected_event_] );
                rec.timeline->events[selected_event_].applied = true;
            }
        } else {
            ImGui::TextDisabled( "Select an event to edit" );
        }
    }
    ImGui::EndChild();

    endWindow();
}

}

#endif
