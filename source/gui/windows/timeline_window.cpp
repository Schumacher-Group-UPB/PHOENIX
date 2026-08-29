#ifdef SFML_RENDER

#include "gui/windows/timeline_window.hpp"

#include <cstdio>
#include <fstream>
#include "imgui.h"
#include "nfd.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

const char* categoryLabel( EventCategory cat ) {
    switch ( cat ) {
        case EventCategory::Envelope:   return "Envelope";
        case EventCategory::Snapshot:   return "Snapshot";
        case EventCategory::ManualEdit: return "Manual Edit";
        default:                        return "Parameter";
    }
}

} // namespace

void TimelineWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& rec = ctx.timeline_recorder;
    auto& sys = ctx.system();

    // The recorder points at SystemParameters::timeline, which the session
    // always owns — so this is never taken today. It exists because the recorder
    // became rebindable in preparation for sessions that swap their timeline.
    if ( !rec.attached() ) return;

    ImGui::SetNextWindowSize( ImVec2( 700, 400 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Timeline##timeline", &open ) ) {
        endWindow();
        return;
    }

    // ---- Recording (merged from the former Recording window) ----
    // Arming only makes sense against a run that can still produce events;
    // stopping must stay possible after a Stop (see the old RecordingWindow).
    const bool can_toggle = ctx.hasSolver() || rec.recording;
    ImGui::BeginDisabled( !can_toggle );
    if ( rec.recording ) {
        if ( dangerButton( "Stop Recording##rec" ) )
            rec.toggleRecording();
    } else {
        if ( accentButton( "Start Recording##rec" ) )
            rec.toggleRecording();
    }
    ImGui::EndDisabled();
    attachTooltip( "Record parameter edits, envelope applies and snapshots into the change timeline." );

    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if ( rec.recording )
        ImGui::TextColored( ImVec4( 0.90f, 0.30f, 0.30f, 1.f ), "\xe2\x97\x8f recording" ); // ●
    else
        ImGui::TextDisabled( "idle" );

    ImGui::SameLine();
    if ( ImGui::Button( "Export..." ) ) {
        if ( std::strlen( export_path_buf_ ) == 0 )
            std::strncpy( export_path_buf_, "timeline.json", sizeof( export_path_buf_ ) - 1 );
        ImGui::OpenPopup( "Export Timeline##exportpop" );
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Import..." ) ) {
        nfdchar_t* out = nullptr;
        nfdfilteritem_t filter = { "Timeline", "json" };
        if ( NFD_OpenDialog( &out, &filter, 1, nullptr ) == NFD_OKAY ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            if ( rec.timeline->loadFromFile( out ) ) {
                selected_event_ = -1;
                // Treat the import exactly like --timeline on the CLI: enable
                // backend replay from this instance (shared with main.cpp).
                rec.timeline->resetReplay();
                sys.timeline_filepath = out;
            }
            NFD_FreePath( out );
        }
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Clear##tlclear" ) ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        rec.timeline->events.clear();
        selected_event_ = -1;
    }
    ImGui::SameLine();
    ImGui::TextDisabled( "%zu events", rec.timeline->eventCount() );

    ImGui::Separator();

    // Left: event table | Right: node graph placeholder
    const float avail_x = ImGui::GetContentRegionAvail().x;
    const float col_w   = avail_x * 0.52f;

    // ---- Event table ----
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
                ImGui::TableSetColumnIndex( 2 );
                ImGui::TextUnformatted( categoryLabel( e.category ) );
                ImGui::TableSetColumnIndex( 3 );
                ImGui::TextUnformatted( e.key.c_str() );
                ImGui::TableSetColumnIndex( 4 );
                ImGui::TextUnformatted( e.value.c_str() );
            }
            ImGui::EndTable();
        }
    }
    ImGui::EndChild();
    ImGui::SameLine();

    // ---- Right panel: edit selected event ----
    ImGui::BeginChild( "##tl_edit", ImVec2( 0, 0 ), true );
    {
        if ( selected_event_ >= 0 && selected_event_ < (int)rec.timeline->events.size() ) {
            // NOTE: a copy, not a reference, because resort() below reorders the
            // vector in place and would invalidate any held reference/index.
            TimelineEvent e = rec.timeline->events[selected_event_];

            ImGui::TextUnformatted( "Edit Event" );
            ImGui::Separator();

            ImGui::Text( "iter = %llu", (unsigned long long)e.iteration );
            ImGui::Text( "Category: %s", categoryLabel( e.category ) );

            // Editable simulation time — auto-saves to the shared timeline and
            // re-sorts events so replay order stays chronological. After the
            // resort we re-locate the edited event by content so the selection
            // keeps pointing at it.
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

            // Editable fields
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

            if ( ImGui::Button( "Delete Event", ImVec2( -1, 0 ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                rec.timeline->events.erase( rec.timeline->events.begin() + selected_event_ );
                if ( selected_event_ >= (int)rec.timeline->events.size() )
                    selected_event_ = (int)rec.timeline->events.size() - 1;
            }

            ImGui::Separator();
            if ( ImGui::Button( "Apply to System Now", ImVec2( -1, 0 ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                PHOENIX::applyTimelineEvent( ctx.system(), rec.timeline->events[selected_event_] );
            }
        } else {
            ImGui::TextDisabled( "Select an event to edit" );
        }
    }
    ImGui::EndChild();

    // ---- Export popup ----
    if ( ImGui::BeginPopupModal( "Export Timeline##exportpop", nullptr,
                                 ImGuiWindowFlags_AlwaysAutoResize ) ) {
        ImGui::TextUnformatted( "Export timeline to:" );
        ImGui::SetNextItemWidth( 400.f );
        ImGui::InputText( "##tlpath", export_path_buf_, sizeof( export_path_buf_ ) );
        ImGui::SameLine();
        if ( ImGui::Button( "Browse..." ) ) {
            nfdchar_t* out = nullptr;
            nfdfilteritem_t filter = { "Timeline", "json" };
            if ( NFD_SaveDialog( &out, &filter, 1, nullptr, "timeline.json" ) == NFD_OKAY ) {
                std::strncpy( export_path_buf_, out, sizeof( export_path_buf_ ) - 1 );
                export_path_buf_[sizeof( export_path_buf_ ) - 1] = '\0';
                NFD_FreePath( out );
            }
        }
        if ( ImGui::Button( "Export" ) ) {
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
        if ( ImGui::Button( "Cancel" ) )
            ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    if ( ImGui::BeginPopupModal( "Export failed##tlfail", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
        ImGui::TextUnformatted( "Could not write to the specified path." );
        if ( ImGui::Button( "OK" ) ) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
