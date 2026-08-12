#ifdef SFML_RENDER

#include "source/gui/sfml/windows/timeline_window.hpp"

#include <cstdio>
#include <fstream>
#include "imgui.h"
#include "nfd.h"
#include "solver/solver.hpp"
#include "source/gui/sfml/core/gui_context.hpp"
#include "source/gui/sfml/core/solver_control.hpp"
#include "source/gui/sfml/core/timeline_recorder.hpp"
#include "source/gui/sfml/widgets/gui_widgets.hpp"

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

const char* categoryColor( EventCategory cat ) {
    switch ( cat ) {
        case EventCategory::Envelope:   return "\xef\x80\x97"; // fa-puzzle-piece
        case EventCategory::Snapshot:   return "\xef\x80\x83"; // fa-camera
        case EventCategory::ManualEdit: return "\xef\x81\x80"; // fa-pencil
        default:                        return "\xef\x83\x97"; // fa-sliders
    }
}

} // namespace

void TimelineWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    auto& rec = ctx.timeline_recorder;
    auto& sys = ctx.solver.system;

    ImGui::SetNextWindowSize( ImVec2( 700, 400 ), ImGuiCond_FirstUseEver );
    if ( !ImGui::Begin( "Timeline##timeline", &open ) ) {
        ImGui::End();
        return;
    }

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
            if ( rec.timeline.loadFromFile( out ) ) {
                selected_event_ = -1;
                // Treat the import exactly like --timeline on the CLI: enable
                // backend replay from this instance (shared with main.cu).
                rec.timeline.resetReplay();
                sys.timeline_filepath = out;
            }
            NFD_FreePath( out );
        }
    }
    ImGui::SameLine();
    if ( ImGui::Button( "Clear##tlclear" ) ) {
        rec.timeline.events.clear();
        selected_event_ = -1;
    }
    ImGui::SameLine();
    ImGui::TextDisabled( "%zu events", rec.timeline.eventCount() );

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

            for ( int i = 0; i < (int)rec.timeline.events.size(); ++i ) {
                const auto& e = rec.timeline.events[i];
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
        if ( selected_event_ >= 0 && selected_event_ < (int)rec.timeline.events.size() ) {
            auto& e = rec.timeline.events[selected_event_];

            ImGui::TextUnformatted( "Edit Event" );
            ImGui::Separator();

            ImGui::Text( "iter = %llu", (unsigned long long)e.iteration );
            ImGui::Text( "Category: %s", categoryLabel( e.category ) );

            // Editable simulation time — auto-saves to the shared timeline and
            // re-sorts events so replay order stays chronological.
            {
                double t_val = (double)e.sim_time;
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputDouble( "t [ps]##tltime", &t_val, 0.0, 0.0, "%.6g" ) ) {
                    e.sim_time = (Type::real)t_val;
                    rec.timeline.resort();
                }
            }

            // Editable fields
            {
                char key_buf[256];
                std::strncpy( key_buf, e.key.c_str(), sizeof( key_buf ) - 1 );
                key_buf[sizeof( key_buf ) - 1] = '\0';
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputText( "Key##tlkey", key_buf, sizeof( key_buf ) ) )
                    e.key = key_buf;
            }
            {
                char val_buf[1024];
                std::strncpy( val_buf, e.value.c_str(), sizeof( val_buf ) - 1 );
                val_buf[sizeof( val_buf ) - 1] = '\0';
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputText( "Value##tlval", val_buf, sizeof( val_buf ) ) )
                    e.value = val_buf;
            }

            ImGui::Separator();

            if ( ImGui::Button( "Delete Event", ImVec2( -1, 0 ) ) ) {
                rec.timeline.events.erase( rec.timeline.events.begin() + selected_event_ );
                if ( selected_event_ >= (int)rec.timeline.events.size() )
                    selected_event_ = (int)rec.timeline.events.size() - 1;
            }

            ImGui::Separator();
            if ( ImGui::Button( "Apply to System Now", ImVec2( -1, 0 ) ) )
                PHOENIX::applyTimelineEvent( ctx.solver.system, e );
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
            rec.timeline.meta.dt              = sys.p.dt;
            rec.timeline.meta.t_max           = sys.t_max;
            rec.timeline.meta.N_c             = (int)sys.p.N_c;
            rec.timeline.meta.N_r             = (int)sys.p.N_r;
            rec.timeline.meta.L_x             = sys.p.L_x;
            rec.timeline.meta.L_y             = sys.p.L_y;
            rec.timeline.meta.iterator_name   = sys.iterator;
            rec.timeline.meta.phoenix_version = "v0.4.0-pre";
            rec.timeline.meta.precision       =
#ifdef USE_32_BIT_PRECISION
                "fp32";
#else
                "fp64";
#endif
            if ( rec.timeline.saveToFile( export_path_buf_ ) )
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

    ImGui::End();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
