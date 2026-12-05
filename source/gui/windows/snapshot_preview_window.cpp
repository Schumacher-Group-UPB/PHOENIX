/**
 * @file snapshot_preview_window.cpp
 * @brief Fills the preview's embedded panel from a snapshot and draws the popup.
 */

#ifdef SFML_RENDER

#include "gui/widgets/kit.hpp"
#include "gui/windows/snapshot_preview_window.hpp"

#include <cstdio>
#include <string>
#include <utility>
#include <vector>
#include "imgui.h"
#include "solver/solver.hpp"
#include "system/definition/active_system.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr float kPreviewPlotHeight = 380.f; ///< Plot-child height; the Parameters and Envelopes tables scroll below it.

}

void SnapshotPreviewWindow::loadField( GuiContext& ctx, const std::string& component ) {
    reload_      = false;
    built_index_ = snapshot_index;
    if ( snapshot_index < 0 || snapshot_index >= (int)ctx.snapshots.snapshots.size() )
        return;

    auto& s = ctx.snapshots.snapshots[snapshot_index];

    const Type::host_vector<Type::complex>* wf =
        component.empty() ? nullptr : s.state( component );
    if ( !wf ) {
        for ( const auto& [name, v] : s.states )
            if ( !v.empty() ) { wf = &v; break; }
    }
    if ( !wf || wf->empty() )
        return;

    const int N_c = (int)( s.N_c ? s.N_c : ctx.system().p.N_c );
    const int N_r = (int)( s.N_r ? s.N_r : ctx.system().p.N_r );
    if ( N_c <= 0 || N_r <= 0 || (int)wf->size() < N_c * N_r )
        return;

    frame_panel_.selected          = -1;
    frame_panel_.is_result         = true;
    frame_panel_.result_is_complex = true;
    frame_panel_.result_complex    = *wf;
    frame_panel_.result_real.clear();
    frame_panel_.result_N_c        = N_c;
    frame_panel_.result_N_r        = N_r;
    frame_panel_.result_L_x        = (float)ctx.system().p.L_x;
    frame_panel_.result_L_y        = (float)ctx.system().p.L_y;
    frame_panel_.result_t          = s.time;
    frame_panel_.result_label      = component.empty() ? s.label : component;
    frame_panel_.result_dirty      = true;
    frame_panel_.title             = s.label + "##snapprev_view";
}

void SnapshotPreviewWindow::render( GuiContext& ctx ) {
    if ( !open ) return;
    if ( snapshot_index < 0 || snapshot_index >= (int)ctx.snapshots.snapshots.size() ) {
        open = false;
        return;
    }

    auto& s = ctx.snapshots.snapshots[snapshot_index];

    if ( !beginWindow( ctx, "Snapshot Preview##snapprev", &open, 0, WindowSize::Medium ) ) {
        endWindow();
        return;
    }

    windowToolbarBegin();
    if ( toolbarButton( ICON_CHART_SIMPLE, "Compare##snapprevcmp",
                        "Open this snapshot in the comparison tool, against the live state when a run exists." ) )
        ctx.windows.snapshot_compare.openCompareSnapshot( ctx, snapshot_index );
    const std::string when = "t = " + formatValue( s.time, Unit::Kind::Time );
    toolbarLabel( ( s.label.rfind( "t = ", 0 ) == 0 ? when : s.label + ", " + when ).c_str(), ToolbarSide::Right );
    windowToolbarEnd();

    {
        std::vector<std::pair<std::string, std::string>> fields;
        const System::SystemDocument& doc = System::activeDocument();
        for ( int mi : doc.stateMatrices() ) {
            const System::MatrixDecl& d = doc.matrices[(std::size_t)mi];
            if ( s.state( d.name ) )
                fields.emplace_back( d.name, d.label.empty() ? d.name : d.label );
        }

        if ( !fields.empty() ) {
            int cur = 0;
            for ( int i = 0; i < (int)fields.size(); ++i )
                if ( fields[i].first == field_ ) { cur = i; break; }
            if ( field_.empty() ) {
                field_  = fields[cur].first;
                reload_ = true;
            }

            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( "Field" );
            ImGui::SameLine();
            ImGui::SetNextItemWidth( Layout::fieldXxl() );
            if ( comboBegin( "##snaprev_field", fields[cur].second.c_str() ) ) {
                for ( int i = 0; i < (int)fields.size(); ++i ) {
                    const bool sel = ( i == cur );
                    if ( ImGui::Selectable( fields[i].second.c_str(), sel ) ) {
                        field_  = fields[i].first;
                        reload_ = true;
                    }
                    if ( sel ) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }
            attachTooltip( "Which captured state component to show." );
        }
    }

    bool has_data = false;
    for ( const auto& [name, v] : s.states )
        if ( !v.empty() ) { has_data = true; break; }

    if ( !has_data ) {
        (void)emptyState( ICON_FLOPPY, "This snapshot is stored on disk only, so there is no field to draw. "
                                       "Restore it from the Snapshots window to load it." );
    } else {
        if ( reload_ || built_index_ != snapshot_index )
            loadField( ctx, field_ );
        if ( ImGui::BeginChild( "##snaprev_plot", ImVec2( 0.f, kPreviewPlotHeight ),
                                ImGuiChildFlags_Borders ) )
            renderMatrixPanelBody( ctx, frame_panel_ );
        ImGui::EndChild();
    }

    if ( subSectionBegin( "##snaprev_params_sec", nullptr, "Parameters at capture" ) ) {
        if ( beginDataTable( "##snaprev_params", { { "Parameter" }, { "Value" } } ) ) {
            for ( const auto& d : ParameterRegistry::all() ) {
                if ( !d.runtime_updatable ) continue;
                char buf[64];
                if ( d.kernel_member ) {
                    snprintf( buf, sizeof( buf ), "%.6g", (double)( s.params.*( d.kernel_member ) ) );
                } else if ( d.system_scoped && d.cli_key ) {
                    const auto it = s.system_values.find( d.cli_key );
                    if ( it == s.system_values.end() ) continue;
                    if ( const auto* r = std::get_if<Type::real>( &it->second ) )
                        snprintf( buf, sizeof( buf ), "%.6g", (double)*r );
                    else
                        snprintf( buf, sizeof( buf ), "%s", paramValueToString( it->second ).c_str() );
                } else {
                    continue;
                }
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::TextUnformatted( d.display_name );
                ImGui::TableSetColumnIndex( 1 );
                ImGui::TextUnformatted( buf );
            }
            endDataTable();
        }
    }
    subSectionEnd();

    if ( subSectionBegin( "##snaprev_env_sec", nullptr, "Envelopes at capture" ) ) {
        for ( const auto& [key, run] : s.envelopes ) {
            int spatial = 0;
            for ( char c : run ) if ( c == '\n' ) spatial++;
            ImGui::TextUnformatted( key.c_str() );
            ImGui::SameLine();
            ImGui::TextDisabled( "%d component(s)", spatial );
        }
        if ( s.envelopes.empty() )
            ImGui::TextDisabled( "No envelopes were captured." );
    }
    subSectionEnd();

    endWindow();
}

}

#endif
