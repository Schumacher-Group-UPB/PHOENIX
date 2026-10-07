#ifdef SFML_RENDER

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

namespace PHOENIX::Gui {

namespace {
// Default plot-child height; the Parameters/Envelopes tables scroll below it.
constexpr float kPreviewPlotHeight = 380.f;
} // namespace

void SnapshotPreviewWindow::loadField( GuiContext& ctx, const std::string& component ) {
    reload_      = false;
    built_index_ = snapshot_index;
    if ( snapshot_index < 0 || snapshot_index >= (int)ctx.snapshots.snapshots.size() )
        return;

    auto& s = ctx.snapshots.snapshots[snapshot_index];

    // The requested component, else the first captured state component.
    const Type::host_vector<Type::complex>* wf =
        component.empty() ? nullptr : s.state( component );
    if ( !wf ) {
        for ( const auto& [name, v] : s.states )
            if ( !v.empty() ) { wf = &v; break; }
    }
    if ( !wf || wf->empty() )
        return; // disk-only not yet loaded; nothing to show

    // The snapshot may have been captured on a different grid — only ever feed
    // the panel exactly the captured data.
    const int N_c = (int)( s.N_c ? s.N_c : ctx.system().p.N_c );
    const int N_r = (int)( s.N_r ? s.N_r : ctx.system().p.N_r );
    if ( N_c <= 0 || N_r <= 0 || (int)wf->size() < N_c * N_r )
        return;

    // Feed the snapshot state into the embedded panel as a result panel so the
    // 2D / 1D / 3D views, scales, colormaps and colorbars behave exactly as in
    // the Matrix View windows. result_dirty makes renderMatrixPanelBody re-blit
    // (and re-size its image to N_c x N_r) on the next call.
    frame_panel_.selected          = -1; // never bound to the live registry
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

    ImGui::SetNextWindowSize( ImVec2( 640, 700 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Snapshot Preview##snapprev", &open ) ) {
        endWindow();
        return;
    }

    ImGui::TextUnformatted( s.label.c_str() );
    ImGui::SameLine();
    ImGui::TextDisabled( "t = %.4g ps", (double)s.time );
    ImGui::Separator();

    // Field selector: the snapshot's captured state components, labelled from
    // the active system document. Empty when nothing was captured.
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
            ImGui::SetNextItemWidth( 240.f );
            if ( ImGui::BeginCombo( "##snaprev_field", fields[cur].second.c_str() ) ) {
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
        ImGui::TextWrapped( "Snapshot has no RAM matrix data (disk-only, not loaded). "
                            "Restore it first, or it will load on restore." );
    } else {
        if ( reload_ || built_index_ != snapshot_index )
            loadField( ctx, field_ );
        // A full MatrixPanel body (2D / 1D / 3D + scales + colormaps +
        // colorbars), exactly like the Matrix View windows.
        if ( ImGui::BeginChild( "##snaprev_plot", ImVec2( 0.f, kPreviewPlotHeight ),
                                ImGuiChildFlags_Borders ) )
            renderMatrixPanelBody( ctx, frame_panel_ );
        ImGui::EndChild();
    }

    ImGui::Separator();

    if ( ImGui::CollapsingHeader( "Parameters", ImGuiTreeNodeFlags_DefaultOpen ) ) {
        if ( ImGui::BeginTable( "##snaprev_params", 2,
                                ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg ) ) {
            ImGui::TableSetupColumn( "Parameter", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableSetupColumn( "Value", ImGuiTableColumnFlags_WidthStretch );
            ImGui::TableHeadersRow();
            for ( const auto& d : ParameterRegistry::all() ) {
                if ( !d.runtime_updatable ) continue;
                // General keys carry a KernelParameters field; system parameters
                // are captured by name from the system-value store.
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
                    continue; // not captured in the snapshot
                }
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 );
                ImGui::TextUnformatted( d.display_name );
                ImGui::TableSetColumnIndex( 1 );
                ImGui::TextUnformatted( buf );
            }
            ImGui::EndTable();
        }
    }

    if ( ImGui::CollapsingHeader( "Envelopes", ImGuiTreeNodeFlags_DefaultOpen ) ) {
        for ( const auto& [key, run] : s.envelopes ) {
            int spatial = 0;
            for ( char c : run ) if ( c == '\n' ) spatial++;
            ImGui::TextUnformatted( key.c_str() );
            ImGui::SameLine();
            ImGui::TextDisabled( "%d component(s)", spatial );
        }
        if ( s.envelopes.empty() )
            ImGui::TextDisabled( "(no envelopes captured)" );
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
