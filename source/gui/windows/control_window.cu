#ifdef SFML_RENDER

#include "gui/windows/control_window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <variant>
#include <vector>
#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/dock_layout.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/render_window.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/mini_plot.hpp"
#include "gui/windows/snapshot_manager.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

void ControlWindow::render( GuiContext& ctx ) {
    ImGui::SetNextWindowSize( ImVec2( 290, 520 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Control##ctrl", nullptr );

    if ( ImGui::CollapsingHeader( "Simulation", ImGuiTreeNodeFlags_DefaultOpen ) )
        renderSimulationStats( ctx );

    if ( ImGui::CollapsingHeader( "Control", ImGuiTreeNodeFlags_DefaultOpen ) )
        renderSimulationControls( ctx );

    if ( ImGui::CollapsingHeader( "Views", ImGuiTreeNodeFlags_DefaultOpen ) )
        renderViewsSection( ctx );

    ImGui::Separator();
    ImGui::TextDisabled( "[Space] Pause    [S] Snapshot    [T] Tile    [N] New view    [E] Envelope Editor" );

    endWindow();
}

void ControlWindow::renderSimulationStats( GuiContext& ctx ) {
    auto&        sys     = ctx.system();
    const double sim_t   = ctx.frame.simulation_time;
    const double elapsed = ctx.frame.elapsed_time;
    const size_t iter    = ctx.frame.iterations;

    // Record dt every frame
    dt_history_.push_back( (float)sys.p.dt );
    trimFront( dt_history_, kDtHistMax );

    // Two-column layout: labels left, dt mini-plot right
    if ( ImGui::BeginTable( "##sim_stats", 2, ImGuiTableFlags_None ) ) {
        ImGui::TableSetupColumn( "labels", ImGuiTableColumnFlags_WidthStretch, 0.55f );
        ImGui::TableSetupColumn( "plot",   ImGuiTableColumnFlags_WidthStretch, 0.45f );
        ImGui::TableNextRow();

        ImGui::TableSetColumnIndex( 0 );
        ImGui::Text( "t     = %.4f ps", (double)sys.p.t );
        ImGui::Text( "t_max = %.4f ps", (double)sys.t_max );
        ImGui::Text( "dt    = %.4e ps", (double)sys.p.dt );

        ImGui::TableSetColumnIndex( 1 );
        if ( (int)dt_history_.size() >= 2 ) {
            const std::vector<float> dtv( dt_history_.begin(), dt_history_.end() );
            ImDrawList*  dl    = ImGui::GetWindowDrawList();
            const ImVec2 p0    = ImGui::GetCursorScreenPos();
            const float  col_w = ImGui::GetContentRegionAvail().x;
            const float  col_h = 3.f * ImGui::GetTextLineHeightWithSpacing();
            const ImVec2 p1( p0.x + col_w, p0.y + col_h );
            char overlay[32];
            snprintf( overlay, sizeof( overlay ), "dt=%.2e", dtv.back() );
            drawMiniHistPlot( dl, p0, p1, dtv.data(), (int)dtv.size(),
                              IM_COL32( 137, 224, 180, 220 ), overlay );
            ImGui::Dummy( ImVec2( col_w, col_h ) );
        }

        ImGui::EndTable();
    }

    ImGui::PushStyleColor( ImGuiCol_PlotHistogram, ImVec4( 0.537f, 0.706f, 0.980f, 0.85f ) );
    ImGui::ProgressBar( (float)( sys.p.t / sys.t_max ), ImVec2( -1, 0 ) );
    ImGui::PopStyleColor();
    if ( elapsed > 0.0 ) {
        // Update rolling-average history
        rate_history_.push_back( { sim_t, elapsed } );
        trimFront( rate_history_, kRateHistMax );

        ImGui::Text( "ps/s : %.1f", sim_t / elapsed );
        ImGui::Text( "it/s : %.0f", (double)iter / elapsed );
        ImGui::Text( "FPS  : %d",   ctx.window.fps );

        // Rolling-average ETA
        double eta_s = -1.0;
        if ( rate_history_.size() >= 2 ) {
            const auto& oldest = rate_history_.front();
            const auto& newest = rate_history_.back();
            double dt_wall = newest.elapsed - oldest.elapsed;
            double dt_sim  = newest.sim_t - oldest.sim_t;
            if ( dt_wall > 1e-9 && dt_sim > 0.0 ) {
                double rate  = dt_sim / dt_wall;
                double t_rem = (double)sys.t_max - sim_t;
                if ( t_rem > 0.0 )
                    eta_s = t_rem / rate;
            }
        }

        if ( eta_s >= 0.0 ) {
            int h = (int)eta_s / 3600;
            int m = ( (int)eta_s % 3600 ) / 60;
            int s = (int)eta_s % 60;
            if ( h > 0 )
                ImGui::Text( "ETA  : %dh %02dm", h, m );
            else if ( m > 0 )
                ImGui::Text( "ETA  : %dm %02ds", m, s );
            else
                ImGui::Text( "ETA  : %ds", s );
        } else {
            ImGui::TextDisabled( "ETA  : --" );
        }
    }
}

void ControlWindow::renderSimulationControls( GuiContext& ctx ) {
    auto& sys       = ctx.system();
    auto& snapshots = ctx.snapshots;

    const bool paused = ctx.solver_ctl.paused();
    if ( !paused ) {
        ImGui::PushStyleColor( ImGuiCol_Button,        ImVec4( 0.20f, 0.55f, 0.35f, 0.8f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, ImVec4( 0.20f, 0.65f, 0.40f, 0.9f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonActive,  ImVec4( 0.15f, 0.45f, 0.30f, 1.0f ) );
    } else {
        ImGui::PushStyleColor( ImGuiCol_Button,        ImVec4( 0.70f, 0.35f, 0.15f, 0.8f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonHovered, ImVec4( 0.80f, 0.40f, 0.15f, 0.9f ) );
        ImGui::PushStyleColor( ImGuiCol_ButtonActive,  ImVec4( 0.60f, 0.30f, 0.10f, 1.0f ) );
    }
    if ( ImGui::Button( paused ? "Resume##ctrl" : "Pause##ctrl" ) )
        ctx.solver_ctl.togglePaused();
    ImGui::PopStyleColor( 3 );

    ImGui::SameLine();
    // Stop: end the run, keep everything it produced. Only a REQUEST is raised
    // here. The teardown freezes every panel, detaches the matrix registry and
    // destroys the solver — none of which may happen mid-frame, with this and
    // every other window still rendering against exactly those objects. GuiApp
    // consumes the flag at a frame boundary, the same deferral the layout
    // save/load requests use.
    ImGui::BeginDisabled( !ctx.hasSolver() );
    if ( ImGui::Button( "Stop##ctrl" ) )
        ctx.pending_stop = true;
    ImGui::EndDisabled();
    attachTooltip( "End the run: finalize output, then destroy the solver.\n"
                   "Panels, plots, tracked points/cuts and snapshots are kept as results.\n"
                   "The window stays open." );

    ImGui::Separator();

    ImGui::Text( "Snapshots" );
    // Storage mode for new snapshots: RAM / Disk / Both.
    {
        const char* mode_names[] = { "RAM", "Disk", "Both" };
        int mode = (int)snapshots.storage_mode;
        ImGui::SetNextItemWidth( 90.f );
        if ( ImGui::Combo( "##snap_mode", &mode, mode_names, 3 ) )
            snapshots.storage_mode = (SnapshotStorage)mode;
        ImGui::SameLine();
        ImGui::TextDisabled( "storage" );
    }
    if ( ImGui::BeginListBox( "##snaps", ImVec2( -1, 80 ) ) ) {
        for ( int i = 0; i < (int)snapshots.snapshots.size(); ++i ) {
            const auto& s = snapshots.snapshots[i];
            bool selected = ( i == snapshots.selected );
            char buf[256];
            const char* icon = s.storage == SnapshotStorage::Disk ? "\xe2\x97\x8f"   // ●
                             : s.storage == SnapshotStorage::Both ? "\xe2\x97\x8b\xe2\x97\x8f" // ○●
                             : "\xe2\x97\x8b"; // ○
            snprintf( buf, sizeof( buf ), "%s %s", icon, s.label.c_str() );
            if ( ImGui::Selectable( buf, selected ) )
                snapshots.selected = i;
            if ( selected )
                ImGui::SetItemDefaultFocus();
        }
        ImGui::EndListBox();
    }
    bool take_snap = ImGui::Button( "Snapshot" );
    ImGui::SameLine();
    const bool has_selection = snapshots.hasSelection();
    if ( !has_selection ) ImGui::BeginDisabled();
    bool delete_snap = ImGui::Button( "Delete" );
    ImGui::SameLine();
    if ( ImGui::SmallButton( "Rename##snapren" ) && has_selection )
        ImGui::OpenPopup( "Rename Snapshot##snpren" );
    bool restore_snap = ImGui::Button( "Restore Selected" );
    ImGui::SameLine();
    renderResetFlagsPopup( "##restore_snap_opts" );
    if ( !has_selection ) ImGui::EndDisabled();
    bool restore_initial = ImGui::Button( "Reset to Initial" );
    ImGui::SameLine();
    renderResetFlagsPopup( "##reset_initial_opts" );
    ImGui::Separator();
    // Preview the selected snapshot in a separate window (matrix + params).
    if ( !has_selection ) ImGui::BeginDisabled();
    if ( ImGui::Button( "Preview##snapprev" ) && snapshots.hasSelection() )
        ctx.windows.snapshot_preview.openFor( snapshots.selected );
    if ( !has_selection ) ImGui::EndDisabled();

    if ( ImGui::BeginPopupModal( "Rename Snapshot##snpren", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
        if ( ImGui::IsWindowAppearing() && has_selection ) {
            std::strncpy( snap_rename_buf_, snapshots.snapshots[snapshots.selected].label.c_str(),
                          sizeof( snap_rename_buf_ ) - 1 );
            snap_rename_buf_[sizeof( snap_rename_buf_ ) - 1] = '\0';
        }
        ImGui::SetNextItemWidth( 280.f );
        ImGui::InputText( "##snaprenin", snap_rename_buf_, sizeof( snap_rename_buf_ ) );
        if ( ImGui::Button( "OK##snapren_ok" ) ) {
            if ( has_selection ) snapshots.snapshots[snapshots.selected].label = snap_rename_buf_;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        if ( ImGui::Button( "Cancel##snapren_can" ) ) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }

    // Snapshot take/restore/reset mutates solver matrices AND device memory
    // (setTo().hostToDeviceSync() writes the shared device_data_full staging
    // buffer that the solver thread also uses). Must run with the solver parked
    // or the GUI thread races the solver thread on host_data + CUDA graph memory.
    // Only pause when a snapshot action actually fired — pausing every frame
    // would thrash the solver and break the display update cadence.
    //
    // Snapshots are device state, so every one of these needs a live solver.
    // Today there always is one; the guard is what lets the next stage show this
    // window in a solver-less setup mode without dereferencing a null solver.
    const bool snap_action = ( take_snap || restore_snap || restore_initial || delete_snap ) && ctx.hasSolver();
    if ( snap_action ) {
        Solver& solver = ctx.solver();
        ScopedSolverPause pause( ctx.solver_ctl );
        if ( take_snap )         snapshots.take( solver );
        if ( delete_snap )       snapshots.removeSelected( solver );
        if ( restore_snap )      snapshots.restoreSelected( solver, reset_flags_ );
        if ( restore_initial )   snapshots.restoreInitial( solver, reset_flags_ );

        // Restore/reset may have re-initialized matrices (device pointers
        // changed) or rebuilt envelopes/params — force a CUDA graph recapture.
        if ( restore_snap || restore_initial ) {
            solver.parameters_are_dirty.store( true );
        }
    }

    // Gated on snap_action, not on the raw button flags: without a solver the
    // action above did not run, so there is nothing to record.
    if ( snap_action && take_snap && !snapshots.snapshots.empty() )
        ctx.timeline_recorder.record(
            EventCategory::Snapshot, "snapshot",
            snapshots.snapshots.back().label,
            sys.iteration, sys.p.t );
    if ( snap_action && restore_snap && snapshots.hasSelection() )
        ctx.timeline_recorder.record(
            EventCategory::Snapshot, "restore",
            snapshots.snapshots[snapshots.selected].label,
            sys.iteration, sys.p.t );

    ImGui::Separator();

    // Timeline recording toggle
    {
        auto& rec = ctx.timeline_recorder;
        if ( rec.recording ) {
            ImGui::PushStyleColor( ImGuiCol_Button,        ImVec4( 0.70f, 0.15f, 0.15f, 0.8f ) );
            ImGui::PushStyleColor( ImGuiCol_ButtonHovered, ImVec4( 0.80f, 0.20f, 0.20f, 0.9f ) );
            ImGui::PushStyleColor( ImGuiCol_ButtonActive,  ImVec4( 0.60f, 0.10f, 0.10f, 1.0f ) );
        }
        if ( ImGui::Button( rec.recording ? "Stop Recording##rec" : "Start Recording##rec" ) )
            rec.toggleRecording();
        if ( rec.recording ) ImGui::PopStyleColor( 3 );
        ImGui::SameLine();
        // attached() is always true here (the recorder is bound to the session's
        // SystemParameters::timeline); guarded because the binding is rebindable.
        ImGui::Text( "%zu events", rec.attached() ? rec.timeline->eventCount() : (size_t)0 );
    }

    ImGui::Separator();

    // outputMatrices writes the shared device_data_full staging buffer that the
    // solver thread also uses (see comment above) — must run with the solver parked.
    // Disabled without a solver: the matrices to write are device-owned and do
    // not exist yet. Always enabled today.
    ImGui::BeginDisabled( !ctx.hasSolver() );
    if ( ImGui::Button( "Save matrices now" ) && ctx.hasSolver() ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        ctx.solver().outputMatrices( 0, sys.p.N_c, 0, sys.p.N_r, 1, "_manual" );
    }
    ImGui::EndDisabled();

    {
        const auto* d = ParameterRegistry::findParameter( "--outEvery" );
        if ( d && d->get && d->set ) {
            double out_every_d = 0.0;
            const ParamValue cur = d->get( sys );
            if ( auto* v = std::get_if<Type::real>( &cur ) )
                out_every_d = (double)*v;
            std::optional<double> new_val;
            ImGui::SetNextItemWidth( -1.f );
            // Apply on Enter/de-focus only, so typing a multi-digit value
            // doesn't pause the solver (and recapture CUDA graphs) per keystroke.
            if ( ImGui::InputDouble( "##outevery", &out_every_d, 0.0, 0.0, "%.6g",
                                     ImGuiInputTextFlags_EnterReturnsTrue ) )
                new_val = out_every_d;
            attachTooltip( "Output matrices every N ps (0 = disabled)" );
            if ( ImGui::Button( "\xc3\x97 2##out" ) ) {
                if ( out_every_d == 0.0 ) out_every_d = (double)sys.p.dt;
                new_val = out_every_d * 2.0;
            }
            ImGui::SameLine();
            if ( ImGui::Button( "\xc3\xb7 2##out" ) )
                new_val = std::max( (double)sys.p.dt, out_every_d / 2.0 );
            ImGui::SameLine();
            ImGui::TextDisabled( "out every (ps)" );

            if ( new_val ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                d->set( sys, ParamValue{ (Type::real)*new_val } );
                ctx.solver_ctl.markParametersDirty();
            }
        }
    }
}

void ControlWindow::renderViewsSection( GuiContext& ctx ) {
    if ( ImGui::Button( "Open new View" ) )
        ctx.panels.add( ctx, 0 );
    ImGui::SameLine();
    if ( ImGui::Button( "Tile##tile" ) )
        ctx.dock.tileViews( ctx.panels.openTitles() );
    ImGui::SameLine();
    if ( ImGui::Button( "Parameters..." ) )
        ctx.windows.parameters.open = !ctx.windows.parameters.open;
    ImGui::SameLine();
    if ( ImGui::Button( "Envelope Editor" ) )
        ctx.env_editors.add( ctx );
    ImGui::Separator();
    for ( auto& p : ctx.panels.panels ) {
        bool vis = p.open;
        if ( ImGui::Checkbox( stripImGuiId( p.title ).c_str(), &vis ) )
            p.open = vis;
    }
}

// Dropdown for selecting which state parts "Reset to Initial" / "Restore
// Selected" revert: matrices, parameters, envelopes (any combination).
// The flag bits match SystemParameters::ResetFlag.
bool ControlWindow::renderResetFlagsPopup( const char* id ) {
    bool changed = false;
    char btn[64];
    snprintf( btn, sizeof( btn ), "\xe2\x8b\xb1##%s", id ); // ⋱
    if ( ImGui::SmallButton( btn ) )
        ImGui::OpenPopup( id );
    if ( ImGui::BeginPopup( id ) ) {
        ImGui::TextUnformatted( "Restore:" );
        ImGui::Separator();
        bool m = ( reset_flags_ & SystemParameters::ResetMatrices )  != 0;
        bool p = ( reset_flags_ & SystemParameters::ResetParams )    != 0;
        bool e = ( reset_flags_ & SystemParameters::ResetEnvelopes ) != 0;
        if ( ImGui::Checkbox( "Matrices", &m ) ) { reset_flags_ ^= SystemParameters::ResetMatrices;  changed = true; }
        if ( ImGui::Checkbox( "Parameters", &p ) ) { reset_flags_ ^= SystemParameters::ResetParams;    changed = true; }
        if ( ImGui::Checkbox( "Envelopes", &e ) ) { reset_flags_ ^= SystemParameters::ResetEnvelopes; changed = true; }
        ImGui::Separator();
        if ( ImGui::Button( "All" ) ) { reset_flags_ = SystemParameters::ResetAll; changed = true; }
        ImGui::SameLine();
        if ( ImGui::Button( "None" ) ) { reset_flags_ = 0; changed = true; }
        ImGui::EndPopup();
    }
    return changed;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
