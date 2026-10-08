#ifdef SFML_RENDER

#include "gui/windows/snapshots_window.hpp"

#include <climits>
#include <cstdio>
#include <cstring>
#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/windows/snapshot_manager.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

void SnapshotsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    // An old imgui.ini may have no entry for this window, so give it a first-use
    // geometry that is not the origin. With a fresh layout the dock builder
    // places it in the left column instead (see createDefaultDockspace()).
    ImGui::SetNextWindowSize( ImVec2( 300, 330 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 310, 40 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Snapshots##snap", &open ) ) {
        endWindow();
        return;
    }

    auto& sys       = ctx.system();
    auto& snapshots = ctx.snapshots;

    // Snapshots are DEVICE state: taking, restoring, deleting and resetting all
    // need a live solver. The list itself is host memory and stays readable
    // after a Stop, which is why the window is listed in both modes and only
    // its actions are disabled.
    const bool live = ctx.hasSolver();

    // Storage / Actions / Reset are the setting groups; the stored-snapshot list
    // below is DATA and stays inline.

    // --- group bodies -------------------------------------------------------
    auto body_storage = [&]() {
        {
            int mode = (int)snapshots.storage_mode;
            const SegmentItem mode_items[] = { { "RAM", Theme::accent() },
                                               { "Disk", Theme::accent() },
                                               { "Both", Theme::accent() } };
            if ( segmentedSingle( "##snap_mode", mode_items, 3, mode ) )
                snapshots.storage_mode = (SnapshotStorage)mode;
        }
        attachTooltip( "Where NEW snapshots are kept: host memory, disk, or both." );

        (void)inlineInt( "Max snapshots", "##snap_max", &snapshots.max_snapshots, 1, INT_MAX, 70.f );
        if ( snapshots.max_snapshots < 1 ) snapshots.max_snapshots = 1;
        attachTooltip( "Host-RAM cap: beyond this many, the oldest snapshot is auto-trimmed." );
        ImGui::SameLine();
        ImGui::TextDisabled( "memory: %.1f MB", (double)snapshots.storedBytes() / ( 1024.0 * 1024.0 ) );
        attachTooltip( "Host RAM held by the stored wavefunction/reservoir snapshots." );
    };

    ImGui::SeparatorText( "Storage" );
    body_storage();

    ImGui::SeparatorText( "Stored" );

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
    if ( snapshots.snapshots.empty() )
        ImGui::TextDisabled( "No snapshots yet." );

    const bool has_selection = snapshots.hasSelection();

    // Action results consumed by the single pause block below; the IIFEs inside
    // the group bodies assign them.
    bool take_snap = false, restore_snap = false, delete_snap = false, restore_initial = false;

    auto body_actions = [&]() {
        take_snap = [&]() {
            ScopedDisabled lock( !live );
            return accentButton( "Take Snapshot##snaptake" );
        }();
        attachTooltip( "Copy the current wavefunctions and parameters into a new snapshot." );
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled( "[S]" );

        // Routine actions on the selection first...
        restore_snap = [&]() {
            ScopedDisabled lock( !has_selection || !live );
            const bool r = ghostButton( "Restore##snaprestore" );
            ImGui::SameLine();
            renderResetFlagsPopup( "##restore_snap_opts", /*for_reset*/ false );
            return r;
        }();
        ImGui::SameLine();
        // The preview window is only listed while a solver exists (it renders
        // device-captured wavefunctions), so opening it without one would raise a
        // flag nothing consumes.
        {
            ScopedDisabled lock( !has_selection || !live );
            if ( ghostButton( "Preview##snapprev" ) && has_selection )
                ctx.windows.snapshot_preview.openFor( snapshots.selected );
        }
        ImGui::SameLine();
        {
            ScopedDisabled lock( !has_selection );
            if ( ghostButton( "Rename##snapren" ) && has_selection )
                ImGui::OpenPopup( "Rename Snapshot##snpren" );
        }
        ImGui::SameLine();
        {
            ScopedDisabled lock( !has_selection );
            if ( ghostButton( "Compare##snapcmp" ) && has_selection )
                ctx.windows.snapshot_compare.openCompareSnapshot( ctx, snapshots.selected );
        }
        attachTooltip( "Open the comparison tool for this snapshot — side-by-side, a computed\n"
                       "difference/phase panel and a metric readout. The right side defaults to\n"
                       "the live state when a solver exists, else to a snapshot you pick." );

        // The modal is opened by the Rename button just above; it must be begun
        // in the same window scope so the popup id matches.
        if ( ImGui::BeginPopupModal( "Rename Snapshot##snpren", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) {
            if ( ImGui::IsWindowAppearing() && has_selection ) {
                std::strncpy( rename_buf_, snapshots.snapshots[snapshots.selected].label.c_str(),
                              sizeof( rename_buf_ ) - 1 );
                rename_buf_[sizeof( rename_buf_ ) - 1] = '\0';
            }
            ImGui::SetNextItemWidth( 280.f );
            ImGui::InputText( "##snaprenin", rename_buf_, sizeof( rename_buf_ ) );
            if ( accentButton( "OK##snapren_ok" ) ) {
                if ( has_selection ) snapshots.snapshots[snapshots.selected].label = rename_buf_;
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            if ( ghostButton( "Cancel##snapren_can" ) ) ImGui::CloseCurrentPopup();
            ImGui::EndPopup();
        }
    };

    auto body_reset = [&]() {
        // ...destructive ones; the reset group is the destructive half.
        delete_snap = [&]() {
            ScopedDisabled lock( !has_selection || !live );
            return dangerButton( "Delete##snapdel" );
        }();
        ImGui::SameLine();
        restore_initial = [&]() {
            ScopedDisabled lock( !live );
            return dangerButton( "Reset to Initial##snapresetinit" );
        }();
        ImGui::SameLine();
        renderResetFlagsPopup( "##reset_initial_opts", /*for_reset*/ true );
        attachTooltip( "Choose which parts Restore / Reset revert." );

        // One-line summary of what the current flag combination will reset, so the
        // user does not have to open the dropdown to find out.
        {
            std::string what;
            if ( reset_flags_ & SystemParameters::ResetMatrices )  what += "matrices";
            if ( reset_flags_ & SystemParameters::ResetParams )    what += ( what.empty() ? "" : ", " ) + std::string( "params" );
            if ( reset_flags_ & SystemParameters::ResetEnvelopes ) what += ( what.empty() ? "" : ", " ) + std::string( "envelopes" );
            ImGui::TextDisabled( "Will reset: %s", what.empty() ? "nothing" : what.c_str() );
        }
    };

    ImGui::SeparatorText( "Actions" );
    body_actions();

    ImGui::SeparatorText( "Reset" );
    body_reset();

    // Snapshot take/restore/reset mutates solver matrices AND device memory
    // (setTo().hostToDeviceSync() writes the shared device_data_full staging
    // buffer that the solver thread also uses). Must run with the solver parked
    // or the GUI thread races the solver thread on host_data + CUDA graph memory.
    // Only pause when a snapshot action actually fired — pausing every frame
    // would thrash the solver and break the display update cadence.
    //
    // Snapshots are device state, so every one of these needs a live solver.
    // The buttons above are disabled without one; the guard here is what keeps
    // that true for any other path into this block.
    const bool snap_action = ( take_snap || restore_snap || restore_initial || delete_snap ) && ctx.hasSolver();
    bool did_action = false;
    if ( snap_action ) {
        Solver& solver = ctx.solver();
        ScopedSolverPause pause( ctx.solver_ctl );
        // The guard can give up waiting if the solver thread does not park in
        // time (a long in-flight step). Mutating device matrices then races the
        // solver thread on host_data + CUDA graph memory, so refuse instead of
        // corrupting the run.
        if ( !pause.confirmed() ) {
            ctx.notifications.push( NotificationLevel::Warning, "Snapshot action skipped",
                                    "The solver could not be paused in time. Pause the run and try again." );
        } else {
            if ( take_snap )         snapshots.take( solver );
            if ( delete_snap )       snapshots.removeSelected( solver );
            if ( restore_snap )      snapshots.restoreSelected( solver, reset_flags_ );
            if ( restore_initial )   snapshots.restoreInitial( solver, reset_flags_ );

            // Restore/reset may have grown an envelope slot (ensureMatrix) or
            // otherwise rebuilt device storage — force a CUDA graph recapture
            // and re-resolve the GUI registries, whose raw DeviceMatrix
            // pointers would otherwise dangle.
            if ( restore_snap || restore_initial ) {
                solver.parameters_are_dirty.store( true );
                ctx.matrices.build( solver );
                ctx.envelopes.build( solver );
            }
            did_action = true;
        }
    }

    // Gated on did_action, not on the raw button flags: a refused pause (or no
    // solver) means the action never ran, so there is nothing to record.
    if ( did_action && take_snap && !snapshots.snapshots.empty() )
        ctx.timeline_recorder.record(
            EventCategory::Snapshot, "snapshot",
            snapshots.snapshots.back().label,
            sys.iteration, sys.p.t );
    if ( did_action && restore_snap && snapshots.hasSelection() )
        ctx.timeline_recorder.record(
            EventCategory::Snapshot, "restore",
            snapshots.snapshots[snapshots.selected].label,
            sys.iteration, sys.p.t );

    endWindow();
}

// Dropdown for selecting which state parts "Reset to Initial" / "Restore
// Selected" revert: matrices, parameters, envelopes (any combination).
// The flag bits match SystemParameters::ResetFlag.
bool SnapshotsWindow::renderResetFlagsPopup( const char* id, bool for_reset ) {
    bool changed = false;
    char btn[64];
    snprintf( btn, sizeof( btn ), ICON_CHEVRON_DOWN "##%s", id );
    if ( ghostButton( btn ) )
        ImGui::OpenPopup( id );
    if ( ImGui::BeginPopup( id ) ) {
        ImGui::TextUnformatted( "Restore:" );
        ImGui::Separator();
        bool m = ( reset_flags_ & SystemParameters::ResetMatrices )  != 0;
        bool p = ( reset_flags_ & SystemParameters::ResetParams )    != 0;
        bool e = ( reset_flags_ & SystemParameters::ResetEnvelopes ) != 0;
        if ( labeledSwitch( "Matrices", m ) ) { reset_flags_ ^= SystemParameters::ResetMatrices;  changed = true; }
        attachTooltip( for_reset
                           ? "Restore the wavefunction and reservoir to their initial state and clear the\n"
                             "Runge-Kutta scratch buffers. Pumps, pulses, potentials and masks are left\nalone."
                           : "Restore the wavefunction and reservoir of the selected snapshot and clear the\n"
                             "Runge-Kutta scratch buffers. Pumps, pulses, potentials and masks are left\nalone." );
        if ( labeledSwitch( "Parameters", p ) ) { reset_flags_ ^= SystemParameters::ResetParams;    changed = true; }
        attachTooltip( for_reset
                           ? "Restore the physics parameters (gammaC, g_c, ...) to the values the run started with."
                           : "Restore the physics parameters (gammaC, g_c, ...) to the selected snapshot's values." );
        if ( labeledSwitch( "Envelopes", e ) ) { reset_flags_ ^= SystemParameters::ResetEnvelopes; changed = true; }
        attachTooltip( for_reset
                           ? "Rebuild the pump, pulse, potential and FFT-mask matrices from the envelope\ndefinitions the run started with."
                           : "Rebuild the pump, pulse, potential and FFT-mask matrices from the selected\nsnapshot's envelope definitions." );
        ImGui::Separator();
        if ( ghostButton( "All" ) ) { reset_flags_ = SystemParameters::ResetAll; changed = true; }
        ImGui::SameLine();
        if ( ghostButton( "None" ) ) { reset_flags_ = 0; changed = true; }
        ImGui::EndPopup();
    }
    return changed;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
