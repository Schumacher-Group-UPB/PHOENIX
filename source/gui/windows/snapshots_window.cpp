/**
 * @file snapshots_window.cpp
 * @brief Snapshots window: the stored list with take, restore, compare and preview actions.
 */

#ifdef SFML_RENDER

#include "gui/windows/snapshots_window.hpp"

#include <climits>
#include <cstdio>
#include <cstring>
#include <string>
#include "imgui.h"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/timeline_recorder.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/snapshot_manager.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief Icon of where a snapshot's data lives.
 * @param[in] storage [SnapshotStorage] Storage of the snapshot.
 * @return [const char*] Icon glyph: memory, disk or both.
 */
const char* storageIcon( SnapshotStorage storage ) {
    switch ( storage ) {
        case SnapshotStorage::Disk: return ICON_FLOPPY;
        case SnapshotStorage::Both: return ICON_FLOPPY ICON_DATABASE;
        default:                    return ICON_DATABASE;
    }
}

/**
 * @brief Name of a snapshot storage kind.
 * @param[in] storage [SnapshotStorage] Storage of the snapshot.
 * @return [const char*] "RAM", "Disk" or "Both".
 */
const char* storageName( SnapshotStorage storage ) {
    switch ( storage ) {
        case SnapshotStorage::Disk: return "Disk";
        case SnapshotStorage::Both: return "Both";
        default:                    return "RAM";
    }
}

}

void SnapshotsWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowPos( ImVec2( 310, 40 ), ImGuiCond_FirstUseEver );
    if ( !beginWindow( ctx, "Snapshots##snap", &open, 0, WindowSize::Small ) ) {
        endWindow();
        return;
    }

    Actions actions = renderToolbar( ctx );
    if ( rename_requested_ ) {
        ImGui::OpenPopup( "Rename Snapshot##snpren" );
        rename_requested_ = false;
    }
    renderRenameModal( ctx );
    actions.take |= renderList( ctx );
    applyActions( ctx, actions );

    endWindow();
}

SnapshotsWindow::Actions SnapshotsWindow::renderToolbar( GuiContext& ctx ) {
    auto&      snapshots     = ctx.snapshots;
    const bool live          = ctx.hasSolver();
    const bool has_selection = snapshots.hasSelection();
    Actions    actions;

    windowToolbarBegin();
    {
        ScopedDisabled lock( !live );
        actions.take = toolbarButton( ICON_LAYER_GROUP, "Take##snaptake",
                                      "Copy the current wavefunctions and parameters into a new snapshot (S)." );
    }
    {
        ScopedDisabled lock( !has_selection || !live );
        actions.restore = toolbarButton( ICON_ROTATE_LEFT, "Restore##snaprestore",
                                         "Put the selected snapshot back into the running solver. The scope is set under More." );
    }
    {
        ScopedDisabled lock( !has_selection );
        if ( toolbarButton( ICON_CHART_SIMPLE, "Compare##snapcmp",
                            "Compare the selected snapshot with the live state or another snapshot: side by side, "
                            "difference, and metrics." ) )
            ctx.windows.snapshot_compare.openCompareSnapshot( ctx, snapshots.selected );
    }
    toolbarPopover( "more", ICON_SLIDERS, "More", [&] { renderMoreBody( ctx, actions ); }, ToolbarSide::Right,
                    "Preview, rename, delete, restore scope, storage, reset to initial" );
    windowToolbarEnd();
    return actions;
}

void SnapshotsWindow::renderStorageBody( GuiContext& ctx ) {
    auto& snapshots = ctx.snapshots;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Keep new snapshots in" );
    int mode = (int)snapshots.storage_mode;
    const SegmentItem mode_items[] = { { "RAM", Theme::accent() }, { "Disk", Theme::accent() }, { "Both", Theme::accent() } };
    if ( segmentedSingle( "##snap_mode", mode_items, 3, mode ) ) snapshots.storage_mode = (SnapshotStorage)mode;
    attachTooltip( "Where NEW snapshots are kept: host memory, disk, or both." );

    (void)inlineInt( "Keep at most", "##snap_max", &snapshots.max_snapshots, 1, INT_MAX, Layout::fieldXs() );
    if ( snapshots.max_snapshots < 1 ) snapshots.max_snapshots = 1;
    attachTooltip( "Host-RAM cap: beyond this many, the oldest snapshot is dropped automatically." );
    ImGui::TextDisabled( "Using %.1f MB of host memory", (double)snapshots.storedBytes() / ( 1024.0 * 1024.0 ) );
}

void SnapshotsWindow::renderRestoreScope( bool for_reset ) {
    bool m = ( reset_flags_ & SystemParameters::ResetMatrices ) != 0;
    bool p = ( reset_flags_ & SystemParameters::ResetParams ) != 0;
    bool e = ( reset_flags_ & SystemParameters::ResetEnvelopes ) != 0;
    if ( labeledSwitch( "Wavefunction and reservoir", m ) ) reset_flags_ ^= SystemParameters::ResetMatrices;
    attachTooltip( for_reset ? "Restore the wavefunction and reservoir to their initial state and clear the\n"
                               "Runge-Kutta scratch buffers. Pumps, pulses, potentials and masks are left alone."
                             : "Restore the wavefunction and reservoir of the selected snapshot and clear the\n"
                               "Runge-Kutta scratch buffers. Pumps, pulses, potentials and masks are left alone." );
    if ( labeledSwitch( "Parameters", p ) ) reset_flags_ ^= SystemParameters::ResetParams;
    attachTooltip( for_reset ? "Restore the physics parameters (gammaC, g_c, ...) to the values the run started with."
                             : "Restore the physics parameters (gammaC, g_c, ...) to the selected snapshot's values." );
    if ( labeledSwitch( "Envelopes", e ) ) reset_flags_ ^= SystemParameters::ResetEnvelopes;
    attachTooltip( for_reset ? "Rebuild the pump, pulse, potential and FFT-mask matrices from the envelope\n"
                               "definitions the run started with."
                             : "Rebuild the pump, pulse, potential and FFT-mask matrices from the selected\n"
                               "snapshot's envelope definitions." );
}

void SnapshotsWindow::renderMoreBody( GuiContext& ctx, Actions& actions ) {
    auto&      snapshots     = ctx.snapshots;
    const bool live          = ctx.hasSolver();
    const bool has_selection = snapshots.hasSelection();

    sectionHeader( "Selected snapshot" );
    {
        ScopedDisabled lock( !has_selection );
        if ( ghostButton( ICON_EYE "  Preview##snapprev" ) ) ctx.windows.snapshot_preview.openFor( snapshots.selected );
        attachTooltip( "Look at the stored fields and parameters of the selected snapshot (double-click a row)." );
        ImGui::SameLine();
        if ( ghostButton( "Rename##snapren" ) && has_selection ) {
            rename_requested_ = true;
            ImGui::CloseCurrentPopup();
        }
        ImGui::SameLine();
        ScopedDisabled live_lock( !live );
        if ( dangerButton( "Delete##snapdel" ) ) actions.remove = true;
    }

    sectionHeader( "Restore scope" );
    ImGui::TextDisabled( "What Restore and Reset to initial put back:" );
    renderRestoreScope( false );

    sectionHeader( "Storage" );
    renderStorageBody( ctx );

    sectionHeader( "Run" );
    {
        ScopedDisabled lock( !live );
        if ( dangerButton( "Reset to initial##snapresetinit" ) ) actions.restore_initial = true;
    }
    attachTooltip( "Put the run back to its starting state, using the restore scope above." );
}

void SnapshotsWindow::renderRenameModal( GuiContext& ctx ) {
    auto& snapshots = ctx.snapshots;
    if ( !ImGui::BeginPopupModal( "Rename Snapshot##snpren", nullptr, ImGuiWindowFlags_AlwaysAutoResize ) ) return;
    if ( ImGui::IsWindowAppearing() && snapshots.hasSelection() ) {
        std::strncpy( rename_buf_, snapshots.snapshots[snapshots.selected].label.c_str(), sizeof( rename_buf_ ) - 1 );
        rename_buf_[sizeof( rename_buf_ ) - 1] = '\0';
    }
    ImGui::SetNextItemWidth( Layout::fieldXxl() );
    ImGui::InputText( "##snaprenin", rename_buf_, sizeof( rename_buf_ ) );
    if ( accentButton( "OK##snapren_ok" ) ) {
        if ( snapshots.hasSelection() ) snapshots.snapshots[snapshots.selected].label = rename_buf_;
        ImGui::CloseCurrentPopup();
    }
    ImGui::SameLine();
    if ( ghostButton( "Cancel##snapren_can" ) ) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

bool SnapshotsWindow::renderList( GuiContext& ctx ) {
    auto& snapshots = ctx.snapshots;

    if ( snapshots.snapshots.empty() ) {
        return emptyState( ICON_LAYER_GROUP,
                           ctx.hasSolver() ? "No snapshots yet. Take one to restore this state later or to compare it with a later one."
                                           : "No snapshots. Start a run to take one; snapshots stay here after the run ends.",
                           ctx.hasSolver() ? "Take snapshot##snapempty" : nullptr );
    }

    const float footer = ImGui::GetTextLineHeightWithSpacing();
    if ( beginDataTable( "##snaps",
                         { { "Snapshot" }, { axisLabel( "Time", Unit::Kind::Time ).c_str(), ImGuiTableColumnFlags_WidthFixed, 100.f } },
                         ImGuiTableFlags_ScrollY, ImVec2( 0.f, -footer ) ) ) {
        for ( int i = 0; i < (int)snapshots.snapshots.size(); ++i ) {
            const auto& s = snapshots.snapshots[i];
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            const bool        timed = s.label.rfind( "t = ", 0 ) == 0;
            const std::string name  = timed ? "Snapshot " + std::to_string( i + 1 ) : s.label;
            const std::string label = std::string( storageIcon( s.storage ) ) + "  " + name + "##snaprow" + std::to_string( i );
            if ( ImGui::Selectable( label.c_str(), i == snapshots.selected,
                                    ImGuiSelectableFlags_SpanAllColumns | ImGuiSelectableFlags_AllowDoubleClick ) ) {
                snapshots.selected = i;
                if ( ImGui::IsMouseDoubleClicked( ImGuiMouseButton_Left ) ) ctx.windows.snapshot_preview.openFor( i );
            }
            if ( ImGui::IsItemHovered() )
                showTooltipf( "Kept in %s, grid %u x %u", storageName( s.storage ), (unsigned)s.N_c, (unsigned)s.N_r );
            ImGui::TableSetColumnIndex( 1 );
            ImGui::TextUnformatted( formatValue( s.time, Unit::Kind::Time, false ).c_str() );
        }
        endDataTable();
    }
    ImGui::TextDisabled( "%d of %d kept, %.1f MB in memory. Double-click to preview.", (int)snapshots.snapshots.size(),
                         snapshots.max_snapshots, (double)snapshots.storedBytes() / ( 1024.0 * 1024.0 ) );
    return false;
}

void SnapshotsWindow::applyActions( GuiContext& ctx, const Actions& actions ) {
    const bool requested = actions.take || actions.restore || actions.remove || actions.restore_initial;
    if ( !requested || !ctx.hasSolver() ) return;

    auto&   snapshots = ctx.snapshots;
    auto&   sys       = ctx.system();
    Solver& solver    = ctx.solver();
    ScopedSolverPause pause( ctx.solver_ctl );
    if ( !pause.confirmed() ) {
        ctx.notifications.push( NotificationLevel::Warning, "Snapshot action skipped",
                                "The solver could not be paused in time. Pause the run and try again." );
        return;
    }

    if ( actions.take ) snapshots.take( solver );
    if ( actions.remove ) snapshots.removeSelected( solver );
    if ( actions.restore ) snapshots.restoreSelected( solver, reset_flags_ );
    if ( actions.restore_initial ) snapshots.restoreInitial( solver, reset_flags_ );

    if ( actions.restore || actions.restore_initial ) {
        solver.parameters_are_dirty.store( true );
        ctx.matrices.build( solver );
        ctx.envelopes.build( solver );
    }

    if ( actions.take && !snapshots.snapshots.empty() )
        ctx.timeline_recorder.record( EventCategory::Snapshot, "snapshot", snapshots.snapshots.back().label, sys.iteration, sys.p.t );
    if ( actions.restore && snapshots.hasSelection() )
        ctx.timeline_recorder.record( EventCategory::Snapshot, "restore", snapshots.snapshots[snapshots.selected].label,
                                      sys.iteration, sys.p.t );
}

}

#endif
