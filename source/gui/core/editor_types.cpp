/**
 * @file editor_types.cpp
 * @brief Editor type table, window-id lookup and the open/focus action of the type switcher.
 */

#ifdef SFML_RENDER

#include "gui/core/editor_types.hpp"

#include <cstring>

#include "imgui.h"
#include "imgui_internal.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/window_dispatch.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/panels/matrix_panel_window.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

const std::vector<EditorType>& editorTypes() {
    static const std::vector<EditorType> kTypes = {
        { EditorKind::Matrix, Icon::kMatrix, "Matrix" },
        { EditorKind::TimeEvolution, Icon::kTimeEvolution, "Time evolution" },
        { EditorKind::Spectrum, Icon::kSpectrum, "Spectrum" },
        { EditorKind::Kymograph, Icon::kKymograph, "Kymograph" },
        { EditorKind::Topology, Icon::kTopology, "Topology" },
        { EditorKind::Observables, Icon::kObservables, "Observables" },
        { EditorKind::Mode, Icon::kMode, "Mode overlap" },
        { EditorKind::Monitor, Icon::kMonitor, "Monitor" },
        { EditorKind::RunReport, Icon::kRunReport, "Run report" },
        { EditorKind::Timeline, Icon::kTimeline, "Timeline" },
        { EditorKind::History, Icon::kHistory, "History browser" },
        { EditorKind::SnapshotCompare, Icon::kSnapshotCompare, "Snapshot compare" },
        { EditorKind::Benchmark, Icon::kBenchmark, "Benchmark" },
        { EditorKind::Runstring, Icon::kRunstring, "Runstring" },
        { EditorKind::Envelope, Icon::kEnvelopeViewport, "Envelope editor" },
        { EditorKind::EnvelopeView, Icon::kEnvelopeView, "Envelope view" },
        { EditorKind::DtSchedule, Icon::kDtSchedule, "\xCE\x94t schedule" },
        { EditorKind::Shortcuts, Icon::kShortcuts, "Shortcuts" },
    };
    return kTypes;
}

const EditorType* editorTypeOf( const char* title_id ) {
    struct Rule {
        const char* needle;
        EditorKind  kind;
    };
    static const Rule kRules[] = {
        { "###view_", EditorKind::Matrix },        { "###enved_", EditorKind::Envelope },
        { "###moderef_", EditorKind::Envelope },   { "##tevfft", EditorKind::Spectrum },
        { "##envview", EditorKind::EnvelopeView },
        { "##tev", EditorKind::TimeEvolution },    { "##kymo", EditorKind::Kymograph },
        { "##topo", EditorKind::Topology },        { "##obs", EditorKind::Observables },
        { "##mode", EditorKind::Mode },            { "##ovw", EditorKind::Monitor },
        { "##runsum", EditorKind::RunReport },     { "##timeline", EditorKind::Timeline },
        { "##histmat", EditorKind::History },      { "##snapcmp", EditorKind::SnapshotCompare },
        { "##snapprev", EditorKind::SnapshotCompare }, { "##bench", EditorKind::Benchmark },
        { "##rswin", EditorKind::Runstring },      { "##dtsched", EditorKind::DtSchedule },
        { "##keys", EditorKind::Shortcuts },       { "FFT##", EditorKind::Spectrum },
    };
    for ( const Rule& r : kRules ) {
        if ( !std::strstr( title_id, r.needle ) ) continue;
        for ( const EditorType& t : editorTypes() )
            if ( t.kind == r.kind ) return &t;
    }
    return nullptr;
}

namespace {

/**
 * @brief Opens (or focuses) one editor, docking it into @p dock_id when that is not 0.
 * @param[in,out] ctx [GuiContext&] GUI context whose windows, panels and editors are used.
 * @param[in] kind [EditorKind] Type to open: matrix views and envelope editors get a new instance, singletons are opened or moved.
 * @param[in] dock_id [ImGuiID] Dock node the editor is placed into, or 0 for its default place.
 * @return [bool] true when an editor was opened or moved; false when an envelope editor request created nothing (it only focused an existing editor or found no target).
 */
bool openEditor( GuiContext& ctx, EditorKind kind, ImGuiID dock_id ) {
    auto& w = ctx.windows;
    const auto show = [&]( bool& open, const char* id ) {
        open = true;
        if ( dock_id != 0 ) ImGui::DockBuilderDockWindow( id, dock_id );
        ImGui::SetWindowFocus( id );
    };
    switch ( kind ) {
        case EditorKind::Matrix:
            ctx.panels.add( ctx, 0 );
            if ( dock_id != 0 ) ctx.panels.panels.back().saved_dock_id = dock_id;
            break;
        case EditorKind::Envelope:
            if ( !ctx.env_editors.add( ctx ) ) return false;
            if ( dock_id != 0 ) ctx.env_editors.panels.back().saved_dock_id = dock_id;
            break;
        case EditorKind::EnvelopeView:    show( ctx.env_editors.view_open, kEnvelopeViewWindowId ); break;
        case EditorKind::TimeEvolution:   show( w.tracked_points.open, "Time Evolution##tev" ); break;
        case EditorKind::Spectrum:        show( w.tracked_points.show_fft_, "Time Evolution FFT##tevfft" ); break;
        case EditorKind::Kymograph:       show( w.tracked_cuts.open, "Kymograph##kymo" ); break;
        case EditorKind::Topology:        show( w.topology.open, "Topology##topo" ); break;
        case EditorKind::Observables:     show( w.observables.open, "Observables##obs" ); break;
        case EditorKind::Mode:            show( w.mode.open, "Mode##mode" ); break;
        case EditorKind::Monitor:         show( w.overview.open, "Overview##ovw" ); break;
        case EditorKind::RunReport:       show( w.run_summary.open, "Run Summary##runsum" ); break;
        case EditorKind::Timeline:        show( w.timeline.open, "Timeline##timeline" ); break;
        case EditorKind::History:         show( w.history_matrix.open, "History Matrix##histmat" ); break;
        case EditorKind::SnapshotCompare: show( w.snapshot_compare.open, "Snapshot Compare##snapcmp" ); break;
        case EditorKind::Benchmark:       show( w.benchmark.open, "Benchmarking##bench" ); break;
        case EditorKind::Runstring:
            show( w.runstring.open, "Runstring##rswin" );
            ctx.syncAnalysisSpecs();
            w.runstring.refresh( ctx.system() );
            break;
        case EditorKind::DtSchedule:      show( w.dt_schedule.open, "Δt Schedule##dtsched" ); break;
        case EditorKind::Shortcuts:       show( w.shortcuts.open, "Keyboard Shortcuts##keys" ); break;
    }
    return true;
}

/**
 * @brief The dock node a window currently sits in.
 * @param[in] title_id [const std::string&] ImGui id of the window.
 * @return [ImGuiID] Node id, or 0 for a floating or unknown window.
 */
ImGuiID dockNodeOf( const std::string& title_id ) {
    const ImGuiWindow* win = ImGui::FindWindowByName( title_id.c_str() );
    if ( !win ) return 0;
    return win->DockNode ? win->DockNode->ID : win->DockId;
}

}

void requestEditor( GuiContext& ctx, EditorKind kind, const std::string& source_id, bool replace ) {
    ctx.editor_requests.push_back( { kind, source_id, replace } );
}

void processEditorRequests( GuiContext& ctx ) {
    ctx.panels.flushResults( ctx );
    if ( ctx.editor_requests.empty() ) return;
    const std::vector<EditorRequest> requests = std::move( ctx.editor_requests );
    ctx.editor_requests.clear();

    for ( const EditorRequest& r : requests ) {
        const bool replacing = r.replace && !r.source_id.empty();
        const ImGuiID dock_id = replacing ? dockNodeOf( r.source_id ) : 0;
        const bool last_view  = replacing && ( r.source_id == kMatrixPlaceholderWindowId ||
                                ( ctx.panels.panels.size() == 1 && ctx.panels.panels.front().title == r.source_id ) );
        if ( r.kind == EditorKind::Matrix ) ctx.show_matrix_placeholder = true;
        if ( !openEditor( ctx, r.kind, dock_id ) || !replacing ) continue;

        const WindowTable  table  = buildWindowTable( ctx );
        const WindowEntry* source = findWindow( table, r.source_id );
        if ( source && source->open ) *source->open = false;
        if ( last_view && r.kind != EditorKind::Matrix ) ctx.show_matrix_placeholder = false;
    }
}
}

#endif
