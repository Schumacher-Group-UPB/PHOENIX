/**
 * @file editor_types.cpp
 * @brief Editor type table, window-id lookup and the open/focus action of the type switcher.
 */

#ifdef SFML_RENDER

#include "gui/core/editor_types.hpp"

#include <cstring>

#include "imgui.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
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

void openEditorType( GuiContext& ctx, EditorKind kind, bool new_instance ) {
    (void)new_instance;
    auto& w = ctx.windows;
    const auto show = [&]( bool& open, const char* id ) {
        open = true;
        ImGui::SetWindowFocus( id );
    };
    switch ( kind ) {
        case EditorKind::Matrix:          ctx.panels.add( ctx, 0 ); break;
        case EditorKind::Envelope:        ctx.env_editors.add( ctx ); break;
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
        case EditorKind::DtSchedule:      show( w.dt_schedule.open, "\xCE\x94t Schedule##dtsched" ); break;
        case EditorKind::Shortcuts:       show( w.shortcuts.open, "Keyboard Shortcuts##keys" ); break;
    }
}

}

#endif
