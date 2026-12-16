/**
 * @file properties_analysis_data.cpp
 * @brief The Analysis, Data and Developer rail tabs of the Properties window as kit lists and sections.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"

#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/detail/property_rows.hpp"
#include "gui/windows/properties_window.hpp"
#include "gui/windows/tracked_cuts.hpp"
#include "gui/windows/tracked_points.hpp"
#include "gui/windows/tracked_topology.hpp"
#include "gui/windows/window_registry.hpp"
#include "system/envelope_presets.hpp"

namespace PHOENIX::Gui {

namespace {

/**
 * @brief One row of an analysis list.
 */
struct AnalysisItem {
    std::string title;    ///< Row title.
    std::string subtitle; ///< Muted second line.
};

/**
 * @brief Draws one analysis section: a kit list of items plus the add / remove buttons and the open-view action.
 * "+" and the open-view button open the editor view, whose sidebar holds the creation form.
 * @param[in] id [const char*] Stable section id.
 * @param[in] icon [const char*] Section icon.
 * @param[in] title [const char*] Section title.
 * @param[in] items [const std::vector<AnalysisItem>&] Items to list.
 * @param[in] empty_text [const char*] Text shown when the list is empty.
 * @param[in,out] open [bool&] Open flag of the editor view.
 * @param[in] remove [const std::function<void( int )>&] Removes the item at an index, or empty when the list cannot remove.
 * @param[in,out] selected [int&] Selected item index.
 */
void analysisSection( const char* id, const char* icon, const char* title, const std::vector<AnalysisItem>& items, const char* empty_text, bool& open,
                      const std::function<void( int )>& remove, int& selected ) {
    const std::string badge = std::to_string( items.size() );
    SectionOpts       opts;
    opts.badge = badge.c_str();
    if ( sectionBegin( id, icon, title, opts ) ) {
        if ( items.empty() ) callout( CalloutKind::Info, empty_text );
        else {
            listBegin( ( std::string( id ) + "_list" ).c_str() );
            for ( int i = 0; i < (int)items.size(); ++i ) {
                ListRow row;
                row.icon     = icon;
                row.title    = items[(std::size_t)i].title.c_str();
                row.subtitle = items[(std::size_t)i].subtitle.empty() ? nullptr : items[(std::size_t)i].subtitle.c_str();
                row.selected = i == selected;
                if ( listRow( ( std::string( id ) + "_row" + std::to_string( i ) ).c_str(), row ) ) selected = i;
            }
            listEnd();
        }
        selected                = std::min( selected, (int)items.size() - 1 );
        const ListActions act = listButtons( remove && selected >= 0 );
        if ( act.add ) open = true;
        if ( act.remove && remove && selected >= 0 ) remove( selected );
        if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Open view" ).c_str() ) ) open = true;
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();
}

}

void PropertiesWindow::renderAnalysis( GuiContext& ctx ) {
    auto&                    w   = ctx.windows;
    PHOENIX::Analysis::AnalysisEngine* eng = ctx.analysisEngine();
    static int               sel_point = -1, sel_cut = -1, sel_topo = -1, sel_obs = -1, sel_mode = -1;

    std::vector<AnalysisItem> points, cuts, topo, obs, modes;
    for ( const auto& tp : ctx.tracked_points.points ) points.push_back( { pointDisplayName( ctx, tp ), tp.enabled ? "" : "hidden" } );
    for ( const auto& tc : ctx.tracked_cuts.cuts ) cuts.push_back( { tc.label, "" } );
    for ( const auto& tt : ctx.tracked_topologies.tracks ) topo.push_back( { tt.label, tt.matrix } );
    if ( eng ) {
        for ( int i = 0; i < eng->observableCount(); ++i ) {
            PHOENIX::Analysis::ObservableSeriesView v;
            if ( eng->observableAt( i, v ) ) obs.push_back( { v.name, v.reducer } );
        }
        for ( int i = 0; i < eng->modeCount(); ++i ) {
            PHOENIX::Analysis::ModeSeriesView v;
            if ( eng->modeAt( i, v ) ) modes.push_back( { v.matrix, v.tag.empty() ? "?" : v.tag } );
        }
    }

    analysisSection( "##an_points", Icon::kTrackPoint, "Tracked points", points, "No tracked points. Right-click a matrix view or open Time evolution.", w.tracked_points.open,
                     [&]( int i ) { w.tracked_points.removePoint( ctx, i ); }, sel_point );
    analysisSection( "##an_cuts", Icon::kLineCut, "Cuts", cuts, "No line cuts. Open Kymograph to add one.", w.tracked_cuts.open,
                     [&]( int i ) { w.tracked_cuts.removeCut( ctx, i ); }, sel_cut );
    analysisSection( "##an_topo", Icon::kTopology, "Topology tracks", topo, "No topology tracks. Open Topology to add one.", w.topology.open,
                     [&]( int i ) { ctx.tracked_topologies.remove( ctx, ctx.tracked_topologies.tracks[(std::size_t)i].engine_idx ); }, sel_topo );
    analysisSection( "##an_obs", Icon::kObservables, "Observables", obs, "No observables. Open Observables to define one.", w.observables.open,
                     [&]( int i ) {
                         if ( !eng ) return;
                         ScopedSolverPause pause( ctx.solver_ctl );
                         auto              lk = ctx.solver_ctl.displayLock();
                         eng->removeObservable( i );
                     },
                     sel_obs );
    analysisSection( "##an_modes", Icon::kMode, "Mode tracks", modes, "No mode tracks. Open Mode to add one.", w.mode.open,
                     [&]( int i ) {
                         if ( !eng ) return;
                         ScopedSolverPause pause( ctx.solver_ctl );
                         auto              lk = ctx.solver_ctl.displayLock();
                         eng->removeMode( i );
                     },
                     sel_mode );

    if ( sectionBegin( "##an_bench", Icon::kBenchmark, "Benchmarking" ) ) {
        valueRow( "Kernel timings", w.benchmark.open ? "view open" : "view closed", nullptr, "Kernel and step timings (CUDA backend)." );
        if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Open view" ).c_str() ) ) w.benchmark.open = true;
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();
}

const std::vector<std::string>& PropertiesWindow::runList( const std::filesystem::path& workspace ) {
    constexpr double kRefreshSeconds = 2.0;
    const double     now             = ImGui::GetTime();
    if ( workspace == run_list_workspace_ && now - run_list_time_ < kRefreshSeconds ) return run_list_;

    run_list_.clear();
    std::error_code ec;
    for ( const auto& e : std::filesystem::directory_iterator( workspace, ec ) )
        if ( e.is_directory( ec ) ) {
            const std::string n = e.path().filename().string();
            if ( n.rfind( "run_", 0 ) == 0 ) run_list_.push_back( n );
        }
    std::sort( run_list_.begin(), run_list_.end() );
    run_list_workspace_ = workspace;
    run_list_time_      = now;
    return run_list_;
}

void PropertiesWindow::renderData( GuiContext& ctx ) {
    auto& w = ctx.windows;

    if ( sectionBegin( "##data_runs", Icon::kRuns, "Runs" ) ) {
        const std::filesystem::path ws( ctx.system().filehandler.workspacePath );
        const std::vector<std::string>& runs = runList( ws );
        const std::string current = ctx.hasSolver() ? std::filesystem::path( ctx.system().filehandler.outputPath ).filename().string() : std::string();
        if ( runs.empty() ) callout( CalloutKind::Info, "No runs in this workspace yet." );
        else {
            listBegin( "##data_runs_list" );
            constexpr int kShownRuns = 8;
            const int     oldest     = std::max( 0, (int)runs.size() - kShownRuns );
            for ( int i = (int)runs.size() - 1; i >= oldest; --i ) {
                const std::string& n = runs[(std::size_t)i];
                ListRow            row;
                row.icon     = Icon::kRuns;
                row.title    = n.c_str();
                row.badge    = n == current ? "current" : ( i == (int)runs.size() - 1 ? "last" : nullptr );
                row.selected = n == run_rename_target_;
                if ( listRow( ( "##run" + n ).c_str(), row ) ) {
                    run_rename_target_ = n;
                    run_rename_text_   = n;
                }
            }
            listEnd();
            if ( oldest > 0 ) {
                const std::string more = std::to_string( oldest ) + " older runs not shown";
                valueRow( "Older", more );
            }
        }
        const bool can_rename = !run_rename_target_.empty() && run_rename_target_ != current && !run_rename_text_.empty() && run_rename_text_ != run_rename_target_;
        RowOpts    ro;
        ro.span = true;
        propertyRow( "Name", ro, [&]( float width ) {
            ImGui::SetNextItemWidth( width );
            ImGui::InputTextWithHint( "##run_name", "select a run to rename", &run_rename_text_ );
            return false;
        } );
        {
            ScopedDisabled off( !can_rename );
            if ( buttonSecondary( ( std::string( Icon::kRename ) + "  Rename" ).c_str() ) ) {
                std::string     error;
                std::error_code rec;
                run_status_error_ = true;
                if ( !EnvelopePresets::validName( run_rename_text_, error ) ) {
                    run_status_ = error;
                } else if ( std::filesystem::exists( ws / run_rename_text_, rec ) ) {
                    run_status_ = "Rename failed: '" + run_rename_text_ + "' already exists.";
                } else {
                    std::filesystem::rename( ws / run_rename_target_, ws / run_rename_text_, rec );
                    run_status_error_ = (bool)rec;
                    run_status_       = rec ? "Rename failed: " + rec.message() : "Renamed " + run_rename_target_ + " to " + run_rename_text_;
                    if ( !rec ) {
                        run_rename_target_ = run_rename_text_;
                        run_list_time_     = -1e9;
                    }
                }
            }
        }
        ImGui::SameLine();
        if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Run summary" ).c_str() ) ) w.run_summary.open = true;
        if ( !run_status_.empty() ) callout( run_status_error_ ? CalloutKind::Warning : CalloutKind::Success, run_status_.c_str() );
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();

    if ( sectionBegin( "##data_snapshots", Icon::kSnapshots, "Snapshots" ) ) w.snapshots.renderBody( ctx );
    sectionEnd();

    if ( sectionBegin( "##data_timeline", Icon::kTimeline, "Timeline recording" ) ) {
        RowOpts o;
        o.desc = "Record every parameter change as a timed event that can be replayed or exported.";
        propertyRow( "Record changes", o, [&]( float ) {
            bool rec = ctx.timeline_recorder.recording;
            if ( !toggleSwitch( "##v", rec ) ) return false;
            ctx.timeline_recorder.recording = rec;
            return true;
        } );
        if ( buttonSecondary( ( std::string( Icon::kOpen ) + "  Open timeline" ).c_str() ) ) w.timeline.open = true;
        ImGui::Dummy( ImVec2( 0.f, Layout::px( 4.f ) ) );
    }
    sectionEnd();

    ctx.windows.setup.renderProjectSection( ctx );
}

void PropertiesWindow::renderDeveloper( GuiContext& ctx ) {
    int index = 0;
    for ( const TabPage& page : ctx.windows.developer.tabs( ctx ) ) {
        const std::string id = "##dev_" + page.label;
        SectionOpts       opts;
        opts.default_open = index == 0 || index == developer_tab;
        if ( sectionBegin( id.c_str(), Icon::kDeveloper, page.label.c_str(), opts ) ) page.render( ctx );
        sectionEnd();
        ++index;
    }
}

}

#endif
