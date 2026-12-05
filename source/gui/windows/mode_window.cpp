/**
 * @file mode_window.cpp
 * @brief Mode-projection window: reference sourcing, add flow and overlap plots.
 */

#include "gui/windows/window_registry.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/mode_window.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <iterator>
#include "imgui.h"
#include "misc/cpp/imgui_stdlib.h"
#include <limits>
#include <cmath>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "imgui.h"
#include "implot.h"

#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/snapshot_manager.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/render/grid_sampling.hpp"
#include "gui/windows/detail/analysis_form.hpp"
#include "solver/solver.hpp"

namespace PHOENIX::Gui {

using namespace analysis_form;

namespace {

const char* kSources[] = { "Matrix file", "Built envelope", "Snapshot", "Live state", "History frame" }; ///< Labels of the reference-source choices, in `source_` index order.
constexpr int kMaxPlotSamples = 4000; ///< Maximum number of trailing samples copied into a plot series.

/**
 * @brief Copies the newest @p cap samples of @p src into @p out.
 * @param[in] src [const std::vector<double>&] Full series.
 * @param[in] cap [int] Maximum number of samples to copy.
 * @param[in,out] out [std::vector<double>&] Receives the trailing samples, replacing its contents.
 */
void tailFloats( const std::vector<double>& src, int cap, std::vector<double>& out ) {
    const int n = (int)src.size();
    const int start = std::max( 0, n - cap );
    out.assign( src.begin() + start, src.end() );
}

/**
 * @brief Unique state-component keys a snapshot holds (RAM or disk).
 * @param[in] s [const SnapshotManager::Snapshot&] Snapshot whose in-memory and on-disk states are listed.
 * @return [std::vector<std::string>] Sorted component keys present in either store.
 */
std::vector<std::string> snapshotKeys( const SnapshotManager::Snapshot& s ) {
    std::set<std::string> keys;
    for ( const auto& kv : s.states )      keys.insert( kv.first );
    for ( const auto& kv : s.state_paths ) keys.insert( kv.first );
    return std::vector<std::string>( keys.begin(), keys.end() );
}

}

void ModeWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    beginWindow( ctx, kModeWindowId, &open, 0, WindowSize::Medium );

    if ( !ctx.hasSolver() ) {
        if ( emptyState( ICON_CROSSHAIRS, "No active run. A mode track projects a state matrix onto a reference mode; "
                                          "launch the configured run to add one.", "Launch" ) )
            ctx.windows.setup.requestLaunch( ctx );
        endWindow();
        return;
    }
    auto* eng = ctx.analysisEngine();
    if ( !eng ) {
        (void)emptyState( ICON_CROSSHAIRS, "No analysis engine is attached to this run." );
        endWindow();
        return;
    }

    consumeSavedReference( ctx );

    const bool none = eng->modeCount() == 0;
    if ( none ) {
        (void)emptyState( ICON_CROSSHAIRS, "No mode tracks yet. Choose a reference below and press Add mode track, "
                                           "or pass `--trackMode ...` at launch. The overlap with the reference is plotted here." );
    }
    if ( sectionBegin( "##mode_form", Icon::kMode, "New mode track", { none } ) )
        renderAddForm( ctx, *eng );
    sectionEnd();

    if ( !none ) {
        renderList( ctx );
        renderResults( ctx );
    }

    endWindow();
}

void ModeWindow::consumeSavedReference( GuiContext& ctx ) {
    if ( ctx.saved_mode_reference.empty() ) return;
    std::snprintf( ref_path_, sizeof( ref_path_ ), "%s", ctx.saved_mode_reference.c_str() );
    ctx.saved_mode_reference.clear();
    preview_valid_ = false;
    preview_key_.clear();
}

void ModeWindow::renderAddForm( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    std::vector<std::string> matrices;
    for ( int i = 0; i < ctx.matrices.count(); ++i ) matrices.push_back( ctx.matrices[i].label );
    (void)comboRow( "State matrix", "##mode_matrix", Layout::fieldLg(), matrices, matrix_ );
    attachTooltip( "The matrix projected onto the reference mode." );

    const std::vector<std::string> sources( std::begin( kSources ), std::end( kSources ) );
    (void)comboRow( "Reference from", "##mode_source", Layout::fieldLg(), sources, source_ );
    attachTooltip( "Where the reference mode comes from. The reference is never transformed." );

    renderReferenceFields( ctx );

    rowLabel( "Component" );
    (void)trackComponentCombo( "##mode_comp", comp_, 4 );
    attachTooltip( "`comp`: transform applied to the state before projection; the reference is never transformed." );
    (void)labeledRow( "Every (samples)", Layout::fieldSm(), [&] {
        const bool changed = dragOrEditInt( "##mode_every", &every_, 0.f, 1, 1000000, "%d" );
        every_ = std::max( every_, 1 );
        return changed;
    } );
    attachTooltip( "`every`: sample every N cadence hits." );
    (void)labeledRow( "Tag", Layout::fieldLg(), [&] { return ImGui::InputTextWithHint( "##mode_tag", "mode1", tag_, sizeof( tag_ ) ); } );
    attachTooltip( "Label of the track; empty generates one." );
    (void)labeledRow( "CSV suffix", Layout::fieldLg(), [&] { return ImGui::InputText( "##mode_out", &out_ ); } );
    attachTooltip( "`out`: file-name suffix of this track's CSV." );

    {
        ScopedDisabled lock( ctx.matrices.count() == 0 );
        if ( accentButton( "Add mode track##mode" ) ) addTrack( ctx, eng );
    }
    if ( !status_.empty() ) ImGui::TextWrapped( "%s", status_.c_str() );

    refreshPreview();
    renderPreview();
}

void ModeWindow::renderReferenceFields( GuiContext& ctx ) {
    const std::string ws = ctx.system().filehandler.workspacePath;
    const auto refFileRow = [&]( const char* button_label, float button_w ) -> bool {
        rowLabel( "Reference file" );
        ImGui::SetNextItemWidth( std::max( Layout::fieldSm(), ImGui::GetContentRegionAvail().x - button_w
                                                  - ImGui::GetStyle().ItemSpacing.x ) );
        (void)ImGui::InputTextWithHint( "##mode_ref", "path to a matrix file", ref_path_, sizeof( ref_path_ ) );
        ImGui::SameLine();
        return ghostButton( button_label, ImVec2( button_w, 0 ) );
    };

    switch ( source_ ) {
        case 0:
            if ( refFileRow( "Browse...##mode", Layout::px( 110.f ) ) ) {
                const std::string p = pickMatrixOpenPath( ws );
                if ( !p.empty() ) std::snprintf( ref_path_, sizeof( ref_path_ ), "%s", p.c_str() );
            }
            break;
        case 1:
            if ( refFileRow( "Build matrix...##mode", Layout::px( 150.f ) ) ) {
                ctx.request_mode_build = true;
                requestEditor( ctx, EditorKind::Envelope );
            }
            ImGui::TextDisabled( "Build in the envelope editor, then Save as mode reference." );
            break;
        case 2: renderSnapshotFields( ctx ); break;
        case 3: ImGui::TextDisabled( "Uses the current live state of the selected matrix." ); break;
        case 4: renderHistoryFields( ctx ); break;
        default: break;
    }
}

void ModeWindow::renderSnapshotFields( GuiContext& ctx ) {
    if ( ctx.snapshots.snapshots.empty() ) {
        ImGui::TextDisabled( "No snapshots taken this session." );
        return;
    }
    std::vector<std::string> labels;
    for ( const auto& snap : ctx.snapshots.snapshots ) labels.push_back( snap.label );
    (void)comboRow( "Snapshot", "##mode_snap", Layout::fieldLg(), labels, snap_idx_ );
    const auto keys = snapshotKeys( ctx.snapshots.snapshots[snap_idx_] );
    if ( !keys.empty() ) (void)comboRow( "Snapshot component", "##mode_snapkey", Layout::fieldLg(), keys, snap_key_idx_ );
}

void ModeWindow::renderHistoryFields( GuiContext& ctx ) {
    const std::string dir = ctx.system().filehandler.historyOutputDir();
    if ( !history_scanned_ ) {
        history_.scan( dir, (double)ctx.system().p.L_x, (double)ctx.system().p.L_y,
                       (double)ctx.system().p.dx, (double)ctx.system().p.dy );
        history_scanned_ = true;
    }
    const auto keys = history_.keys();
    if ( keys.empty() ) {
        ImGui::TextDisabled( "No history frames found in '%s'.", dir.c_str() );
        return;
    }
    if ( comboRow( "History key", "##mode_hkey", Layout::fieldLg(), keys, hist_key_idx_ ) ) hist_frame_idx_ = 0;
    const int nf = history_.frameCount( keys[hist_key_idx_] );
    hist_frame_idx_ = std::clamp( hist_frame_idx_, 0, std::max( 0, nf - 1 ) );
    if ( nf > 0 )
        (void)labeledRow( "Frame", 0.f, [&] { return ImGui::SliderInt( "##mode_hframe", &hist_frame_idx_, 0, nf - 1 ); } );
}

void ModeWindow::addTrack( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    if ( ctx.matrices.count() == 0 ) return;
    PHOENIX::Analysis::ModeTrackSpec spec;
    spec.matrix     = ctx.matrices[matrix_].name;
    spec.comp       = comp_;
    spec.every      = every_;
    spec.out_suffix = out_;
    spec.tag        = tag_[0] ? std::string( tag_ ) : ( "mode" + std::to_string( eng.modeCount() + 1 ) );

    PHOENIX::Output::MatrixData ref_buf;
    const PHOENIX::Output::MatrixData* ref = nullptr;
    std::string err;
    const bool in_memory = ( source_ == 2 || source_ == 3 || source_ == 4 );

    ScopedSolverPause pause( ctx.solver_ctl );
    if ( in_memory ) {
        auto lk = ctx.solver_ctl.displayLock();
        if ( buildReference( ctx, ref_buf, err ) ) { ref = &ref_buf; preview_ = ref_buf; preview_valid_ = true; }
    } else {
        spec.reference_file = ref_path_;
    }

    if ( !err.empty() ) {
        status_ = err;
        return;
    }
    auto lk = ctx.solver_ctl.displayLock();
    selected_ = eng.addMode( spec, ref );
    status_   = "Added '" + spec.tag + "'";
    if ( !in_memory ) preview_valid_ = false;
    ctx.system().ensureAnalysisChannel( PHOENIX::OutputChannel::Stats );
}

void ModeWindow::refreshPreview() {
    if ( preview_valid_ || ( source_ != 0 && source_ != 1 ) ) return;
    const std::string key = "file:" + std::string( ref_path_ );
    if ( ref_path_[0] == '\0' || key == preview_key_ ) return;
    preview_key_ = key;
    refreshPreviewFromFile( ref_path_ );
}

void ModeWindow::renderPreview() {
    if ( !preview_valid_ || preview_.rows == 0 || preview_.cols == 0 ) {
        if ( !preview_error_.empty() ) ImGui::TextColored( Theme::warning(), "%s", preview_error_.c_str() );
        return;
    }
    ImGui::Text( "Reference: %zu x %zu (%s)", preview_.cols, preview_.rows, preview_.complex ? "complex" : "real" );
    const int cols = (int)std::min<std::size_t>( preview_.cols, 128 );
    const int rows = (int)std::min<std::size_t>( preview_.rows, 128 );
    std::vector<float> mag = downsampleNearest<float>(
        [&]( std::size_t r, std::size_t c ) {
            const std::size_t idx = r * preview_.cols + c;
            if ( preview_.complex && idx < preview_.cdata.size() ) return (float)std::abs( preview_.cdata[idx] );
            if ( !preview_.complex && idx < preview_.rdata.size() ) return (float)std::abs( (double)preview_.rdata[idx] );
            return 0.f;
        },
        preview_.cols, preview_.rows, cols, rows );
    if ( ImPlot::BeginPlot( "##mode_ref_preview", ImVec2( -1.f, Layout::px( 140.f ) ),
                            ImPlotFlags_NoLegend | ImPlotFlags_NoMenus ) ) {
        ImPlot::SetupAxes( "column", "row", ImPlotAxisFlags_AutoFit, ImPlotAxisFlags_AutoFit | ImPlotAxisFlags_Invert );
        double vmin = std::numeric_limits<double>::quiet_NaN(), vmax = vmin;
        sanitizeHeatmap( mag, vmin, vmax );
        ImPlot::PlotHeatmap( "##ref", mag.data(), rows, cols, vmin, vmax, nullptr,
                             ImPlotPoint( 0, 0 ), ImPlotPoint( (double)cols, (double)rows ) );
        ImPlot::EndPlot();
    }
}

void ModeWindow::renderList( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    selected_ = std::clamp( selected_, 0, eng->modeCount() - 1 );
    int remove_row = -1;
    const float list_h = ImGui::GetFrameHeightWithSpacing() * std::min( 4.f, (float)eng->modeCount() )
                       + ImGui::GetStyle().FramePadding.y * 2.f;
    if ( ImGui::BeginListBox( "##mode_list", ImVec2( -1.f, list_h ) ) ) {
        auto lk = ctx.solver_ctl.displayLock();
        for ( int i = 0; i < eng->modeCount(); ++i ) {
            PHOENIX::Analysis::ModeSeriesView v;
            if ( !eng->modeAt( i, v ) ) continue;
            std::string label = v.matrix + "  [" + ( v.tag.empty() ? "?" : v.tag ) + "]";
            if ( !v.has_reference ) label += "  (reference missing)";
            ImGui::PushID( i );
            const float  full = ImGui::GetContentRegionAvail().x;
            const float  bw   = ImGui::GetFrameHeight();
            const ImVec2 row0 = ImGui::GetCursorScreenPos();
            const bool   sel  = ( i == selected_ );
            if ( ImGui::Selectable( label.c_str(), sel, 0,
                                    ImVec2( std::max( 40.f, full - bw - ImGui::GetStyle().ItemSpacing.x ), 0 ) ) )
                selected_ = i;
            ImGui::SameLine();
            ImGui::SetCursorScreenPos( ImVec2( row0.x + full - bw, row0.y ) );
            if ( dangerButton( ICON_XMARK "##modedel", ImVec2( bw, 0 ) ) ) remove_row = i;
            attachTooltip( "Remove this track" );
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
    if ( remove_row >= 0 ) {
        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        eng->removeMode( remove_row );
        selected_ = std::max( 0, selected_ - 1 );
    }
}

void ModeWindow::renderResults( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng || eng->modeCount() == 0 ) return;

    std::vector<double> times, pop, abs_overlap, phase;
    bool has_ref = false;
    {
        auto lk = ctx.solver_ctl.displayLock();
        PHOENIX::Analysis::ModeSeriesView v;
        if ( !eng->modeAt( selected_, v ) || !v.times ) return;
        has_ref = v.has_reference;
        tailFloats( *v.times, kMaxPlotSamples, times );
        if ( v.pop ) tailFloats( *v.pop, kMaxPlotSamples, pop );
        if ( v.abs_overlap ) tailFloats( *v.abs_overlap, kMaxPlotSamples, abs_overlap );
        if ( v.phase ) tailFloats( *v.phase, kMaxPlotSamples, phase );
    }
    if ( times.empty() ) { (void)emptyState( ICON_CHART_LINE, "No samples yet. The overlap appears once the run records the first sample." ); return; }
    if ( !has_ref )
        ImGui::TextColored( Theme::warning(), "Reference could not be loaded; the overlap is not meaningful." );

    if ( ImPlot::BeginPlot( "##mode_plot", ImVec2( -1.f, -1.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Time", Unit::Kind::Time ).c_str() );
        ImPlot::SetupAxis( ImAxis_Y1, "Overlap / population" );
        const int n = (int)std::min( { times.size(), pop.size(), abs_overlap.size() } );
        if ( n >= 1 ) {
            ImPlot::PlotLine( "|overlap|", times.data(), abs_overlap.data(), n );
            ImPlot::PlotLine( "population", times.data(), pop.data(), n );
        }
        ImPlot::EndPlot();
    }
}

void ModeWindow::refreshPreviewFromFile( const std::string& path ) {
    preview_valid_ = false;
    preview_error_.clear();
    PHOENIX::Output::MatrixData tmp;
    std::string err;
    if ( PHOENIX::Output::readMatrixFile( path, tmp, err ) && !tmp.empty() ) {
        preview_ = std::move( tmp );
        preview_valid_ = true;
    } else {
        preview_error_ = err.empty() ? "empty reference" : err;
    }
}

bool ModeWindow::buildReference( GuiContext& ctx, PHOENIX::Output::MatrixData& out, std::string& err ) {
    out = {};
    switch ( source_ ) {
        case 0:
        case 1: {
            if ( ref_path_[0] == '\0' ) { err = "Choose a reference file"; return false; }
            if ( !PHOENIX::Output::readMatrixFile( ref_path_, out, err ) || out.empty() ) {
                if ( err.empty() ) err = "empty reference file";
                return false;
            }
            return true;
        }
        case 2: {
            if ( ctx.snapshots.snapshots.empty() ) { err = "No snapshots"; return false; }
            snap_idx_ = std::clamp( snap_idx_, 0, (int)ctx.snapshots.snapshots.size() - 1 );
            auto& snap = ctx.snapshots.snapshots[snap_idx_];
            if ( snap.storage != SnapshotStorage::RAM && snap.states.empty() ) {
                if ( !ctx.hasSolver() ) { err = "Loading a disk snapshot needs a live run"; return false; }
                ctx.snapshots.loadToRam( ctx.solver(), snap );
            }
            const auto keys = snapshotKeys( snap );
            if ( keys.empty() ) { err = "Snapshot holds no state data"; return false; }
            snap_key_idx_ = std::clamp( snap_key_idx_, 0, (int)keys.size() - 1 );
            const auto* vec = snap.state( keys[snap_key_idx_] );
            if ( !vec || vec->empty() ) { err = "Snapshot component is empty"; return false; }
            out.complex = true;
            out.rows    = snap.N_r;
            out.cols    = snap.N_c;
            out.cdata   = *vec;
            return true;
        }
        case 3: {
            auto* eng = ctx.analysisEngine();
            if ( !eng || !ctx.matrices.validIndex( matrix_ ) ) { err = "No active run"; return false; }
            if ( !eng->captureMatrix( ctx.matrices[matrix_].name, out ) || out.empty() ) {
                err = "Cannot resolve the live matrix";
                return false;
            }
            return true;
        }
        case 4: {
            const std::string dir = ctx.system().filehandler.historyOutputDir();
            if ( !history_scanned_ ) {
                history_.scan( dir, (double)ctx.system().p.L_x, (double)ctx.system().p.L_y,
                               (double)ctx.system().p.dx, (double)ctx.system().p.dy );
                history_scanned_ = true;
            }
            const auto keys = history_.keys();
            if ( keys.empty() ) { err = "No history frames found"; return false; }
            hist_key_idx_ = std::clamp( hist_key_idx_, 0, (int)keys.size() - 1 );
            const auto* frame = history_.frameAt( keys[hist_key_idx_], hist_frame_idx_ );
            if ( !frame ) { err = "History frame not found"; return false; }
            std::vector<PHOENIX::Type::complex> data;
            if ( !history_.loadFrame( ctx.system().filehandler, *frame, data ) || data.empty() ) {
                err = "Failed to read the history frame";
                return false;
            }
            out.complex = true;
            out.rows    = (std::size_t)frame->Nr;
            out.cols    = (std::size_t)frame->Nc;
            out.cdata   = std::move( data );
            return true;
        }
        default:
            err = "Unknown reference source";
            return false;
    }
}

}

#endif
