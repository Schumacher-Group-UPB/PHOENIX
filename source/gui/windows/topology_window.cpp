/**
 * @file topology_window.cpp
 * @brief Topology window: vortex tracks and their charge, winding and orbit plots.
 */

#include "gui/windows/window_registry.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/topology_window.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "imgui.h"
#include "implot.h"

#include "analysis/analysis_engine.hpp"
#include "analysis/csv.hpp"
#include "analysis/topology.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_topology.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/windows/detail/analysis_form.hpp"

namespace PHOENIX::Gui {

using namespace analysis_form;

namespace {

constexpr int kMaxPlotSamples = 4000; ///< cap copied samples to keep the GUI smooth

const char* kProcessing[] = { "complex", "abs", "abs2", "re", "im", "arg" }; ///< Processing names for the tracked component, in combo order.

/**
 * @brief Copy the trailing @p cap samples of a double series.
 * @param[in] src [const std::vector<double>&] Full series.
 * @param[in] cap [int] Maximum number of samples to copy.
 * @param[in,out] out [std::vector<double>&] Receives the trailing samples, replacing its contents.
 */
void tailDoubles( const std::vector<double>& src, int cap, std::vector<double>& out ) {
    const int n     = (int)src.size();
    const int start = std::max( 0, n - cap );
    out.assign( src.begin() + start, src.end() );
}

/**
 * @brief Weighted share of a vertical space, never below a minimum.
 * @param[in] total [float] Space to divide, in pixels.
 * @param[in] weight [float] Weight of this region.
 * @param[in] weight_sum [float] Sum of all region weights.
 * @param[in] min_h [float] Smallest height a region may get, in pixels.
 * @return [float] Height of the region in pixels.
 */
float regionHeight( float total, float weight, float weight_sum, float min_h ) {
    return std::max( min_h, total * weight / weight_sum );
}

}

void TopologyWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    beginWindow( ctx, kTopologyWindowId, &open, 0, WindowSize::Large );

    auto* eng = ctx.analysisEngine();
    if ( !ctx.hasSolver() || !eng ) {
        if ( emptyState( ICON_NODES, "No active run. Topology tracks find vortices and their charge in a matrix; "
                                     "launch the configured run to add one.", "Launch" ) )
            ctx.windows.setup.requestLaunch( ctx );
        endWindow();
        return;
    }

    loadSelectedSpec( *eng );
    renderToolbar( ctx, *eng );

    if ( eng->topologyCount() == 0 ) {
        if ( emptyState( ICON_NODES, "No topology tracks yet. Add one for the selected matrix, tune its vortex definition under "
                                     "Track settings, or pass `--trackTopology ...` at launch.",
                         "Add whole-matrix track##topo_empty_add",
                         "Track the whole matrix with the current vortex definition" ) )
            addTrack( ctx, *eng );
        endWindow();
        return;
    }

    if ( renderTrackList( ctx, *eng ) ) {
        endWindow();
        return;
    }

    const SeriesData data = fetchSeries( ctx, *eng );
    if ( !data.have ) {
        (void)emptyState( ICON_CHART_LINE, "No samples yet. Charge and winding appear once the run records the first sample." );
        endWindow();
        return;
    }
    renderResults( ctx, data );

    endWindow();
}

void TopologyWindow::loadSelectedSpec( PHOENIX::Analysis::AnalysisEngine& eng ) {
    if ( selected_ == loaded_selected_ ) return;
    PHOENIX::Analysis::TopologyTrackSpec s;
    if ( eng.topologySpecAt( selected_, s ) ) {
        scope_      = ( s.radius > 0.0 ) ? 1 : 0;
        center_x_   = (float)s.center_x;
        center_y_   = (float)s.center_y;
        radius_     = (float)s.radius;
        min_radius_ = s.min_radius;
        min_size_   = s.min_size;
        threshold_  = (float)s.threshold;
        min_dip_    = (float)s.min_dip;
        local_min_  = s.core_local_min;
        std::snprintf( tag_, sizeof( tag_ ), "%s", s.tag.c_str() );
        std::snprintf( out_, sizeof( out_ ), "%s", s.out_suffix.c_str() );
        every_ = s.every;
        comp_ = 0;
        for ( int k = 0; k < IM_ARRAYSIZE( kProcessing ); ++k )
            if ( s.comp == kProcessing[k] ) { comp_ = k; break; }
    }
    loaded_selected_ = selected_;
}

PHOENIX::Analysis::TopologyTrackSpec TopologyWindow::makeSpec( GuiContext& ctx, const std::string& tag ) const {
    PHOENIX::Analysis::TopologyTrackSpec spec;
    spec.matrix     = ctx.matrices[matrix_].name;
    spec.center_x   = ( scope_ == 1 ) ? center_x_ : 0.f;
    spec.center_y   = ( scope_ == 1 ) ? center_y_ : 0.f;
    spec.radius     = ( scope_ == 1 ) ? radius_ : 0.f;
    spec.min_radius = min_radius_;
    spec.min_size   = min_size_;
    spec.threshold  = threshold_;
    spec.min_dip    = min_dip_;
    spec.core_local_min = local_min_;
    spec.comp       = kProcessing[comp_];
    spec.every      = every_;
    spec.out_suffix = out_;
    spec.tag        = tag;
    return spec;
}

void TopologyWindow::addTrack( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    if ( ctx.matrices.count() == 0 ) return;
    matrix_ = std::clamp( matrix_, 0, ctx.matrices.count() - 1 );
    const PHOENIX::Analysis::TopologyTrackSpec spec =
        makeSpec( ctx, tag_[0] ? std::string( tag_ ) : ( "topology" + std::to_string( eng.topologyCount() + 1 ) ) );

    ScopedSolverPause pause( ctx.solver_ctl );
    auto              lk = ctx.solver_ctl.displayLock();
    const int engine_idx = eng.addTopology( spec );

    TrackedTopology tt;
    tt.matrix_idx = matrix_;
    tt.engine_idx = engine_idx;
    tt.matrix     = ctx.matrices[matrix_].name;
    tt.label      = spec.tag;
    tt.center_x   = spec.center_x;
    tt.center_y   = spec.center_y;
    tt.radius     = spec.radius;
    ctx.tracked_topologies.add( std::move( tt ) );
    ctx.system().ensureAnalysisChannel( PHOENIX::OutputChannel::Stats );

    selected_        = engine_idx;
    loaded_selected_ = engine_idx;
    status_          = "Added track '" + spec.tag + "'.";
}

void TopologyWindow::applyToSelected( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    if ( ctx.matrices.count() == 0 || eng.topologyCount() == 0 ) return;
    matrix_ = std::clamp( matrix_, 0, ctx.matrices.count() - 1 );
    const PHOENIX::Analysis::TopologyTrackSpec spec =
        makeSpec( ctx, tag_[0] ? std::string( tag_ ) : ( "topology" + std::to_string( selected_ + 1 ) ) );
    ScopedSolverPause pause( ctx.solver_ctl );
    {
        auto lk = ctx.solver_ctl.displayLock();
        eng.updateTopology( selected_, spec );
    }
    ctx.tracked_topologies.updateMeta( selected_, spec.center_x, spec.center_y, spec.radius, spec.tag );
    status_ = "Updated track '" + spec.tag + "'.";
}

void TopologyWindow::renderToolbar( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    windowToolbarBegin();
    toolbarPopover( "track", ICON_SLIDERS, "Track settings", [&] { renderTrackForm( ctx, eng ); }, ToolbarSide::Left,
                    "Source matrix, scope, vortex definition and labels of new and selected tracks" );
    if ( headerAction( "topo_overlay", ICON_CIRCLE_DOT, "", "Overlay: draw the detected vortices over the matrix views",
                       ctx.tracked_topologies.show_overlay ) )
        ctx.tracked_topologies.show_overlay = !ctx.tracked_topologies.show_overlay;
    toolbarPopover( "view", ICON_EYE, "View", [&] { renderViewMenu(); } );
    toolbarPopover( "export", ICON_DOWNLOAD, "Export", [&] { renderExport( ctx, eng ); }, ToolbarSide::Right );
    windowToolbarEnd();
}

void TopologyWindow::renderTrackForm( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    std::vector<std::string> matrices;
    for ( int i = 0; i < ctx.matrices.count(); ++i ) matrices.push_back( ctx.matrices[i].label );

    sectionHeader( "Source and scope" );
    (void)comboRow( "Matrix", "##topo_matrix", Layout::fieldLg(), matrices, matrix_ );
    rowLabel( "Scope" );
    const SegmentItem scope_items[] = { { "Whole matrix", Theme::accent() }, { "Circle region", Theme::accent() } };
    (void)segmentedSingle( "##topo_scope", scope_items, 2, scope_ );
    rowEnd();
    attachTooltip( "Whole matrix: detect vortices over the entire matrix (no region).\n"
                   "Circle region: track only inside a circle; total charge is the loop winding around it." );
    if ( scope_ == 1 ) {
        (void)labeledRow( "Centre x, y (\xC2\xB5m)", Layout::fieldLg(), [&] {
            NumberOpts o;
            o.speed          = 0.1f;
            const float half = ( Layout::fieldLg() - ImGui::GetStyle().ItemSpacing.x ) * 0.5f;
            double      x = center_x_, y = center_y_;
            bool        changed = numberField( "##topo_ctr_x", x, half, o );
            ImGui::SameLine();
            changed = numberField( "##topo_ctr_y", y, half, o ) || changed;
            center_x_ = (float)x;
            center_y_ = (float)y;
            return changed;
        } );
        (void)labeledRow( "Radius (\xC2\xB5m)", Layout::fieldMd(), [&] {
            NumberOpts o;
            o.min   = 0.0;
            o.max   = 1e9;
            o.speed = 0.1f;
            o.fmt   = "%.3f";
            double     r       = radius_;
            const bool changed = numberField( "##topo_rad", r, Layout::fieldMd(), o );
            radius_            = (float)r;
            return changed;
        } );
        ImGui::TextDisabled( "The matrix view's Track Topology button can place this circle by dragging." );
    }

    sectionHeader( "Vortex definition" );
    renderVortexDefinition();

    sectionHeader( "Labels" );
    (void)labeledRow( "Tag", Layout::fieldLg(), [&] { return ImGui::InputText( "##topo_tag", tag_, sizeof( tag_ ) ); } );
    (void)labeledRow( "Sample every", Layout::fieldSm(), [&] {
        const bool changed = dragOrEditInt( "##topo_every", &every_, 0.f, 1, INT_MAX, "%d" );
        every_ = std::max( every_, 1 );
        return changed;
    } );
    attachTooltip( "`every`: sample every N cadence hits." );
    (void)labeledRow( "CSV suffix", Layout::fieldLg(), [&] { return ImGui::InputText( "##topo_out", out_, sizeof( out_ ) ); } );
    attachTooltip( "`out`: file-name suffix of this track's CSV." );

    Layout::gap( Layout::Space::Sm );
    const bool can_add = ctx.matrices.count() > 0;
    {
        ScopedDisabled lock( !can_add );
        if ( accentButton( "Add track##topo_addbtn" ) ) addTrack( ctx, eng );
    }
    ImGui::SameLine();
    {
        ScopedDisabled lock( !can_add || eng.topologyCount() == 0 );
        if ( ghostButton( "Apply to selected##topo_apply" ) ) applyToSelected( ctx, eng );
    }
    if ( !status_.empty() ) ImGui::TextWrapped( "%s", status_.c_str() );
}

void TopologyWindow::renderVortexDefinition() {
    (void)labeledRow( "Core threshold", Layout::fieldMd(), [&] { return dragOrEditFloat( "##topo_thr", &threshold_, 0.f, 0.f, 0.f, "%.3g" ); } );
    attachTooltip( "A core counts only when its amplitude is below this value." );
    (void)labeledRow( "Min size (cells)", Layout::fieldMd(), [&] {
        const bool changed = dragOrEditInt( "##topo_min_size", &min_size_, 0.f, 0, INT_MAX, "%d" );
        min_size_ = std::max( min_size_, 0 );
        return changed;
    } );
    attachTooltip( "Reject clusters spanning fewer than N cells (0/1 = keep all).\nFilters single-cell specks." );
    (void)labeledRow( "Boundary margin", Layout::fieldMd(), [&] {
        const bool changed = dragOrEditInt( "##topo_margin", &min_radius_, 0.f, 0, INT_MAX, "%d" );
        min_radius_ = std::max( min_radius_, 0 );
        return changed;
    } );
    attachTooltip( "Ignore singularities within N cells of the grid boundary." );
    (void)labeledRow( "Min dip (0 = off)", Layout::fieldMd(), [&] {
        const bool changed = dragOrEditFloat( "##topo_dip", &min_dip_, 0.f, 0.f, 0.f, "%.3f" );
        min_dip_ = std::clamp( min_dip_, 0.f, 1.f );
        return changed;
    } );
    attachTooltip( "Reject a vortex unless its core dips below this fraction of the\n"
                   "surrounding amplitude. Removes phase noise in near-empty regions." );
    rowLabel( "Core = local min" );
    (void)switchControl( "##topo_lm", local_min_ );
    attachTooltip( "Accept a vortex only where the amplitude is a local minimum\n"
                   "(a real core). Rejects phase noise in flat, near-empty regions." );
    (void)labeledRow( "Processing", Layout::fieldMd(), [&] {
        return choice( "##topo_proc", kProcessing, IM_ARRAYSIZE( kProcessing ), comp_, Layout::fieldMd() );
    } );
    attachTooltip( "Component fed to the winding analysis.\n"
                   "'complex' and 'arg' preserve phase winding (vortices);\n"
                   "abs/abs2/re/im are real-valued (node inspection)." );
}

void TopologyWindow::renderViewMenu() {
    (void)labeledSwitch( "Show vortex trajectories", show_tracks_, "##topo_tracks" );
    attachTooltip( "Add a plot of every vortex's path over time." );
    sectionHeader( "Autoscale" );
    ImGui::TextUnformatted( "Charge and count" );
    ImGui::SameLine();
    (void)autoscaleButtons( "##topo_charge_auto", charge_follow_ );
    ImGui::TextUnformatted( "Winding" );
    ImGui::SameLine();
    (void)autoscaleButtons( "##topo_winding_auto", winding_follow_ );
    ImGui::TextUnformatted( "Trajectories" );
    ImGui::SameLine();
    (void)autoscaleButtons( "##topo_traj_auto", traj_follow_ );
}

void TopologyWindow::renderExport( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    if ( ghostButton( ICON_DOWNLOAD "  Export CSV##topo_exp" ) ) {
        const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
        auto lock = ctx.solver_ctl.displayLock();
        const int written = (int)eng.writeTopologyFiles( selected_, dir );
        export_status_.set( written > 0 ? "Saved " + std::to_string( written ) + " CSV(s) to " + dir
                                        : "No topology data to export" );
    }
    attachTooltip( "Write the selected track's series through the analysis engine, as a CLI run writes them" );
    export_status_.draw();
}

bool TopologyWindow::renderTrackList( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) {
    selected_ = std::clamp( selected_, 0, eng.topologyCount() - 1 );
    int remove_row = -1;
    const float list_h = ImGui::GetFrameHeightWithSpacing() * std::min( 3.f, (float)eng.topologyCount() )
                       + ImGui::GetStyle().FramePadding.y * 2.f;
    if ( ImGui::BeginListBox( "##topo_list", ImVec2( -1.f, list_h ) ) ) {
        for ( int i = 0; i < eng.topologyCount(); ++i ) {
            PHOENIX::Analysis::TopologySeriesView v;
            if ( !eng.topologyAt( i, v ) ) continue;
            std::string row_label = v.matrix + " [" + ( v.tag.empty() ? "?" : v.tag ) + "]";
            row_label += v.has_region ? "  (region)" : "  (whole matrix)";
            ImGui::PushID( i );
            const float  full = ImGui::GetContentRegionAvail().x;
            const float  bw   = ImGui::GetFrameHeight();
            const ImVec2 row0 = ImGui::GetCursorScreenPos();
            if ( ImGui::Selectable( row_label.c_str(), i == selected_, 0,
                                    ImVec2( std::max( 40.f, full - bw - ImGui::GetStyle().ItemSpacing.x ), 0 ) ) )
                selected_ = i;
            ImGui::SameLine();
            ImGui::SetCursorScreenPos( ImVec2( row0.x + full - bw, row0.y ) );
            if ( dangerButton( ICON_XMARK "##topodel", ImVec2( bw, 0 ) ) ) remove_row = i;
            attachTooltip( "Remove this track" );
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
    if ( remove_row < 0 ) return false;
    ctx.tracked_topologies.remove( ctx, remove_row );
    selected_        = std::max( 0, selected_ - 1 );
    loaded_selected_ = -2;
    return true;
}

TopologyWindow::SeriesData TopologyWindow::fetchSeries( GuiContext& ctx, PHOENIX::Analysis::AnalysisEngine& eng ) const {
    SeriesData d;
    auto lk = ctx.solver_ctl.displayLock();
    PHOENIX::Analysis::TopologySeriesView v;
    if ( !eng.topologyAt( selected_, v ) || !v.times ) return d;
    d.have       = true;
    d.has_region = v.has_region;
    tailDoubles( *v.times, kMaxPlotSamples, d.times );
    if ( v.total_charge ) tailDoubles( *v.total_charge, kMaxPlotSamples, d.total_charge );
    if ( v.vortex_count ) tailDoubles( *v.vortex_count, kMaxPlotSamples, d.vortex_count );
    if ( v.winding )      tailDoubles( *v.winding, kMaxPlotSamples, d.winding );
    if ( v.vortices && !v.vortices->empty() ) d.latest_vortices = v.vortices->back();
    if ( v.tracks ) d.tracks = *v.tracks;
    return d;
}

void TopologyWindow::renderResults( GuiContext& ctx, const SeriesData& data ) {
    if ( !data.times.empty() ) {
        const double charge = data.total_charge.empty() ? 0.0 : data.total_charge.back();
        const double count  = data.vortex_count.empty() ? 0.0 : data.vortex_count.back();
        ImGui::TextDisabled( "Last sample t = %s  \xC2\xB7  %d vortices  \xC2\xB7  net charge %+d  \xC2\xB7  %d sample%s",
                             formatValue( data.times.back(), Unit::Kind::Time ).c_str(), (int)count, (int)std::lround( charge ),
                             (int)data.times.size(), data.times.size() == 1 ? "" : "s" );
        attachTooltip( "The track rides the `stats` channel (Control > Processing),\n"
                       "so the latest sample can lag the simulation time shown in the menu bar." );
    }

    const float spacing   = ImGui::GetStyle().ItemSpacing.y;
    const float min_h     = Layout::px( 140.f );
    const float weights   = 3.f + 2.f + 3.f + ( show_tracks_ ? 3.f : 0.f );
    const int   regions   = show_tracks_ ? 4 : 3;
    const float total     = std::max( (float)regions * min_h, ImGui::GetContentRegionAvail().y ) - (float)regions * spacing - 2.f;
    renderChargePlot( data, regionHeight( total, 3.f, weights, min_h ) );
    renderWindingPlot( data, regionHeight( total, 2.f, weights, min_h ) );
    if ( show_tracks_ ) renderTrajectories( ctx, data, regionHeight( total, 3.f, weights, min_h ) );
    renderVortexTable( data, regionHeight( total, 3.f, weights, min_h ) );
}

void TopologyWindow::renderChargePlot( const SeriesData& data, float height ) {
    if ( !ImPlot::BeginPlot( "##topo_charge", ImVec2( -1.f, height ) ) ) return;
    ImPlotAxisFlags xf = 0, yf = 0;
    applyAxisFollow( charge_follow_, xf, yf );
    ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Time", Unit::Kind::Time ).c_str(), xf );
    ImPlot::SetupAxis( ImAxis_Y1, "Charge / count", yf );
    if ( data.times.size() == 1 ) ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, 2.0 * data.times.back(), ImPlotCond_Always );
    ImPlot::SetupLegend( ImPlotLocation_East, ImPlotLegendFlags_Outside );
    const int n = (int)std::min( { data.times.size(), data.total_charge.size(), data.vortex_count.size() } );
    if ( n >= 1 ) {
        ImPlotSpec spec;
        spec.Marker = n < 2 ? ImPlotMarker_Circle : ImPlotMarker_None;
        ImPlot::PlotLine( "net charge", data.times.data(), data.total_charge.data(), n, spec );
        ImPlot::PlotLine( "vortex count", data.times.data(), data.vortex_count.data(), n, spec );
    }
    breakFollowOnInteraction( charge_follow_ );
    ImPlot::EndPlot();
}

void TopologyWindow::renderWindingPlot( const SeriesData& data, float height ) {
    if ( !ImPlot::BeginPlot( "##topo_winding", ImVec2( -1.f, height ) ) ) return;
    ImPlotAxisFlags xf = 0, yf = 0;
    applyAxisFollow( winding_follow_, xf, yf );
    ImPlot::SetupAxis( ImAxis_X1, axisLabel( "Time", Unit::Kind::Time ).c_str(), xf );
    ImPlot::SetupAxis( ImAxis_Y1, data.has_region ? "Winding number" : "Winding", yf );
    if ( data.times.size() == 1 ) ImPlot::SetupAxisLimits( ImAxis_X1, 0.0, 2.0 * data.times.back(), ImPlotCond_Always );
    ImPlot::SetupLegend( ImPlotLocation_East, ImPlotLegendFlags_Outside );
    const int n = (int)std::min( data.times.size(), data.winding.size() );
    if ( n >= 1 ) {
        ImPlotSpec spec;
        spec.Marker = n < 2 ? ImPlotMarker_Circle : ImPlotMarker_None;
        ImPlot::PlotLine( data.has_region ? "winding (circle)" : "winding (whole matrix)", data.times.data(), data.winding.data(), n, spec );
    }
    breakFollowOnInteraction( winding_follow_ );
    ImPlot::EndPlot();
}

void TopologyWindow::renderTrajectories( GuiContext& ctx, const SeriesData& data, float height ) {
    if ( !ImPlot::BeginPlot( "##topo_traj", ImVec2( -1.f, height ) ) ) return;
    const double half_x = 0.5 * (double)ctx.system().p.L_x;
    const double half_y = 0.5 * (double)ctx.system().p.L_y;
    ImPlotAxisFlags xf = 0, yf = 0;
    applyAxisFollow( traj_follow_, xf, yf );
    ImPlot::SetupAxis( ImAxis_X1, axisLabel( "x", Unit::Kind::Length ).c_str(), xf );
    ImPlot::SetupAxis( ImAxis_Y1, axisLabel( "y", Unit::Kind::Length ).c_str(), yf );
    ImPlot::SetupAxisLimits( ImAxis_X1, -half_x, half_x, ImPlotCond_Once );
    ImPlot::SetupAxisLimits( ImAxis_Y1, -half_y, half_y, ImPlotCond_Once );
    for ( const auto& tr : data.tracks ) {
        if ( tr.x.empty() ) continue;
        const ImVec4 col = ( tr.charge >= 0 ) ? Theme::overlay( Theme::Overlay::Positive )
                                              : Theme::overlay( Theme::Overlay::Negative );
        ImPlotSpec s;
        s.LineColor       = col;
        s.Marker          = ImPlotMarker_Circle;
        s.MarkerFillColor = col;
        s.MarkerSize      = 2.5f;
        s.LineWeight      = 0.f;
        char id[48];
        std::snprintf( id, sizeof( id ), "T%d (%+d)", tr.id, tr.charge );
        ImPlot::PlotScatter( id, tr.x.data(), tr.y.data(), (int)tr.x.size(), s );
    }
    breakFollowOnInteraction( traj_follow_ );
    ImPlot::EndPlot();
}

void TopologyWindow::renderVortexTable( const SeriesData& data, float height ) {
    if ( data.latest_vortices.empty() ) {
        ImGui::TextDisabled( "No vortices in the latest sample." );
        return;
    }
    ImGui::TextDisabled( "Vortices at the latest sample (%d)", (int)data.latest_vortices.size() );
    const float table_h = std::max( Layout::px( 60.f ), height - ImGui::GetTextLineHeightWithSpacing() );
    if ( !beginDataTable( "##topo_vtx", { { axisLabel( "x", Unit::Kind::Length ).c_str() },
                                          { axisLabel( "y", Unit::Kind::Length ).c_str() },
                                          { "Charge" } },
                          ImGuiTableFlags_ScrollY, ImVec2( 0.f, table_h ) ) )
        return;
    ImGuiListClipper clipper;
    clipper.Begin( (int)data.latest_vortices.size() );
    while ( clipper.Step() ) {
        for ( int i = clipper.DisplayStart; i < clipper.DisplayEnd; ++i ) {
            const auto& vtx = data.latest_vortices[(std::size_t)i];
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 ); ImGui::TextUnformatted( formatValue( vtx.x, Unit::Kind::Length, false ).c_str() );
            ImGui::TableSetColumnIndex( 1 ); ImGui::TextUnformatted( formatValue( vtx.y, Unit::Kind::Length, false ).c_str() );
            ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%+d", vtx.charge );
        }
    }
    endDataTable();
}

}

#endif
