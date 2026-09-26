#include "gui/windows/topology_window.hpp"

#ifdef SFML_RENDER

#include <algorithm>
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
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_topology.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr int kMaxPlotSamples = 4000; ///< cap copied samples to keep the GUI smooth

/** @brief Copy the trailing @p cap samples of a double series. */
void tailDoubles( const std::vector<double>& src, int cap, std::vector<double>& out ) {
    const int n     = (int)src.size();
    const int start = std::max( 0, n - cap );
    out.assign( src.begin() + start, src.end() );
}

/** @brief Format one double with a printf spec. */
std::string fmtDouble( double v, const char* spec ) {
    char b[64];
    std::snprintf( b, sizeof( b ), spec, v );
    return std::string( b );
}

} // namespace

void TopologyWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 720, 600 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, kTopologyWindowId, &open );

    if ( !ctx.hasSolver() ) {
        ImGui::TextDisabled( "No active run." );
        endWindow();
        return;
    }

    auto* eng = ctx.analysisEngine();

    // --- add controls ---
    ImGui::TextUnformatted( "Add a topology track" );
    if ( ctx.matrices.count() > 0 ) {
        matrix_ = std::clamp( matrix_, 0, ctx.matrices.count() - 1 );
        if ( ImGui::BeginCombo( "Matrix##topo_add", ctx.matrices[matrix_].label.c_str() ) ) {
            for ( int i = 0; i < ctx.matrices.count(); ++i ) {
                const bool sel = ( i == matrix_ );
                if ( ImGui::Selectable( ctx.matrices[i].label.c_str(), sel ) ) matrix_ = i;
                if ( sel ) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }
    ImGui::DragFloat2( "Center (x,y)", &center_x_, 0.1f );
    ImGui::DragFloat( "Radius (0=whole)", &radius_, 0.1f, 0.f, 0.f, "%.3f" );
    ImGui::InputInt( "Min radius", &min_radius_ );
    if ( min_radius_ < 0 ) min_radius_ = 0;
    ImGui::DragFloat( "Threshold", &threshold_, 0.01f, 0.f, 1.f, "%.3f" );
    ImGui::InputText( "Tag##topo", tag_, sizeof( tag_ ) );

    const bool can_add = ctx.matrices.count() > 0 && eng != nullptr;
    if ( !can_add ) ImGui::BeginDisabled();
    if ( ImGui::Button( "Add topology track" ) ) {
        PHOENIX::Analysis::TopologyTrackSpec spec;
        spec.matrix     = ctx.matrices[matrix_].name;
        spec.center_x   = center_x_;
        spec.center_y   = center_y_;
        spec.radius     = radius_;
        spec.min_radius = min_radius_;
        spec.threshold  = threshold_;
        spec.every      = 1;
        spec.tag        = tag_[0] ? std::string( tag_ )
                                  : ( "topology" + std::to_string( eng->topologyCount() + 1 ) );

        ScopedSolverPause pause( ctx.solver_ctl );
        auto              lk = ctx.solver_ctl.displayLock();
        const int engine_idx = eng->addTopology( spec );

        TrackedTopology tt;
        tt.matrix_idx = matrix_;
        tt.engine_idx = engine_idx;
        tt.matrix     = ctx.matrices[matrix_].name;
        tt.label      = tag_[0] ? std::string( tag_ ) : ( ctx.matrices[matrix_].label + " topology" );
        const std::string added_label = tt.label;
        ctx.tracked_topologies.add( std::move( tt ) );

        selected_ = engine_idx;
        status_   = "Added track '" + added_label + "'.";
    }
    if ( !can_add ) ImGui::EndDisabled();
    if ( !status_.empty() ) ImGui::TextWrapped( "%s", status_.c_str() );

    if ( !eng ) { endWindow(); return; }
    if ( eng->topologyCount() == 0 ) {
        ImGui::TextDisabled( "No topology tracks. Add one above, or pass `--trackTopology ...` at launch." );
        endWindow();
        return;
    }

    ImGui::Separator();

    // --- track list ---
    selected_ = std::clamp( selected_, 0, eng->topologyCount() - 1 );
    if ( ImGui::BeginListBox( "##topo_list", ImVec2( -1.f, 80.f ) ) ) {
        for ( int i = 0; i < eng->topologyCount(); ++i ) {
            PHOENIX::Analysis::TopologySeriesView v;
            if ( !eng->topologyAt( i, v ) ) continue;
            std::string row_label = v.matrix + " [" + ( v.tag.empty() ? "?" : v.tag ) + "]";
            if ( v.has_region ) row_label += "  (region)";
            const bool sel = ( i == selected_ );
            if ( ImGui::Selectable( row_label.c_str(), sel ) ) selected_ = i;
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndListBox();
    }

    // --- snapshot the selected track under the display lock ---
    std::vector<double> times, total_charge, vortex_count, winding;
    std::vector<std::vector<PHOENIX::Analysis::Vortex>> vortices;
    std::vector<PHOENIX::Analysis::VortexTrack>         tracks;
    bool        has_region = false;
    std::string label;
    bool        have = false;
    {
        auto lk = ctx.solver_ctl.displayLock();
        PHOENIX::Analysis::TopologySeriesView v;
        if ( eng->topologyAt( selected_, v ) && v.times ) {
            have       = true;
            has_region = v.has_region;
            label      = v.tag.empty() ? v.matrix : v.tag;
            tailDoubles( *v.times, kMaxPlotSamples, times );
            if ( v.total_charge ) tailDoubles( *v.total_charge, kMaxPlotSamples, total_charge );
            if ( v.vortex_count ) tailDoubles( *v.vortex_count, kMaxPlotSamples, vortex_count );
            if ( v.winding )      tailDoubles( *v.winding, kMaxPlotSamples, winding );
            if ( v.vortices ) {
                const int n     = (int)v.vortices->size();
                const int start = std::max( 0, n - kMaxPlotSamples );
                vortices.assign( v.vortices->begin() + start, v.vortices->end() );
            }
            if ( v.tracks ) tracks = *v.tracks;
        }
    }
    if ( !have ) { ImGui::TextDisabled( "No samples yet." ); endWindow(); return; }

    // Plot 1: net charge and vortex count.
    if ( ImPlot::BeginPlot( "##topo_charge", ImVec2( -1.f, 200.f ) ) ) {
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)" );
        ImPlot::SetupAxis( ImAxis_Y1, "Charge / count" );
        const int n = (int)std::min( total_charge.size(), vortex_count.size() );
        if ( n >= 1 ) {
            ImPlot::PlotLine( "total charge", times.data(), total_charge.data(), n );
            ImPlot::PlotLine( "vortex count", times.data(), vortex_count.data(), n );
        }
        ImPlot::EndPlot();
    }

    // Plot 2: the region loop winding (only when a finite region was set).
    if ( has_region ) {
        if ( ImPlot::BeginPlot( "##topo_winding", ImVec2( -1.f, 160.f ) ) ) {
            ImPlot::SetupAxis( ImAxis_X1, "Time (ps)" );
            ImPlot::SetupAxis( ImAxis_Y1, "Winding number" );
            const int n = (int)std::min( times.size(), winding.size() );
            if ( n >= 1 ) ImPlot::PlotLine( "winding", times.data(), winding.data(), n );
            ImPlot::EndPlot();
        }
    }

    // Latest-vortex table of the newest sample.
    if ( !vortices.empty() ) {
        ImGui::Text( "Latest vortices (t = %.3f ps)", times.back() );
        if ( ImGui::BeginTable( "##topo_vtx", 3,
                                ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg |
                                ImGuiTableFlags_SizingStretchProp ) ) {
            ImGui::TableSetupColumn( "x" );
            ImGui::TableSetupColumn( "y" );
            ImGui::TableSetupColumn( "charge" );
            ImGui::TableHeadersRow();
            for ( const auto& vtx : vortices.back() ) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex( 0 ); ImGui::Text( "%.4f", vtx.x );
                ImGui::TableSetColumnIndex( 1 ); ImGui::Text( "%.4f", vtx.y );
                ImGui::TableSetColumnIndex( 2 ); ImGui::Text( "%+d", vtx.charge );
            }
            ImGui::EndTable();
        }
    }

    // Trajectory scatter: one point cloud per continuity track, coloured by
    // charge sign (positive red, negative blue).
    ImGui::Checkbox( "Show trajectories##topo_tracks", &show_tracks_ );
    if ( show_tracks_ ) {
        if ( ImPlot::BeginPlot( "##topo_traj", ImVec2( -1.f, 220.f ) ) ) {
            ImPlot::SetupAxis( ImAxis_X1, "x" );
            ImPlot::SetupAxis( ImAxis_Y1, "y" );
            ImPlot::SetupAxisLimits( ImAxis_X1, -0.5 * (double)ctx.system().p.L_x,
                                     0.5 * (double)ctx.system().p.L_x, ImPlotCond_Once );
            ImPlot::SetupAxisLimits( ImAxis_Y1, -0.5 * (double)ctx.system().p.L_y,
                                     0.5 * (double)ctx.system().p.L_y, ImPlotCond_Once );
            for ( const auto& tr : tracks ) {
                if ( tr.x.empty() ) continue;
                const ImVec4 col = ( tr.charge >= 0 ) ? ImVec4( 1.f, 0.3f, 0.3f, 0.9f )
                                                      : ImVec4( 0.35f, 0.6f, 1.f, 0.9f );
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
            ImPlot::EndPlot();
        }
    }

    ImGui::Checkbox( "Overlay vortices on matrix views", &ctx.tracked_topologies.show_overlay );

    // --- Export CSV ---
    if ( ImGui::Button( "Export CSV##topo_exp" ) ) {
        auto&       sys = ctx.system();
        const std::string dir = exportDir( sys, ExportKind::Csv );
        int written = 0, failed = 0;

        std::vector<std::string> header{ "time_ps", "total_charge", "vortex_count", "winding" };
        std::vector<std::vector<std::string>> rows;
        rows.reserve( times.size() );
        for ( std::size_t i = 0; i < times.size(); ++i ) {
            rows.push_back( { fmtDouble( times[i], "%g" ),
                              fmtDouble( i < total_charge.size() ? total_charge[i] : 0.0, "%.10g" ),
                              fmtDouble( i < vortex_count.size() ? vortex_count[i] : 0.0, "%.10g" ),
                              fmtDouble( i < winding.size() ? winding[i] : 0.0, "%.10g" ) } );
        }
        const std::string path = uniqueExportPath( dir,
            exportFileName( "Topology", label, (double)sys.p.t, "topology", "csv" ) );
        if ( PHOENIX::Analysis::writeCsvFile( path, header, rows ) ) ++written; else ++failed;

        std::vector<std::string> vheader{ "time_ps", "track", "x", "y", "charge" };
        std::vector<std::vector<std::string>> vrows;
        for ( const auto& tr : tracks ) {
            const std::size_t m = std::min( tr.t.size(), std::min( tr.x.size(), tr.y.size() ) );
            for ( std::size_t k = 0; k < m; ++k )
                vrows.push_back( { fmtDouble( tr.t[k], "%g" ), std::to_string( tr.id ),
                                   fmtDouble( tr.x[k], "%.10g" ), fmtDouble( tr.y[k], "%.10g" ),
                                   std::to_string( tr.charge ) } );
        }
        const std::string vpath = uniqueExportPath( dir,
            exportFileName( "Topology", label, (double)sys.p.t, "topology_vortices", "csv" ) );
        if ( PHOENIX::Analysis::writeCsvFile( vpath, vheader, vrows ) ) ++written; else ++failed;

        export_status_age_ = 0.f;
        if ( failed > 0 )
            export_status_ = "ERROR: could not write " + std::to_string( failed ) + " CSV(s)";
        else
            export_status_ = "Saved " + std::to_string( written ) + " CSV(s) to " + dir;
    }
    exportStatusLine( export_status_, export_status_age_ );

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
