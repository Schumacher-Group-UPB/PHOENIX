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

namespace PHOENIX::Gui {

namespace {

constexpr int kMaxPlotSamples = 4000; ///< cap copied samples to keep the GUI smooth

const char* kProcessing[] = { "complex", "abs", "abs2", "re", "im", "arg" };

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

    // When the selection changes, load that track's spec into the form so it can
    // be edited in place (Apply to selected); Add then clones the form settings.
    if ( eng && selected_ != loaded_selected_ ) {
        PHOENIX::Analysis::TopologyTrackSpec s;
        if ( eng->topologySpecAt( selected_, s ) ) {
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
            comp_ = 0;
            for ( int k = 0; k < IM_ARRAYSIZE( kProcessing ); ++k )
                if ( s.comp == kProcessing[k] ) { comp_ = k; break; }
        }
        loaded_selected_ = selected_;
    }

    // --- group bodies (moved verbatim from the former sections) -------------
    auto body_source = [&]() {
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
    };

    auto body_scope = [&]() {
    const SegmentItem scope_items[] = { { "Whole matrix", Theme::accent() },
                                        { "Circle region", Theme::accent() } };
    (void)segmentedSingle( "##topo_scope", scope_items, 2, scope_ );
    attachTooltip( "Whole matrix: detect vortices over the entire matrix (no region).\n"
                   "Circle region: track only inside a circle; total charge is the loop winding around it." );
    if ( scope_ == 1 ) {
        ImGui::DragFloat2( "Center (x,y)  ##topo", &center_x_, 0.1f );
        ImGui::DragFloat( "Radius##topo", &radius_, 0.1f, 0.f, 0.f, "%.3f" );
        if ( radius_ < 0.f ) radius_ = 0.f;
        ImGui::TextDisabled( "Tip: the matrix view's Track Topology button can place this circle by dragging." );
    }
    };

    auto body_vortex = [&]() {
    (void)inlineFloat( "Threshold", "##topo_thr", &threshold_, 140.f, "%.3g" );
    attachTooltip( "A core counts only when its amplitude is below this value." );
    (void)inlineInt( "Min size (cells)", "##topo_min_size", &min_size_, 0, INT_MAX, 140.f );
    if ( min_size_ < 0 ) min_size_ = 0;
    attachTooltip( "Reject clusters spanning fewer than N cells (0/1 = keep all).\n"
                   "Filters single-cell specks." );
    (void)inlineInt( "Boundary margin", "##topo_margin", &min_radius_, 0, INT_MAX, 140.f );
    if ( min_radius_ < 0 ) min_radius_ = 0;
    attachTooltip( "Ignore singularities within N cells of the grid boundary." );
    (void)inlineFloat( "Min dip (0=off)", "##topo_dip", &min_dip_, 140.f, "%.3f" );
    if ( min_dip_ < 0.f ) min_dip_ = 0.f;
    if ( min_dip_ > 1.f ) min_dip_ = 1.f;
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Reject a vortex unless its core dips below this fraction of the\n"
                           "surrounding amplitude. Removes phase noise in near-empty regions." );
    (void)labeledSwitch( "Core = local min", local_min_, "##topo_lm" );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Accept a vortex only where the amplitude is a local minimum\n"
                           "(a real core). Rejects phase noise in flat, near-empty regions." );
    ImGui::SetNextItemWidth( 140.f );
    ImGui::Combo( "Processing##topo", &comp_, kProcessing, IM_ARRAYSIZE( kProcessing ) );
    if ( ImGui::IsItemHovered() )
        ImGui::SetTooltip( "Component fed to the winding analysis.\n"
                           "'complex' and 'arg' preserve phase winding (vortices);\n"
                           "abs/abs2/re/im are real-valued (node inspection)." );
    };

    auto body_label = [&]() {
    ImGui::InputText( "Tag##topo", tag_, sizeof( tag_ ) );
    };

    auto body_actions = [&]() {
    const auto makeSpec = [&]( const std::string& tag ) {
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
        spec.every      = 1;
        spec.tag        = tag;
        return spec;
    };

    const bool can_add = ctx.matrices.count() > 0 && eng != nullptr;
    {
        ScopedDisabled lock( !can_add );
        if ( accentButton( "Add topology track##topo_addbtn" ) ) {
            PHOENIX::Analysis::TopologyTrackSpec spec =
                makeSpec( tag_[0] ? std::string( tag_ )
                                  : ( "topology" + std::to_string( eng->topologyCount() + 1 ) ) );

            ScopedSolverPause pause( ctx.solver_ctl );
            auto              lk = ctx.solver_ctl.displayLock();
            const int engine_idx = eng->addTopology( spec );

            TrackedTopology tt;
            tt.matrix_idx = matrix_;
            tt.engine_idx = engine_idx;
            tt.matrix     = ctx.matrices[matrix_].name;
            tt.label      = spec.tag;
            tt.center_x   = spec.center_x;
            tt.center_y   = spec.center_y;
            tt.radius     = spec.radius;
            const std::string added_label = tt.label;
            ctx.tracked_topologies.add( std::move( tt ) );
            ctx.system().ensureAnalysisChannel( PHOENIX::OutputChannel::Stats );

            selected_        = engine_idx;
            loaded_selected_ = engine_idx;
            status_          = "Added track '" + added_label + "'.";
        }
    }

    ImGui::SameLine();
    const bool can_apply = can_add && eng->topologyCount() > 0;
    {
        ScopedDisabled lock( !can_apply );
        if ( ghostButton( "Apply to selected##topo_apply" ) ) {
            PHOENIX::Analysis::TopologyTrackSpec spec =
                makeSpec( tag_[0] ? std::string( tag_ )
                                  : ( "topology" + std::to_string( selected_ + 1 ) ) );
            ScopedSolverPause pause( ctx.solver_ctl );
            {
                auto lk = ctx.solver_ctl.displayLock();
                eng->updateTopology( selected_, spec );
            }
            ctx.tracked_topologies.updateMeta( selected_, spec.center_x, spec.center_y, spec.radius, spec.tag );
            status_ = "Updated track '" + spec.tag + "'.";
        }
    }
    if ( !status_.empty() ) ImGui::TextWrapped( "%s", status_.c_str() );
    };

    ImGui::SeparatorText( "Source" );
    body_source();
    ImGui::SeparatorText( "Scope" );
    body_scope();
    ImGui::SeparatorText( "Vortex definition" );
    body_vortex();
    ImGui::SeparatorText( "Label" );
    body_label();
    ImGui::SeparatorText( "Actions" );
    body_actions();

    if ( !eng ) { endWindow(); return; }
    if ( eng->topologyCount() == 0 ) {
        ImGui::TextDisabled( "No topology tracks. Add one above, or pass `--trackTopology ...` at launch." );
        endWindow();
        return;
    }

    ImGui::Separator();

    // --- track list ---
    selected_ = std::clamp( selected_, 0, eng->topologyCount() - 1 );
    int remove_row = -1;
    if ( ImGui::BeginListBox( "##topo_list", ImVec2( -1.f, 80.f ) ) ) {
        for ( int i = 0; i < eng->topologyCount(); ++i ) {
            PHOENIX::Analysis::TopologySeriesView v;
            if ( !eng->topologyAt( i, v ) ) continue;
            std::string row_label = v.matrix + " [" + ( v.tag.empty() ? "?" : v.tag ) + "]";
            row_label += v.has_region ? "  (region)" : "  (whole)";
            ImGui::PushID( i );
            const float  full = ImGui::GetContentRegionAvail().x;
            const float  bw   = ImGui::GetFrameHeight();
            const ImVec2 row0 = ImGui::GetCursorScreenPos();
            const bool   sel  = ( i == selected_ );
            if ( ImGui::Selectable( row_label.c_str(), sel, 0,
                                    ImVec2( std::max( 40.f, full - bw - ImGui::GetStyle().ItemSpacing.x ), 0 ) ) )
                selected_ = i;
            if ( sel ) ImGui::SetItemDefaultFocus();
            ImGui::SameLine();
            ImGui::SetCursorScreenPos( ImVec2( row0.x + full - bw, row0.y ) );
            if ( dangerButton( ICON_XMARK "##topodel", ImVec2( bw, 0 ) ) ) remove_row = i;
            ImGui::PopID();
        }
        ImGui::EndListBox();
    }
    if ( remove_row >= 0 ) {
        ctx.tracked_topologies.remove( ctx, remove_row );
        selected_        = std::max( 0, selected_ - 1 );
        loaded_selected_ = -2; // reload the (different) selected spec next frame
        // The engine list shrank; the snapshot/plots below would be stale.
        endWindow();
        return;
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
    (void)autoscaleButtons( "##topo_charge_auto", charge_follow_ );
    if ( ImPlot::BeginPlot( "##topo_charge", ImVec2( -1.f, 200.f ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( charge_follow_, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
        ImPlot::SetupAxis( ImAxis_Y1, "Charge / count", yf );
        const int n = (int)std::min( total_charge.size(), vortex_count.size() );
        if ( n >= 1 ) {
            ImPlot::PlotLine( "total charge", times.data(), total_charge.data(), n );
            ImPlot::PlotLine( "vortex count", times.data(), vortex_count.data(), n );
        }
        breakFollowOnInteraction( charge_follow_ );
        ImPlot::EndPlot();
    }

    // Plot 2: the boundary-loop winding (region loop, or the whole grid's outer
    // loop for a whole-matrix track).
    (void)autoscaleButtons( "##topo_winding_auto", winding_follow_ );
    if ( ImPlot::BeginPlot( "##topo_winding", ImVec2( -1.f, 150.f ) ) ) {
        ImPlotAxisFlags xf = 0, yf = 0;
        applyAxisFollow( winding_follow_, xf, yf );
        ImPlot::SetupAxis( ImAxis_X1, "Time (ps)", xf );
        ImPlot::SetupAxis( ImAxis_Y1, has_region ? "Winding number" : "Winding (whole grid)", yf );
        const int n = (int)std::min( times.size(), winding.size() );
        if ( n >= 1 ) ImPlot::PlotLine( "winding", times.data(), winding.data(), n );
        breakFollowOnInteraction( winding_follow_ );
        ImPlot::EndPlot();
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
    (void)toggleChip( "Show trajectories##topo_tracks", show_tracks_, Theme::accent() );
    if ( show_tracks_ ) {
        ImGui::SameLine();
        (void)autoscaleButtons( "##topo_traj_auto", traj_follow_ );
        if ( ImPlot::BeginPlot( "##topo_traj", ImVec2( -1.f, 220.f ) ) ) {
            ImPlotAxisFlags xf = 0, yf = 0;
            applyAxisFollow( traj_follow_, xf, yf );
            ImPlot::SetupAxis( ImAxis_X1, "x", xf );
            ImPlot::SetupAxis( ImAxis_Y1, "y", yf );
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
            breakFollowOnInteraction( traj_follow_ );
            ImPlot::EndPlot();
        }
    }

    (void)toggleChip( "Overlay vortices##topo_ovl", ctx.tracked_topologies.show_overlay, Theme::accent() );

    // --- Export CSV ---
    auto body_export = [&]() {
    if ( ghostButton( "Export CSV##topo_exp" ) ) {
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
    };
    ImGui::SeparatorText( "Export" );
    body_export();

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
