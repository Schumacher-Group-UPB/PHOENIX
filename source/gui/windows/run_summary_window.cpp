#ifdef SFML_RENDER

#include "gui/windows/run_summary_window.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "imgui.h"

#include "analysis/matrix_stats.hpp"
#include "compute/device.hpp"
#include "dsl/kernel_format.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "misc/timeit.hpp"
#include "session/simulation_session.hpp"
#include "solver/device_matrix_base.hpp"
#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {
namespace {

/** @brief Compact scientific/engineering formatter for matrix statistics. */
std::string fmtSci( double v ) {
    char buf[32];
    std::snprintf( buf, sizeof( buf ), "%.4g", v );
    return buf;
}

/** @brief A simulation time in ps, auto-scaled to fs/ps/ns/us/ms/s. */
std::string fmtSimTime( double ps ) {
    const double a = std::fabs( ps );
    double       scale = 1.0;
    const char*  unit  = "ps";
    if ( a >= 1e12 )      { scale = 1e-12; unit = "s"; }
    else if ( a >= 1e9 )  { scale = 1e-9;  unit = "ms"; }
    else if ( a >= 1e6 )  { scale = 1e-6;  unit = "us"; }
    else if ( a >= 1e3 )  { scale = 1e-3;  unit = "ns"; }
    else if ( a < 1.0 )   { scale = 1e3;   unit = "fs"; }

    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%.4g %s", ps * scale, unit );
    return buf;
}

/** @brief A wall-clock duration in seconds, auto-scaled. */
std::string fmtWall( double s ) {
    char buf[64];
    if ( s >= 60.0 )
        std::snprintf( buf, sizeof( buf ), "%.0fm %.1fs", std::floor( s / 60.0 ), std::fmod( s, 60.0 ) );
    else if ( s >= 1.0 )
        std::snprintf( buf, sizeof( buf ), "%.2f s", s );
    else if ( s >= 1e-3 )
        std::snprintf( buf, sizeof( buf ), "%.2f ms", s * 1e3 );
    else
        std::snprintf( buf, sizeof( buf ), "%.1f us", s * 1e6 );
    return buf;
}

/** @brief "a .. b" range formatter. */
std::string fmtRange( double lo, double hi ) {
    return fmtSci( lo ) + " .. " + fmtSci( hi );
}

} // namespace

void RunSummaryWindow::capture( GuiContext& ctx, const std::vector<int>& frozen_panels ) {
    data_ = RunSummaryData{};

    auto& sys = ctx.system();
    data_.valid = true;

    if ( ctx.session ) {
        data_.failed = ctx.session->state() == SimulationSession::State::Failed;
        data_.error  = ctx.session->error();
    }

    // Reaching t_max is the only "completed" signal available after a stop: a
    // manual Stop and a natural end both fold the worker to Finished, so the
    // clock is what distinguishes them.
    const double tol = std::max( 1e-9, 1e-6 * std::fabs( (double)sys.t_max ) );
    data_.completed  = sys.t_max > 0.0 && (double)sys.p.t + tol >= (double)sys.t_max;

    data_.t_reached  = (double)sys.p.t;
    data_.t_max      = (double)sys.t_max;
    data_.dt         = (double)sys.p.dt;
    data_.iterations = (std::uint64_t)sys.iteration;

    // TimeIt publishes a STORED steady-state wall clock; it stays frozen once
    // the worker stops, so this is the same source the CLI summary reads.
    data_.preparation_s = PHOENIX::TimeIt::preparationSeconds();
    data_.wall_s        = PHOENIX::TimeIt::wallElapsed();
    data_.steady_sim_s  = std::max( 0.0, (double)sys.p.t - PHOENIX::TimeIt::wallStartSim() );

    const std::uint64_t steady_start = (std::uint64_t)PHOENIX::TimeIt::wallStartIter();
    data_.steady_iters = data_.iterations > steady_start ? data_.iterations - steady_start : 0;

    data_.N_c        = (int)sys.p.N_c;
    data_.N_r        = (int)sys.p.N_r;
    data_.subgrid_c  = (int)sys.p.subgrids_columns;
    data_.subgrid_r  = (int)sys.p.subgrids_rows;
    data_.L_x        = (double)sys.p.L_x;
    data_.L_y        = (double)sys.p.L_y;
    data_.device_mb  = DeviceMatrixBase::global_total_device_mb_max;
    data_.host_mb    = DeviceMatrixBase::global_total_host_mb_max;
    data_.retained_bytes = ctx.panels.retainedResultBytes();

    data_.backend     = sys.backend;
    data_.precision   = DSL::precisionCeilingName( sys.precision );
    data_.rng_engine  = sys.rng_engine;
    data_.random_seed = std::to_string( (unsigned)sys.random_seed );
    data_.output_path = sys.filehandler.outputPath;

    // Only panels this stop actually froze belong to this run; a result kept
    // from an earlier run must survive Dismiss.
    data_.related_panels = frozen_panels;

    const int device_idx = Compute::Device::selected( sys.backend, sys.cuda_device );
    data_.device_name    = device_idx >= 0
                               ? Compute::Device::info( sys.backend, device_idx ).name
                               : std::string( "n/a" );

    // The worker is already halted and joined here; the display lock keeps this
    // scan on the exact same footing as freezePanelsAsResults(), which reads
    // the same host mirrors a few lines earlier.
    auto lock = ctx.solver_ctl.displayLock();
    for ( int i = 0; i < ctx.matrices.count(); ++i ) {
        const auto& desc = ctx.matrices[i];
        if ( !desc.available ) continue;

        RunSummaryMatrixRow row;
        row.label = desc.label;

        // A panel frozen by this stop already owns a copy of this matrix's
        // values: link the row to it instead of duplicating the buffer.
        for ( const auto& panel : ctx.panels.panels ) {
            if ( !panel.is_result || !panel.open || panel.retainedBytes() == 0 ) continue;
            if ( std::find( frozen_panels.begin(), frozen_panels.end(), panel.panel_id )
                 == frozen_panels.end() )
                continue;
            if ( panel.result_label != desc.label ) continue;
            row.panel_id = panel.panel_id;
            break;
        }

        if ( desc.complex_mat ) {
            row.is_complex = true;
            const auto& hd = desc.complex_mat->getDisplayData();
            if ( PHOENIX::Analysis::scanMatrixStats( hd.data(), nullptr, hd.size(), row.stats ) ) {
                if ( row.panel_id == 0 && !hd.empty() )
                    row.complex_data.assign( hd.begin(), hd.end() );
                data_.matrices.push_back( std::move( row ) );
            }
        } else if ( desc.real_mat ) {
            row.is_complex = false;
            const auto& hd = desc.real_mat->getDisplayData();
            if ( PHOENIX::Analysis::scanMatrixStats( nullptr, hd.data(), hd.size(), row.stats ) ) {
                if ( row.panel_id == 0 && !hd.empty() )
                    row.real_data.assign( hd.begin(), hd.end() );
                data_.matrices.push_back( std::move( row ) );
            }
        }
    }
}

void RunSummaryWindow::reset() {
    data_ = RunSummaryData{};
}

void RunSummaryWindow::renderRow( const char* label, const std::string& value, const char* tooltip ) {
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex( 0 );
    ImGui::AlignTextToFramePadding();
    ImGui::TextDisabled( "%s", label );
    if ( tooltip ) attachTooltip( "%s", tooltip );

    ImGui::TableSetColumnIndex( 1 );
    ImGui::AlignTextToFramePadding();
    ImGui::TextWrapped( "%s", value.c_str() );
}

void RunSummaryWindow::renderMatrices( GuiContext& ctx ) {
    if ( data_.matrices.empty() ) {
        ImGui::TextDisabled( "No matrices were available at the end of the run." );
        return;
    }

    ImGui::SetNextItemWidth( 180.f );
    ImGui::InputTextWithHint( "##runsum_filter", "Search matrices...", matrix_filter_,
                              sizeof( matrix_filter_ ) );

    ImGui::BeginChild( "##runsum_mtx_scroll", ImVec2( 0.f, 280.f ), ImGuiChildFlags_Borders );

    const ImGuiTableFlags flags = ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg |
                                  ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_PadOuterX;
    if ( ImGui::BeginTable( "##runsum_mtx", 7, flags ) ) {
        ImGui::TableSetupColumn( "Matrix", ImGuiTableColumnFlags_WidthStretch, 1.0f );
        ImGui::TableSetupColumn( "Kind", ImGuiTableColumnFlags_WidthFixed, 40.f );
        ImGui::TableSetupColumn( "Peak", ImGuiTableColumnFlags_WidthFixed, 84.f );
        ImGui::TableSetupColumn( "Mean", ImGuiTableColumnFlags_WidthFixed, 84.f );
        ImGui::TableSetupColumn( "Re range", ImGuiTableColumnFlags_WidthFixed, 126.f );
        ImGui::TableSetupColumn( "Im range", ImGuiTableColumnFlags_WidthFixed, 126.f );
        ImGui::TableSetupColumn( "View", ImGuiTableColumnFlags_WidthFixed, 64.f );
        ImGui::TableHeadersRow();

        for ( std::size_t i = 0; i < data_.matrices.size(); ++i ) {
            auto& row = data_.matrices[i];

            if ( matrix_filter_[0] != '\0' ) {
                // Case-insensitive substring match, same behaviour as the
                // Overview window's matrix filter.
                std::string hay = row.label;
                std::string needle = matrix_filter_;
                std::transform( hay.begin(), hay.end(), hay.begin(),
                                []( unsigned char c ) { return (char)std::tolower( c ); } );
                std::transform( needle.begin(), needle.end(), needle.begin(),
                                []( unsigned char c ) { return (char)std::tolower( c ); } );
                if ( hay.find( needle ) == std::string::npos ) continue;
            }

            ImGui::PushID( (int)i );
            ImGui::TableNextRow();

            ImGui::TableSetColumnIndex( 0 );
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( row.label.c_str() );

            ImGui::TableSetColumnIndex( 1 );
            ImGui::AlignTextToFramePadding();
            ImGui::TextDisabled( "%s", row.is_complex ? "C" : "R" );
            attachTooltip( row.is_complex ? "Complex-valued matrix" : "Real-valued matrix" );

            ImGui::TableSetColumnIndex( 2 );
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( fmtSci( row.stats.max_abs ).c_str() );
            if ( row.is_complex )
                attachTooltip( "max |z| = %s\nmax |z|^2 = %s",
                               fmtSci( row.stats.max_abs ).c_str(),
                               fmtSci( row.stats.max_abs2 ).c_str() );
            else
                attachTooltip( "max |v| of this real-valued matrix" );

            ImGui::TableSetColumnIndex( 3 );
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( fmtSci( row.stats.mean_abs ).c_str() );

            ImGui::TableSetColumnIndex( 4 );
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted( fmtRange( row.stats.min_re, row.stats.max_re ).c_str() );
            if ( !row.is_complex ) attachTooltip( "Value range of this real-valued matrix" );

            ImGui::TableSetColumnIndex( 5 );
            ImGui::AlignTextToFramePadding();
            if ( row.is_complex )
                ImGui::TextUnformatted( fmtRange( row.stats.min_im, row.stats.max_im ).c_str() );
            else
                ImGui::TextDisabled( "\xE2\x80\x94" );

            // View: link to the panel this stop already froze, open a new one
            // from the captured values, or say that the view was closed.
            ImGui::TableSetColumnIndex( 6 );
            MatrixPanel* existing = nullptr;
            if ( row.panel_id != 0 ) {
                for ( auto& panel : ctx.panels.panels ) {
                    if ( panel.panel_id == row.panel_id && panel.open ) {
                        existing = &panel;
                        break;
                    }
                }
                if ( !existing ) row.panel_id = 0; // user closed it
            }

            const bool has_data = !row.complex_data.empty() || !row.real_data.empty();
            if ( existing ) {
                if ( ghostButton( "Show" ) )
                    ImGui::SetWindowFocus( existing->title.c_str() );
                attachTooltip( "Focus the result panel showing this matrix" );
            } else if ( has_data ) {
                if ( accentButton( "View" ) ) {
                    const int id = ctx.panels.addResult(
                        ctx, row.label, std::move( row.complex_data ), std::move( row.real_data ),
                        row.is_complex, data_.N_c, data_.N_r, data_.L_x, data_.L_y,
                        data_.t_reached );
                    if ( id != 0 ) {
                        row.panel_id = id;
                        data_.related_panels.push_back( id );
                    }
                }
                attachTooltip( "Open a result panel for this matrix" );
            } else {
                ImGui::BeginDisabled();
                ImGui::Button( "Closed" );
                ImGui::EndDisabled();
                attachTooltip( "This result panel was closed; its retained data was released." );
            }

            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::EndChild();
}

std::string RunSummaryWindow::toText() const {
    std::string s;
    s += "PHOENIX run summary\n";
    s += "State: " + std::string( data_.failed ? "failed" : data_.completed ? "completed" : "stopped early" ) + "\n";
    if ( !data_.error.empty() ) s += "Error: " + data_.error + "\n";
    s += "t: " + fmtSimTime( data_.t_reached ) + " / " + fmtSimTime( data_.t_max ) + "\n";
    s += "dt: " + fmtSimTime( data_.dt ) + "\n";
    s += "iterations: " + std::to_string( data_.iterations ) + "\n";
    s += "preparation: " + fmtWall( data_.preparation_s ) + "\n";
    s += "steady runtime: " + fmtWall( data_.wall_s ) + "\n";
    if ( data_.steady_iters > 0 )
        s += "ms/iteration: " + fmtSci( data_.wall_s * 1e3 / (double)data_.steady_iters ) + "\n";
    if ( data_.wall_s > 0.0 )
        s += "ps/s: " + fmtSci( data_.steady_sim_s / data_.wall_s ) + "\n";
    s += "grid: " + std::to_string( data_.N_c ) + " x " + std::to_string( data_.N_r ) + "\n";
    s += "subgrids: " + std::to_string( data_.subgrid_c ) + " x " + std::to_string( data_.subgrid_r ) + "\n";
    s += "backend: " + data_.backend + " (" + data_.precision + ")\n";
    s += "device: " + data_.device_name + "\n";
    s += "seed / RNG: " + data_.random_seed + " / " + data_.rng_engine + "\n";
    s += "output: " + data_.output_path + "\n";
    s += "\nMatrices:\n";
    for ( const auto& row : data_.matrices ) {
        s += "  " + row.label + ( row.is_complex ? " [C]" : " [R]" )
             + "  peak=" + fmtSci( row.stats.max_abs )
             + "  mean=" + fmtSci( row.stats.mean_abs )
             + "  Re=" + fmtRange( row.stats.min_re, row.stats.max_re );
        if ( row.is_complex )
            s += "  Im=" + fmtRange( row.stats.min_im, row.stats.max_im );
        s += "\n";
    }
    return s;
}

void RunSummaryWindow::render( GuiContext& ctx ) {
    if ( !open ) {
        // Closed (X, menu toggle, Dismiss): the captured run is no longer
        // needed. Result panels hold their own copies and are untouched.
        if ( data_.valid ) reset();
        return;
    }

    ImGui::SetNextWindowSize( ImVec2( 780, 620 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 520, 60 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Run Summary##runsum", &open );

    // Closed via the window's X: the captured run can be dropped. Existing
    // result panels own their data and stay exactly as they are.
    if ( !open ) {
        reset();
        endWindow();
        return;
    }

    if ( !data_.valid ) {
        ImGui::TextDisabled( ctx.hasSolver() ? "Run in progress. Statistics are captured when the run ends."
                                             : "No finished run yet." );
        endWindow();
        return;
    }

    // Outcome banner. The colour carries the result before any number is read.
    const ImVec4 col = data_.failed    ? Theme::danger()
                       : data_.completed ? Theme::success()
                                         : Theme::warning();
    ImGui::PushStyleColor( ImGuiCol_Text, col );
    ImGui::TextUnformatted( data_.failed    ? "Run failed"
                            : data_.completed ? "Run completed"
                                              : "Run stopped early" );
    ImGui::PopStyleColor();
    if ( data_.failed && !data_.error.empty() )
        ImGui::TextWrapped( "%s", data_.error.c_str() );

    if ( ghostButton( "Copy summary##runsum_copy" ) )
        ImGui::SetClipboardText( toText().c_str() );
    attachTooltip( "Copy the whole summary as plain text" );

    ImGui::SameLine();
    const bool dismiss = dangerButton( "Dismiss run##runsum_dismiss" );
    attachTooltip( "Close this summary and every result view belonging to this run.\n"
                   "The run's retained data is released." );

    ImGui::Spacing();
    sectionCardBegin( "##runsum_run" );
    if ( ImGui::BeginTable( "##runsum_rows", 2,
                            ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_BordersInnerH |
                                ImGuiTableFlags_PadOuterX ) ) {
        ImGui::TableSetupColumn( "label", ImGuiTableColumnFlags_WidthFixed, 122.f );
        ImGui::TableSetupColumn( "value", ImGuiTableColumnFlags_WidthStretch );

        renderRow( "Simulation time", fmtSimTime( data_.t_reached ) + " / " + fmtSimTime( data_.t_max ) );
        renderRow( "Final dt", fmtSimTime( data_.dt ) );
        renderRow( "Iterations", std::to_string( data_.iterations ) );
        renderRow( "Preparation", fmtWall( data_.preparation_s ),
                   "First output step: first-use JIT compilation and warm-up." );
        renderRow( "Steady runtime", fmtWall( data_.wall_s ),
                   "Wall clock after the preparation step was excluded." );

        std::string rate;
        if ( data_.steady_iters > 0 ) {
            char buf[128];
            std::snprintf( buf, sizeof( buf ), "%.3f ms/it", data_.wall_s * 1e3 / (double)data_.steady_iters );
            rate = buf;
        } else {
            rate = "--";
        }
        if ( data_.wall_s > 0.0 ) {
            char buf[64];
            std::snprintf( buf, sizeof( buf ), "  |  %.4g ps/s", data_.steady_sim_s / data_.wall_s );
            rate += buf;
        }
        renderRow( "Rate", rate );

        renderRow( "Grid", std::to_string( data_.N_c ) + " x " + std::to_string( data_.N_r ) );
        renderRow( "Subgrids", std::to_string( data_.subgrid_c ) + " x " + std::to_string( data_.subgrid_r ) );
        renderRow( "Device memory", fmtSci( data_.device_mb ) + " MB",
                   "Peak device allocation for matrices, same source as the CLI summary." );
        renderRow( "Host memory", fmtSci( data_.host_mb ) + " MB",
                   "Peak host allocation for matrices, same source as the CLI summary." );

        char ret[64];
        std::snprintf( ret, sizeof( ret ), "%.1f MB", (double)data_.retained_bytes / ( 1024.0 * 1024.0 ) );
        renderRow( "Result panels", ret, "Host memory retained by frozen result panels." );
        renderRow( "Backend", data_.backend + "  (" + data_.precision + ")" );
        renderRow( "Device", data_.device_name );
        renderRow( "Seed / RNG", data_.random_seed + "  /  " + data_.rng_engine );
        renderRow( "Output", data_.output_path );
        ImGui::EndTable();
    }
    sectionCardEnd();

    ImGui::Spacing();
    sectionCardBegin( "##runsum_matrices" );
    if ( ImGui::CollapsingHeader( "Matrices##runsum_mtx_hdr", ImGuiTreeNodeFlags_DefaultOpen ) )
        renderMatrices( ctx );
    sectionCardEnd();

    // Dismiss: close the summary AND every result view this run produced. Only
    // the recorded ids are touched, so result panels kept from earlier runs
    // survive.
    if ( dismiss ) {
        for ( auto& panel : ctx.panels.panels ) {
            if ( std::find( data_.related_panels.begin(), data_.related_panels.end(), panel.panel_id )
                 != data_.related_panels.end() )
                panel.open = false;
        }
        open = false;
        reset();
    }

    endWindow();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
