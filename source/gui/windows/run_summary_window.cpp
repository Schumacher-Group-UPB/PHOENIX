/**
 * @file run_summary_window.cpp
 * @brief Captures and draws the end-of-run statistics of the last finished run.
 */

#ifdef SFML_RENDER

#include "gui/windows/window_registry.hpp"
#include "gui/widgets/kit.hpp"
#include "gui/windows/run_summary_window.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "imgui.h"

#include "analysis/matrix_stats.hpp"
#include "compute/device.hpp"
#include "dsl/kernel_format.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/panels/panel_manager.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/widgets/value_format.hpp"
#include "gui/core/layout_tokens.hpp"
#include "misc/timeit.hpp"
#include "session/simulation_session.hpp"
#include "solver/device_matrix_base.hpp"
#include "system/system_parameters.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::Gui {
namespace {

/**
 * @brief Compact scientific/engineering formatter for matrix statistics.
 * @param[in] v [double] Value to format.
 * @return [std::string] The value with four significant digits.
 */
std::string fmtSci( double v ) {
    char buf[32];
    std::snprintf( buf, sizeof( buf ), "%.4g", v );
    return buf;
}

/**
 * @brief A simulation time in ps, auto-scaled to fs/ps/ns/us/ms/s.
 * @param[in] ps [double] Time in picoseconds.
 * @return [std::string] The value with its unit, from formatValue().
 */
std::string fmtSimTime( double ps ) { return formatValue( ps, Unit::Kind::Time ); }

/**
 * @brief A simulation time for the plain-text report: fmtSimTime() with the micro sign written as "u".
 * @param[in] ps [double] Time in picoseconds.
 * @return [std::string] The value with its unit in plain ASCII.
 */
std::string fmtSimTimeAscii( double ps ) {
    std::string text = fmtSimTime( ps );
    for ( std::size_t pos = text.find( "Âµ" ); pos != std::string::npos; pos = text.find( "Âµ", pos ) )
        text.replace( pos, 2, "u" );
    return text;
}

/**
 * @brief A wall-clock duration in seconds, auto-scaled.
 * @param[in] s [double] Duration in seconds.
 * @return [std::string] `Xm Y.Ys` from one minute, `X.XX s`, `X.XX ms` or `X.X us` below.
 */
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

/**
 * @brief "a .. b" range formatter.
 * @param[in] lo [double] Range start.
 * @param[in] hi [double] Range end.
 * @return [std::string] The text `lo .. hi`, each end formatted by fmtSci().
 */
std::string fmtRange( double lo, double hi ) {
    return fmtSci( lo ) + " .. " + fmtSci( hi );
}

}

void RunSummaryWindow::capture( GuiContext& ctx, const std::vector<int>& frozen_panels ) {
    data_ = RunSummaryData{};

    auto& sys = ctx.system();
    static_cast<PHOENIX::RunSummary&>( data_ ) = PHOENIX::captureRunSummary(
        sys, ctx.session && ctx.session->state() == SimulationSession::State::Failed,
        ctx.session ? ctx.session->error() : std::string() );
    data_.diverged       = ctx.session && ctx.session->diverged();
    data_.retained_bytes = ctx.panels.retainedResultBytes();

    data_.related_panels = frozen_panels;

    auto lock = ctx.solver_ctl.displayLock();
    for ( int i = 0; i < ctx.matrices.count(); ++i ) {
        const auto& desc = ctx.matrices[i];
        if ( !desc.available ) continue;

        RunSummaryMatrixRow row;
        row.label = desc.label;

        for ( const auto& panel : ctx.panels.panels ) {
            if ( !panel.is_result || !panel.open || panel.retainedBytes() == 0 ) continue;
            if ( std::find( frozen_panels.begin(), frozen_panels.end(), panel.panel_id )
                 == frozen_panels.end() )
                continue;
            if ( panel.result_label != desc.label ) continue;
            row.panel_id = panel.panel_id;
            break;
        }

        const DisplayView v = desc.displayView();
        if ( v ) {
            row.is_complex = v.isComplex();
            if ( PHOENIX::Analysis::scanMatrixStats( v.cdata, v.rdata, v.size, row.stats ) ) {
                if ( row.panel_id == 0 && v.size > 0 ) {
                    if ( v.cdata )
                        row.complex_data.assign( v.cdata, v.cdata + v.size );
                    else
                        row.real_data.assign( v.rdata, v.rdata + v.size );
                }
                data_.rows.push_back( std::move( row ) );
            }
        }
    }
}

void RunSummaryWindow::reset() {
    data_ = RunSummaryData{};
}

namespace {

/**
 * @brief One label/value pair of a key-value table.
 */
struct KeyValue {
    const char* label;         ///< Dim label.
    std::string value;         ///< Value text; wraps inside its cell.
    const char* tip = nullptr; ///< Hover text of the label, or null.
};

/**
 * @brief Draws label/value pairs as a borderless table, @p pairs pairs per row.
 * @param[in] id [const char*] ImGui id of the table.
 * @param[in] pairs [int] Label/value pairs per row: 2 for short values, 1 for long ones such as paths.
 * @param[in] rows [const std::vector<KeyValue>&] Pairs in reading order.
 */
void keyValueTable( const char* id, int pairs, const std::vector<KeyValue>& rows ) {
    const ImGuiTableFlags flags = ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_BordersInnerH;
    ImGui::PushStyleVar( ImGuiStyleVar_CellPadding, ImVec2( ImGui::GetStyle().CellPadding.x, Layout::tableCellPadY() ) );
    const bool visible = ImGui::BeginTable( id, 2 * pairs, flags );
    if ( !visible ) {
        ImGui::PopStyleVar();
        return;
    }
    for ( int p = 0; p < pairs; ++p ) {
        ImGui::TableSetupColumn( "label", ImGuiTableColumnFlags_WidthFixed, Layout::px( pairs > 1 ? 104.f : 112.f ) );
        ImGui::TableSetupColumn( "value", ImGuiTableColumnFlags_WidthStretch );
    }
    for ( std::size_t i = 0; i < rows.size(); ++i ) {
        if ( i % pairs == 0 ) ImGui::TableNextRow();
        ImGui::TableSetColumnIndex( 2 * (int)( i % pairs ) );
        ImGui::AlignTextToFramePadding();
        ImGui::TextDisabled( "%s", rows[i].label );
        if ( rows[i].tip ) attachTooltip( "%s", rows[i].tip );
        ImGui::TableSetColumnIndex( 2 * (int)( i % pairs ) + 1 );
        ImGui::AlignTextToFramePadding();
        if ( pairs > 1 ) ImGui::TextUnformatted( rows[i].value.c_str() );
        else             ImGui::TextWrapped( "%s", rows[i].value.c_str() );
    }
    ImGui::EndTable();
    ImGui::PopStyleVar();
}

/**
 * @brief Colour that signals how a run ended.
 * @param[in] d [const RunSummaryData&] Captured run.
 * @return [ImVec4] Danger for a failure, success for a completed run, warning for an early stop.
 */
ImVec4 outcomeColor( const RunSummaryData& d ) {
    return d.failed ? Theme::danger() : d.completed ? Theme::success() : Theme::warning();
}

/**
 * @brief Headline of the outcome card.
 * @param[in] d [const RunSummaryData&] Captured run.
 * @return [const char*] "Run diverged", "Run failed", "Run completed" or "Run stopped early".
 */
const char* outcomeTitle( const RunSummaryData& d ) {
    return d.diverged ? "Run diverged" : d.failed ? "Run failed" : d.completed ? "Run completed" : "Run stopped early";
}

}

void RunSummaryWindow::renderOutcome() {
    const ImVec4 col = outcomeColor( data_ );
    ImGui::PushStyleColor( ImGuiCol_Border, col );
    ImGui::PushStyleColor( ImGuiCol_ChildBg, Theme::mix( Theme::cardBg(), col, 0.14f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildRounding, Layout::px( 8.f ) );
    ImGui::PushStyleVar( ImGuiStyleVar_ChildBorderSize, 1.5f );
    ImGui::PushStyleVar( ImGuiStyleVar_WindowPadding, ImVec2( Layout::px( 14.f ), Layout::px( 10.f ) ) );
    ImGui::BeginChild( "##runsum_outcome", ImVec2( 0.f, 0.f ), ImGuiChildFlags_Borders | ImGuiChildFlags_AutoResizeY );

    const char* icon = data_.failed ? ICON_TRIANGLE_EXCLAMATION : data_.completed ? ICON_CHECK : ICON_PAUSE;
    ImGui::TextColored( col, "%s  %s", icon, outcomeTitle( data_ ) );
    const double share = data_.t_max > 0.0 ? 100.0 * data_.t_reached / data_.t_max : 0.0;
    ImGui::TextDisabled( "reached %s of %s (%.0f%%)", fmtSimTime( data_.t_reached ).c_str(),
                         fmtSimTime( data_.t_max ).c_str(), share );
    if ( data_.diverged ) {
        ImGui::Spacing();
        ImGui::TextWrapped( "%s", data_.error.c_str() );
    } else if ( data_.failed && !data_.error.empty() ) {
        ImGui::Spacing();
        ImGui::TextWrapped( "%s", data_.error.c_str() );
    }

    ImGui::EndChild();
    ImGui::PopStyleVar( 3 );
    ImGui::PopStyleColor( 2 );
}

void RunSummaryWindow::renderRunFigures() {
    std::string step_cost = "--", throughput = "--";
    if ( data_.steady_iters > 0 ) {
        char buf[48];
        std::snprintf( buf, sizeof( buf ), "%.3f ms/it", data_.wall_s * 1e3 / (double)data_.steady_iters );
        step_cost = buf;
        if ( data_.wall_s > 0.0 ) {
            std::snprintf( buf, sizeof( buf ), "%.4g ps/s", data_.steady_sim_s / data_.wall_s );
            throughput = buf;
        }
    }

    char retained[32];
    std::snprintf( retained, sizeof( retained ), "%.1f MB", (double)data_.retained_bytes / ( 1024.0 * 1024.0 ) );

    sectionHeader( "Clock" );
    keyValueTable( "##runsum_clock", 2,
                   { { "Final dt", fmtSimTime( data_.dt ) },
                     { "Iterations", std::to_string( data_.iterations ) },
                     { "Preparation", fmtWall( data_.preparation_s ),
                       "First output step: first-use JIT compilation and warm-up." },
                     { "Steady runtime", fmtWall( data_.wall_s ),
                       "Wall clock after the preparation step was excluded." },
                     { "Step cost", step_cost, "Steady wall time per iteration." },
                     { "Throughput", throughput, "Simulated picoseconds per wall-clock second." } } );

    sectionHeader( "Memory" );
    keyValueTable( "##runsum_mem", 2,
                   { { "Device", fmtSci( data_.device_mb ) + " MB",
                       "Peak device allocation for matrices, same source as the CLI summary." },
                     { "Host", fmtSci( data_.host_mb ) + " MB",
                       "Peak host allocation for matrices, same source as the CLI summary." },
                     { "Result panels", retained, "Host memory retained by frozen result panels." } } );
}

void RunSummaryWindow::renderConfiguration() {
    sectionHeader( "Configuration" );
    keyValueTable( "##runsum_cfg", 2,
                   { { "Grid", std::to_string( data_.N_c ) + " x " + std::to_string( data_.N_r ) },
                     { "Subgrids", std::to_string( data_.subgrid_c ) + " x " + std::to_string( data_.subgrid_r ) },
                     { "Backend", data_.backend + "  (" + data_.precision + ")" },
                     { "Seed / RNG", data_.random_seed + "  /  " + data_.rng_engine } } );
    keyValueTable( "##runsum_cfg_long", 1,
                   { { "Device", data_.device_name }, { "Output folder", data_.output_path } } );
    if ( data_.zone_summary.empty() ) return;
    sectionHeader( "Refinement zones" );
    std::istringstream lines( data_.zone_summary );
    for ( std::string line; std::getline( lines, line ); ) {
        const std::size_t first = line.find_first_not_of( ' ' );
        ImGui::TextWrapped( "%s", first == std::string::npos ? "" : line.c_str() + first );
    }
}

void RunSummaryWindow::renderMatrices( GuiContext& ctx ) {
    sectionHeader( "Matrices" );
    if ( data_.rows.empty() ) {
        (void)emptyState( ICON_TABLE_CELLS, "No matrices were available at the end of the run." );
        return;
    }

    ImGui::SetNextItemWidth( Layout::fieldXl() );
    ImGui::InputTextWithHint( "##runsum_filter", "Search matrices...", matrix_filter_, sizeof( matrix_filter_ ) );

    const float height = std::max( Layout::px( 140.f ), ImGui::GetContentRegionAvail().y );
    if ( !beginDataTable( "##runsum_mtx",
                          { { "Matrix", ImGuiTableColumnFlags_WidthStretch, 1.2f },
                            { "Kind", ImGuiTableColumnFlags_WidthFixed, 40.f },
                            { "Peak", ImGuiTableColumnFlags_WidthFixed, 72.f },
                            { "Mean", ImGuiTableColumnFlags_WidthFixed, 72.f },
                            { "Re range", ImGuiTableColumnFlags_WidthStretch, 1.4f },
                            { "Im range", ImGuiTableColumnFlags_WidthStretch, 1.4f },
                            { "View", ImGuiTableColumnFlags_WidthFixed, 80.f } },
                          ImGuiTableFlags_ScrollY | ImGuiTableFlags_SizingFixedFit, ImVec2( 0.f, height ) ) )
        return;

    const std::string needle = Str::toLower( matrix_filter_ );
    for ( std::size_t i = 0; i < data_.rows.size(); ++i ) {
        auto& row = data_.rows[i];
        if ( !needle.empty() && Str::toLower( row.label ).find( needle ) == std::string::npos ) continue;

        ImGui::PushID( (int)i );
        ImGui::TableNextRow();
        renderMatrixStats( row );
        ImGui::TableSetColumnIndex( 6 );
        renderMatrixView( ctx, row );
        ImGui::PopID();
    }
    endDataTable();
}

void RunSummaryWindow::renderMatrixStats( const RunSummaryMatrixRow& row ) {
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
        attachTooltip( "max |z| = %s\nmax |z|^2 = %s", fmtSci( row.stats.max_abs ).c_str(),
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
    if ( row.is_complex ) ImGui::TextUnformatted( fmtRange( row.stats.min_im, row.stats.max_im ).c_str() );
    else                  ImGui::TextDisabled( "\xE2\x80\x94" );
}

void RunSummaryWindow::renderMatrixView( GuiContext& ctx, RunSummaryMatrixRow& row ) {
    MatrixPanel* existing = nullptr;
    if ( row.panel_id != 0 ) {
        for ( auto& panel : ctx.panels.panels ) {
            if ( panel.panel_id == row.panel_id && panel.open ) {
                existing = &panel;
                break;
            }
        }
        if ( !existing ) row.panel_id = 0;
    }

    if ( existing ) {
        if ( ghostButton( "Show" ) ) ImGui::SetWindowFocus( existing->title.c_str() );
        attachTooltip( "Focus the result panel showing this matrix" );
    } else if ( !row.complex_data.empty() || !row.real_data.empty() ) {
        if ( accentButton( "View" ) ) {
            const int id = ctx.panels.queueResult( row.label, row.complex_data, row.real_data, row.is_complex,
                                                   data_.N_c, data_.N_r, data_.L_x, data_.L_y, data_.t_reached );
            if ( id != 0 ) {
                row.panel_id = id;
                data_.related_panels.push_back( id );
            }
        }
        attachTooltip( "Open a result panel for this matrix" );
    } else {
        ImGui::BeginDisabled();
        (void)buttonSecondary( "Closed" );
        ImGui::EndDisabled();
        attachTooltip( "This result panel was closed; its retained data was released." );
    }
}

std::string RunSummaryWindow::toText() const {
    std::string s;
    s += "PHOENIX run summary\n";
    s += "State: " + std::string( data_.diverged ? "diverged" : data_.failed ? "failed" : data_.completed ? "completed" : "stopped early" ) + "\n";
    if ( !data_.error.empty() ) s += "Error: " + data_.error + "\n";
    s += "t: " + fmtSimTimeAscii( data_.t_reached ) + " / " + fmtSimTimeAscii( data_.t_max ) + "\n";
    s += "dt: " + fmtSimTimeAscii( data_.dt ) + "\n";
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
    if ( !data_.zone_summary.empty() ) s += data_.zone_summary + "\n";
    s += "\nMatrices:\n";
    for ( const auto& row : data_.rows ) {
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
        if ( data_.valid ) reset();
        return;
    }

    ImGui::SetNextWindowPos( ImVec2( 520, 60 ), ImGuiCond_FirstUseEver );
    beginWindow( ctx, "Run Summary##runsum", &open, 0, WindowSize::Medium );

    if ( !open ) {
        reset();
        endWindow();
        return;
    }

    if ( !data_.valid ) {
        if ( ctx.hasSolver() ) {
            if ( emptyState( ICON_PLAY, "Run in progress. The final statistics appear here when the run ends or is stopped.",
                             "Stop run", "End the run now and capture its statistics." ) )
                ctx.pending_stop = true;
        } else {
            if ( emptyState( ICON_CHART_SIMPLE,
                             "No finished run yet. Launch the configured run; its final statistics appear here when it ends.", "Launch" ) )
                ctx.windows.setup.requestLaunch( ctx );
        }
        endWindow();
        return;
    }

    windowToolbarBegin();
    if ( headerAction( "rs_copy", ICON_FLOPPY, "", "Copy summary: copy the whole summary as plain text." ) )
        ImGui::SetClipboardText( toText().c_str() );
    const bool dismiss = headerAction( "rs_dismiss", ICON_XMARK, "",
                                       "Dismiss run: close this summary and every result view belonging to this run.\n"
                                       "The run's retained data is released." );
    windowToolbarEnd();

    renderOutcome();
    renderRunFigures();
    renderConfiguration();
    renderMatrices( ctx );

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

}

#endif
