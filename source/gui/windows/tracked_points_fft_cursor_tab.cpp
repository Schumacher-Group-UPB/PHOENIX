/**
 * @file tracked_points_fft_cursor_tab.cpp
 * @brief "Time Evolution FFT" popout: the Cursor tab readout table and its CSV exports.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <deque>
#include <limits>
#include <map>
#include <numeric>
#include <string>
#include <utility>
#include <vector>
#include "implot.h"
#include "solver/solver.hpp"
#include "analysis/spectrum.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/render/panel_export.hpp"
#include "gui/windows/detail/fft_window_util.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;
using namespace PHOENIX::Gui::fft_util;

void TrackedPointsWindow::renderCursorTab( GuiContext& ctx ) {
    ImGui::TextDisabled( "Drag the gold cursor and (when enabled) the two band lines on the spectrum." );
    ImGui::Separator();

    renderCursorTable();
    ImGui::Separator();

    renderCursorExports( ctx );
}

void TrackedPointsWindow::renderCursorTable() {
    if ( ImGui::BeginTable( "##cur_tbl", 7,
            ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY |
            ImGuiTableFlags_ScrollX ) ) {
        ImGui::TableSetupScrollFreeze( 0, 1 );
        ImGui::TableSetupColumn( "Point" );
        ImGui::TableSetupColumn( "|F| @ f" );
        ImGui::TableSetupColumn( "\xcf\x86 @ f" );
        ImGui::TableSetupColumn( "band \xe2\x88\x91|F|\xc2\xb2" );
        ImGui::TableSetupColumn( "band frac" );
        ImGui::TableSetupColumn( "centroid (1/ps)" );
        ImGui::TableSetupColumn( "\xe2\x88\x91|F|\xc2\xb2" );
        ImGui::TableHeadersRow();

        for ( auto& [i, c] : fft_ui_.cache ) {
            if ( !c.readout_valid || c.readout_version != c.version || c.cursor_f != fft_ui_.cursor_f ||
                 c.band_lo != fft_ui_.band_lo || c.band_hi != fft_ui_.band_hi ) {
                c.cursor          = cursorReadout( c.spectrum, (float)fft_ui_.cursor_f );
                c.band            = bandStats( c.spectrum, (float)fft_ui_.band_lo, (float)fft_ui_.band_hi );
                c.cursor_f        = fft_ui_.cursor_f;
                c.band_lo         = fft_ui_.band_lo;
                c.band_hi         = fft_ui_.band_hi;
                c.readout_version = c.version;
                c.readout_valid   = true;
            }

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::PushStyleColor( ImGuiCol_Text, c.col );
            ImGui::TextUnformatted( c.point_name.c_str() );
            ImGui::PopStyleColor();
            ImGui::TableSetColumnIndex( 1 );
            if ( c.cursor.valid ) ImGui::Text( "%.3e", (double)c.cursor.mag ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 2 );
            if ( c.cursor.valid ) ImGui::Text( "%.3f", (double)c.cursor.phase ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", c.band.band_pow );
            ImGui::TableSetColumnIndex( 4 );
            if ( c.band.total_pow > 0.0 ) ImGui::Text( "%.3f", c.band.frac ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 5 );
            if ( c.band.total_pow > 0.0 ) ImGui::Text( "%.4f", c.band.centroid );
            else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 6 ); ImGui::Text( "%.3e", c.band.total_pow );
        }
        ImGui::EndTable();
    }
}

void TrackedPointsWindow::renderCursorExports( GuiContext& ctx ) {
    const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
    ImGui::TextDisabled( "Export to: %s", dir.c_str() );

    if ( ghostButton( ICON_DOWNLOAD "  Export FFT CSV##tevfft_expfft" ) )
        writePointFiles( ctx, { PointFile::Spectrum } );
    attachTooltip( "Write each point's frequency, magnitude and phase to its own CSV (primary FFT component)" );
    ImGui::SameLine();
    if ( ghostButton( ICON_DOWNLOAD "  Export peaks CSV##tevfft_exppk" ) )
        writePointFiles( ctx, { PointFile::Scatter } );
    attachTooltip( "Write every detected peak over time (frequency, amplitude, FWHM, Q, relative power) to CSV" );
    ImGui::SameLine();
    if ( ghostButton( ICON_DOWNLOAD "  Export peak tracks CSV##tevfft_exptrk" ) )
        writePointFiles( ctx, { PointFile::Peaks, PointFile::Tracks } );
    attachTooltip( "Write every followed peak's tracked series, and its chirp, growth rate,\n"
                   "onset time and mean linewidth, to CSV" );

    exportStatusLine( last_export_, last_export_age_ );
}

}

#endif
