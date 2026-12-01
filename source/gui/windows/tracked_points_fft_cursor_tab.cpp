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
#include "gui/widgets/value_format.hpp"
#include "gui/widgets/layout_widgets.hpp"
#include "gui/core/layout_tokens.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;
using namespace PHOENIX::Gui::fft_util;

void TrackedPointsWindow::renderCursorTab( GuiContext& ctx ) {
    (void)ctx;
    ImGui::TextDisabled( "Drag the gold cursor and (when enabled) the two band lines on the spectrum." );
    renderCursorTable();
}

void TrackedPointsWindow::renderCursorTable() {
    if ( beginDataTable( "##cur_tbl", {
            { "Point", ImGuiTableColumnFlags_WidthStretch, 2.5f },
            { "|F|" },
            { "Phase" },
            { "Band power" },
            { "Band share" },
            { axisLabel( "Centroid", Unit::Kind::Frequency ).c_str(), ImGuiTableColumnFlags_WidthStretch, 1.6f },
            { "Total power" } },
            ImGuiTableFlags_ScrollY | ImGuiTableFlags_ScrollX,
            ImVec2( 0.f, std::max( Layout::px( 120.f ), ImGui::GetContentRegionAvail().y ) ) ) ) {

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
        endDataTable();
    }
}

}

#endif
