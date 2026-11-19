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

        for ( const auto& [i, c] : fft_ui_.cache ) {
            const int n = (int)c.freq.size();

            bool ok = false;
            float mag = 0.f, phase = 0.f;
            if ( n >= 2 && (int)c.bins.size() == n &&
                 fft_ui_.cursor_f >= c.freq.front() && fft_ui_.cursor_f <= c.freq.back() ) {
                int k = 0;
                while ( k + 1 < n && c.freq[k + 1] < fft_ui_.cursor_f ) ++k;
                const double t = ( fft_ui_.cursor_f - c.freq[k] ) / ( c.freq[k + 1] - c.freq[k] );
                const std::complex<double> z =
                    std::complex<double>( c.bins[k] ) * ( 1.0 - t )
                    + std::complex<double>( c.bins[k + 1] ) * t;
                mag   = (float)( std::abs( z ) / (double)c.win_n );
                phase = (float)std::arg( z );
                ok = true;
            }

            double band_pow = 0.0, total_pow = 0.0;
            for ( int k = 0; k < n; ++k ) {
                const double p = std::norm( c.bins[k] ) / (double)( c.win_n * c.win_n );
                total_pow += p;
                if ( c.freq[k] >= fft_ui_.band_lo && c.freq[k] <= fft_ui_.band_hi )
                    band_pow += p;
            }

            double num = 0.0, den = 0.0;
            for ( int k = 0; k < n; ++k ) {
                const double m = std::abs( c.bins[k] ) / (double)c.win_n;
                num += c.freq[k] * m * m;
                den += m * m;
            }

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex( 0 );
            ImGui::PushStyleColor( ImGuiCol_Text, c.col );
            ImGui::TextUnformatted( c.point_name.c_str() );
            ImGui::PopStyleColor();
            ImGui::TableSetColumnIndex( 1 );
            if ( ok ) ImGui::Text( "%.3e", (double)mag ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 2 );
            if ( ok ) ImGui::Text( "%.3f", (double)phase ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 3 ); ImGui::Text( "%.3e", band_pow );
            ImGui::TableSetColumnIndex( 4 );
            if ( total_pow > 0.0 ) ImGui::Text( "%.3f", band_pow / total_pow ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 5 );
            if ( den > 0.0 ) ImGui::Text( "%.4f", num / den ); else ImGui::TextUnformatted( "--" );
            ImGui::TableSetColumnIndex( 6 ); ImGui::Text( "%.3e", total_pow );
        }
        ImGui::EndTable();
    }
}

void TrackedPointsWindow::renderCursorExports( GuiContext& ctx ) {
    const std::string dir = exportDir( ctx.system(), ExportKind::Csv );
    ImGui::TextDisabled( "Export to: %s", dir.c_str() );

    auto fmt = []( double v, const char* spec ) {
        char b[48];
        std::snprintf( b, sizeof( b ), spec, v );
        return std::string( b );
    };

    if ( ghostButton( ICON_DOWNLOAD "  Export FFT CSV##tevfft_expfft" ) && !fft_ui_.cache.empty() ) {
        std::vector<std::string> header{ "freq_1ps" };
        for ( const auto& [i, c] : fft_ui_.cache ) {
            header.push_back( c.point_name + "_mag" );
            header.push_back( c.point_name + "_phase" );
        }
        const size_t n = fft_ui_.cache.begin()->second.freq.size();
        std::vector<std::vector<std::string>> rows;
        rows.reserve( n );
        for ( size_t k = 0; k < n; ++k ) {
            std::vector<std::string> row{ fmt( (double)fft_ui_.cache.begin()->second.freq[k], "%.6g" ) };
            for ( const auto& [i, c] : fft_ui_.cache ) {
                if ( k < c.freq.size() && k < c.bins.size() ) {
                    const auto& z = c.bins[k];
                    row.push_back( fmt( (double)( std::abs( z ) / (double)c.win_n ), "%.6g" ) );
                    row.push_back( fmt( (double)std::arg( z ), "%.6g" ) );
                } else {
                    row.push_back( "" );
                    row.push_back( "" );
                }
            }
            rows.push_back( std::move( row ) );
        }
        const std::string fname = uniqueExportPath( dir,
            exportFileName( "Time Evolution FFT", "fft", ctx.system().p.t, "fft", "csv" ) );
        last_export_age_ = 0.f;
        last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                          : ( "ERROR: could not write " + fname );
    }
    attachTooltip( "Write freq, per-point magnitude and phase to CSV (primary FFT component)" );
    ImGui::SameLine();
    if ( ghostButton( ICON_DOWNLOAD "  Export peaks CSV##tevfft_exppk" ) ) {
        const std::vector<std::string> header{ "point", "freq_1ps", "amplitude",
                                               "fwhm_1ps", "q", "rel_power" };
        std::vector<std::vector<std::string>> rows;
        for ( const auto& [i, c] : fft_ui_.cache ) {
            for ( const auto& p : pointPeaks( i ) )
                rows.push_back( { c.point_name,
                                  fmt( (double)p.freq, "%.6g" ), fmt( (double)p.amplitude, "%.6g" ),
                                  fmt( (double)p.fwhm, "%.6g" ), fmt( (double)p.q, "%.6g" ),
                                  fmt( (double)p.rel_power, "%.6g" ) } );
        }
        const std::string fname = uniqueExportPath( dir,
            exportFileName( "Time Evolution FFT", "peaks", ctx.system().p.t, "peaks", "csv" ) );
        last_export_age_ = 0.f;
        last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                          : ( "ERROR: could not write " + fname );
    }
    attachTooltip( "Write the peak characterisation table to CSV" );
    ImGui::SameLine();
    if ( ghostButton( ICON_DOWNLOAD "  Export peak tracks CSV##tevfft_exptrk" ) ) {
        const std::vector<std::string> header{ "point", "track", "t", "freq_1ps",
                                               "amplitude", "fwhm_1ps", "q", "rel_power",
                                               "gap", "chirp_1ps", "growth_1ps", "onset_ps" };
        std::vector<std::vector<std::string>> rows;
        auto& pts = ctx.tracked_points.points;
        for ( int i = 0; i < (int)pts.size(); ++i ) {
            auto& tp = pts[i];
            if ( !tp.enabled ) continue;
            const auto it = fft_ui_.cache.find( i );
            const std::string pn = ( it != fft_ui_.cache.end() ) ? it->second.point_name : "?";
            for ( const auto& tr : tp.peak_tracks ) {
                if ( !tr.alive ) continue;
                const auto tv = toVec( tr.t );
                const auto fv = toVec( tr.freq );
                const auto av = toVec( tr.amp );
                const auto hw = toVec( tr.fwhm );
                const auto qv = toVec( tr.q );
                const auto rv = toVec( tr.rel_power );
                const auto cf    = fitline( tv, fv );
                const float chirp = cf.valid ? cf.slope : std::numeric_limits<float>::quiet_NaN();
                const float growth = growthRate( tv, av );
                const float onset  = firstOnset( tv, av, fft_ui_.onset_frac );
                for ( size_t k = 0; k < tv.size(); ++k )
                    rows.push_back( { pn, tr.label,
                                      fmt( (double)tv[k], "%.6g" ), fmt( (double)fv[k], "%.6g" ),
                                      fmt( (double)av[k], "%.6g" ), fmt( (double)hw[k], "%.6g" ),
                                      fmt( (double)qv[k], "%.6g" ), fmt( (double)rv[k], "%.6g" ),
                                      std::to_string( tr.gap ),
                                      fmt( (double)chirp, "%.6g" ),
                                      fmt( (double)growth, "%.6g" ),
                                      fmt( (double)onset, "%.6g" ) } );
            }
        }
        const std::string fname = uniqueExportPath( dir,
            exportFileName( "Time Evolution FFT", "peak_tracks", ctx.system().p.t, "tracks", "csv" ) );
        last_export_age_ = 0.f;
        last_export_ = writeCsvFile( fname, header, rows ) ? ( "Saved: " + fname )
                                                          : ( "ERROR: could not write " + fname );
    }
    attachTooltip( "Write every activated peak's tracked (t, freq, amp, fwhm, q, rel-power)\n"
                   "series plus per-track chirp, growth rate and onset time to CSV" );

    exportStatusLine( last_export_, last_export_age_ );
}

}

#endif
