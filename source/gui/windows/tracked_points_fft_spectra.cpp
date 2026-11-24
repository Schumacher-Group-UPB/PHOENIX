/**
 * @file tracked_points_fft_spectra.cpp
 * @brief "Time Evolution FFT" popout: synchronisation with the analysis engine's point spectra and peak trackers.
 */

#ifdef SFML_RENDER

#include "gui/windows/tracked_points_window.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "analysis/analysis_engine.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui {

using namespace PHOENIX::Analysis;

namespace {

/**
 * @brief "Psi+(111,190)"-style short name for a point.
 * @param[in,out] ctx [GuiContext&] Context whose matrix registry names the source matrix.
 * @param[in] tp [const TrackedPoint&] Point to name.
 * @return [std::string] Matrix label followed by the (col,row) cell.
 */
std::string pointLabel( GuiContext& ctx, const TrackedPoint& tp ) {
    const std::string& mat = ctx.matrices.validIndex( tp.matrix_idx )
                                 ? ctx.matrices[tp.matrix_idx].label
                                 : std::string( "?" );
    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%s(%d,%d)", mat.c_str(), tp.col, tp.row );
    return buf;
}

}

void TrackedPointsWindow::syncSpectral( GuiContext& ctx ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng ) return;
    auto& points = ctx.tracked_points.points;
    const auto stale = [&]( const TrackedPoint& tp ) {
        return tp.engine_idx >= 0 &&
               ( !tp.spectral.valid || tp.spectral.on != ( show_fft_ || tp.spectral.base_on ) ||
                 tp.spectral.mask != tp.fft_mask || tp.spectral.gen != spectral_gen_ );
    };
    if ( std::none_of( points.begin(), points.end(), stale ) ) return;

    auto lock = ctx.solver_ctl.displayLock();
    for ( auto& tp : points ) {
        if ( !stale( tp ) ) continue;
        PointAnalysisView view;
        if ( !eng->pointAnalysis( tp.engine_idx, view ) ) continue;
        if ( !spectral_seeded_ ) {
            spectral_cfg_    = *view.cfg;
            spectral_seeded_ = true;
        }
        const bool base_on = tp.spectral.valid ? tp.spectral.base_on : view.fft_enabled;
        const bool on      = show_fft_ || base_on;
        SpectralConfig cfg = spectral_edited_ ? spectral_cfg_ : *view.cfg;
        if ( depth_edited_ || !base_on ) cfg.fft_window = hist_window_;
        else                             cfg.fft_window = view.cfg->fft_window;
        eng->setPointSpectral( tp.engine_idx, on, tp.fft_mask, cfg );
        tp.spectral = { true, on, base_on, tp.fft_mask, spectral_gen_ };
    }
}

void TrackedPointsWindow::refreshFftCache( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;
    auto* eng    = ctx.analysisEngine();
    fft_ui_.n_points_seen = (int)points.size();
    fft_ui_.dirty         = false;
    if ( !eng ) {
        fft_ui_.cache.clear();
        return;
    }

    std::vector<int> refreshed;
    {
        std::unique_lock<std::mutex> lock;
        if ( !ctx.solver_ctl.lockDisplay( lock ) ) {
            fft_ui_.dirty = true;
            return;
        }
        for ( int i = 0; i < (int)points.size(); ++i ) {
            const auto& tp = points[i];
            PointAnalysisView view;
            if ( !tp.enabled || !eng->pointAnalysis( tp.engine_idx, view ) ||
                 !view.fft_enabled || view.spectrum->empty() ) {
                fft_ui_.cache.erase( i );
                continue;
            }
            const std::uint64_t version = eng->pointVersion( tp.engine_idx );
            auto& c = fft_ui_.cache[i];
            if ( c.version == version ) continue;
            c.spectrum       = *view.spectrum;
            c.tracker        = *view.tracker;
            c.cfg            = *view.cfg;
            c.version        = version;
            c.readout_valid  = false;
            refreshed.push_back( i );
        }
    }
    for ( int i : refreshed ) {
        auto& c       = fft_ui_.cache[i];
        c.peaks       = detectPeaks( c.spectrum, c.cfg );
        c.track_pkfft = trackDriftSpectra( c.tracker, c.cfg );
    }
    for ( auto& [i, c] : fft_ui_.cache ) {
        c.point_name = pointLabel( ctx, points[i] );
        c.col        = points[i].color;
    }
}

void TrackedPointsWindow::setPeakFollowed( GuiContext& ctx, int idx, const SpectralPeak& peak, bool follow ) {
    auto* eng = ctx.analysisEngine();
    if ( !eng || idx < 0 || idx >= (int)ctx.tracked_points.points.size() ) return;
    const int engine_idx = ctx.tracked_points.points[idx].engine_idx;
    auto lock = ctx.solver_ctl.displayLock();
    if ( follow ) (void)eng->addPointPeak( engine_idx, peak );
    else          (void)eng->removePointPeak( engine_idx, peak.freq );
    fft_ui_.dirty = true;
}

}

#endif
