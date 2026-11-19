/**
 * @file tracked_points_fft_spectra.cpp
 * @brief "Time Evolution FFT" popout: spectrum cache rebuild and peak-track bookkeeping.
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

namespace {

/**
 * @brief The FFT input series for one component of a point's trailing window.
 */
struct InputSlice {
    std::vector<float> re, im; ///< Real part, and imaginary part for a complex input.
    bool complex_input = false; ///< True when both re and im feed a complex transform.
};

/**
 * @brief Builds the FFT input for one component bit of a point.
 * @param[in] tp [const TrackedPoint&] Point whose trailing history is sliced.
 * @param[in] n [int] Number of trailing samples.
 * @param[in] bit [unsigned] CompBits flag selecting |psi|^2, Re, Im, arg, complex or |psi|.
 * @return [InputSlice] The series to transform.
 */
InputSlice compSlice( const TrackedPoint& tp, int n, unsigned bit ) {
    InputSlice s;
    switch ( bit ) {
        case CompAbs2:
            s.re = lastN( tp.values_abs, n );
            for ( auto& x : s.re ) x *= x;
            break;
        case CompRe:
            s.re = lastN( tp.values_re, n );
            break;
        case CompIm:
            s.re = lastN( tp.values_im, n );
            break;
        case CompArg:
            s.re = lastN( tp.values_arg, n );
            break;
        case CompZ:
            s.re = lastN( tp.values_re, n );
            s.im = lastN( tp.values_im, n );
            s.complex_input = true;
            break;
        default:
            s.re = lastN( tp.values_abs, n );
            break;
    }
    return s;
}

/**
 * @brief Mean sample spacing over the point's whole history.
 * Taken over the full history rather than the visible window, which keeps the
 * frequency axis stable while the window control is dragged.
 * @param[in] tp [const TrackedPoint&] Point whose time stamps are averaged.
 * @return [float] Mean spacing in ps, or 0 with fewer than two samples.
 */
float meanDt( const TrackedPoint& tp ) {
    if ( tp.times.size() >= 2 )
        return ( tp.times.back() - tp.times.front() ) / (float)( (int)tp.times.size() - 1 );
    return 0.f;
}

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

void TrackedPointsWindow::rebuildFftSpectra( GuiContext& ctx ) {
    auto& points = ctx.tracked_points.points;
    fft_ui_.cache.clear();
    fft_ui_.n_points_seen = (int)points.size();

    for ( int i = 0; i < (int)points.size(); ++i ) {
        auto& tp = points[i];
        if ( !tp.enabled ) continue;
        const int fft_w = std::min( hist_window_, (int)tp.times.size() );
        if ( fft_w < 2 ) continue;
        const int   off     = (int)tp.times.size() - fft_w;
        const float mean_dt = meanDt( tp );
        if ( mean_dt <= 0.f ) continue;

        std::vector<float> wfn_buf;
        const float* wfn_ptr = nullptr;
        if ( apply_smoothing_ ) {
            buildWindowFn( wfn_buf, fft_w, window_fn_type_, window_fn_sigma_, window_fn_power_ );
            wfn_ptr = wfn_buf.data();
        }

        FftUI::Cache c;
        c.win_offset = off;
        c.win_n      = fft_w;
        c.mask_seen  = tp.fft_mask;
        c.col        = tp.color;
        c.is_complex = tp.is_complex;
        c.point_name = pointLabel( ctx, tp );

        bool primary_done = false;
        for ( int b = 0; b < 6; ++b ) {
            const unsigned bit = 1u << b;
            if ( !( tp.fft_mask & bit ) ) continue;
            const InputSlice s = compSlice( tp, fft_w, bit );
            std::vector<float> ffreq;
            std::vector<std::complex<float>> bins;
            if ( s.complex_input )
                computeComplexSpectrumBins( s.re.data(), s.im.data(), (int)s.re.size(),
                                            mean_dt, ffreq, bins, wfn_ptr );
            else
                computeSpectrumBins( s.re.data(), (int)s.re.size(), mean_dt, ffreq, bins, wfn_ptr );
            if ( bins.empty() ) continue;
            std::vector<float> mag( bins.size() );
            for ( size_t k = 0; k < bins.size(); ++k ) mag[k] = std::abs( bins[k] ) / (float)fft_w;
            if ( !primary_done ) {
                c.freq = ffreq;
                c.bins = bins;
                primary_done = true;
            }
            c.comps.push_back( { bit, { std::move( ffreq ), std::move( mag ) } } );
        }
        if ( c.comps.empty() ) continue;

        const float df = ( c.freq.size() >= 2 ) ? ( c.freq[1] - c.freq[0] ) : 1.f;
        if ( fft_ui_.track_tolerance <= 0.f )
            fft_ui_.track_tolerance = 2.5f * df;

        const auto peaks = analyzeSpectralPeaks( c.freq, c.comps[0].second.second,
                                                 fft_ui_.peak_threshold, fft_ui_.max_peaks );

        updatePointTracks( ctx, tp, peaks, df );
        buildTrackDriftSpectra( c, tp );

        fft_ui_.cache[i] = std::move( c );
    }
}

void TrackedPointsWindow::updatePointTracks( GuiContext& ctx, TrackedPoint& tp,
                                             const std::vector<SpectralPeak>& peaks, float df ) {
    if ( !tp.peak_tracks.empty() ) {
        std::vector<int> elig;
        std::vector<float> last_freq;
        std::vector<int>   gaps;
        for ( int k = 0; k < (int)tp.peak_tracks.size(); ++k ) {
            auto& tr = tp.peak_tracks[k];
            if ( tr.alive && !tr.dropped ) {
                elig.push_back( k );
                last_freq.push_back( tr.last_freq );
                gaps.push_back( tr.gap );
            }
        }
        const auto assign = matchPeakTracks( peaks, last_freq, gaps,
                                             fft_ui_.track_tolerance, fft_ui_.max_gap );
        for ( size_t e = 0; e < elig.size(); ++e ) {
            auto& tr = tp.peak_tracks[elig[e]];
            const int  pk       = assign[e];
            const bool advanced = tr.t.empty() || tr.t.back() != tp.times.back();
            if ( pk >= 0 ) {
                tr.last_freq = peaks[pk].freq;
                tr.gap       = 0;
                if ( advanced ) {
                    tr.t.push_back( tp.times.back() );
                    tr.freq.push_back( peaks[pk].freq );
                    tr.amp.push_back( peaks[pk].amplitude );
                    tr.fwhm.push_back( peaks[pk].fwhm );
                    tr.q.push_back( peaks[pk].q );
                    tr.rel_power.push_back( peaks[pk].rel_power );
                }
            } else if ( advanced ) {
                if ( ++tr.gap >= fft_ui_.max_gap ) tr.dropped = true;
            }
        }
        const size_t cap = (size_t)std::max( 10, ctx.tracked_points.max_hist );
        for ( auto& tr : tp.peak_tracks ) {
            trimFront( tr.t, cap ); trimFront( tr.freq, cap ); trimFront( tr.amp, cap );
            trimFront( tr.fwhm, cap ); trimFront( tr.q, cap ); trimFront( tr.rel_power, cap );
        }
    }

    if ( fft_ui_.auto_track_new && !tp.times.empty() ) {
        const float tol = ( fft_ui_.track_tolerance > 0.f )
            ? fft_ui_.track_tolerance : 2.5f * df;
        for ( const auto& p : peaks ) {
            if ( (int)tp.peak_tracks.size() >= TrackedPoint::kMaxTracks ) break;
            bool followed = false;
            for ( const auto& tr : tp.peak_tracks )
                if ( tr.alive && std::fabs( tr.last_freq - p.freq ) <= tol ) {
                    followed = true;
                    break;
                }
            if ( !followed ) (void)addPeakTrack( tp, p );
        }
    }

    if ( ( fft_ui_.peak_track_mode == 1 || fft_ui_.show_peak_track )
         && !tp.times.empty() && !peaks.empty() ) {
        const bool advanced = tp.scat_t.empty() || tp.scat_t.back() != tp.times.back();
        if ( advanced ) {
            for ( const auto& pk : peaks ) {
                tp.scat_t.push_back( tp.times.back() );
                tp.scat_freq.push_back( pk.freq );
                tp.scat_amp.push_back( pk.amplitude );
                tp.scat_fwhm.push_back( pk.fwhm );
                tp.scat_q.push_back( pk.q );
                tp.scat_rel_power.push_back( pk.rel_power );
            }
            const size_t cap = (size_t)std::max( 10, ctx.tracked_points.max_hist );
            trimFront( tp.scat_t, cap ); trimFront( tp.scat_freq, cap );
            trimFront( tp.scat_amp, cap ); trimFront( tp.scat_fwhm, cap );
            trimFront( tp.scat_q, cap ); trimFront( tp.scat_rel_power, cap );
        }
    }
}

void TrackedPointsWindow::buildTrackDriftSpectra( FftUI::Cache& c, const TrackedPoint& tp ) {
    c.track_pkfft.clear();
    for ( const auto& tr : tp.peak_tracks ) {
        if ( !tr.alive || tr.freq.size() < 4 ) continue;
        const int n = (int)tr.freq.size();
        std::vector<float> y( tr.freq.begin(), tr.freq.end() );
        const float mean = std::accumulate( y.begin(), y.end(), 0.f ) / (float)n;
        for ( auto& v : y ) v -= mean;
        std::vector<float> pw;
        const float* pwin = nullptr;
        if ( apply_smoothing_ ) {
            buildWindowFn( pw, n, window_fn_type_, window_fn_sigma_, window_fn_power_ );
            pwin = pw.data();
        }
        const float peak_dt = ( tr.t.size() >= 2 )
            ? ( tr.t.back() - tr.t.front() ) / (float)( (int)tr.t.size() - 1 ) : 0.f;
        if ( peak_dt <= 0.f ) continue;
        std::vector<float> pfreq;
        std::vector<std::complex<float>> pbins;
        computeSpectrumBins( y.data(), n, peak_dt, pfreq, pbins, pwin );
        std::vector<std::pair<float, float>> out( pfreq.size() );
        for ( size_t k = 0; k < pfreq.size(); ++k )
            out[k] = { pfreq[k], std::abs( pbins[k] ) / (float)n };
        c.track_pkfft[tr.id] = std::move( out );
    }
}

}

#endif
