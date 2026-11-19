#pragma once

/**
 * @file fft_window_util.hpp
 * @brief Private helpers shared by the "Time Evolution FFT" translation units.
 *
 * Display transforms, track colours and small container utilities used by more than one of the
 * `tracked_points_fft_*.cpp` files. Nothing here is part of the window's public interface.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <deque>
#include <vector>

#include "imgui.h"
#include "gui/windows/tracked_points.hpp"

namespace PHOENIX::Gui::fft_util {

/**
 * @brief Display transform for the Linear / Log / dB selector.
 * Linear and Log pass the linear magnitude through (Log only switches ImPlot's
 * native Log10 axis), while dB maps to 20*log10(mag / max), floored at -120 dB.
 * @param[in] mag [const std::vector<float>&] Linear magnitudes of one spectrum line.
 * @param[in] db_mode [int] 0 linear, 1 log axis, 2 decibels.
 * @return [std::vector<float>] The values to plot.
 */
inline std::vector<float> displayMag( const std::vector<float>& mag, int db_mode ) {
    if ( db_mode != 2 ) return mag;
    std::vector<float> out( mag.size() );
    float mx = 0.f;
    for ( float m : mag ) mx = std::max( mx, m );
    constexpr float kFloor = -120.f;
    for ( size_t k = 0; k < mag.size(); ++k )
        out[k] = ( mx > 0.f && mag[k] > 0.f )
            ? std::max( 20.f * std::log10( mag[k] / mx ), kFloor )
            : kFloor;
    return out;
}

/**
 * @brief dB value of one magnitude relative to the line's maximum.
 * @param[in] mag [float] Linear magnitude.
 * @param[in] line_max [float] Maximum of the line the value belongs to.
 * @return [float] 20*log10(mag / line_max), floored at -120 dB.
 */
inline float toDb( float mag, float line_max ) {
    constexpr float kFloor = -120.f;
    return ( line_max > 0.f && mag > 0.f )
        ? std::max( 20.f * std::log10( mag / line_max ), kFloor )
        : kFloor;
}

/**
 * @brief Track colour: golden-angle hue rotation per track id.
 * Independent of the point's own colour, so the tracks of one point stay
 * distinguishable from each other.
 * @param[in] id [int] Track id.
 * @return [ImVec4] Opaque RGB colour.
 */
inline ImVec4 trackColor( int id ) {
    const float h = std::fmod( (float)id * 0.6180339887f, 1.0f );
    float r = 1.f, g = 1.f, b = 1.f;
    ImGui::ColorConvertHSVtoRGB( h, 0.85f, 1.f, r, g, b );
    return ImVec4( r, g, b, 1.f );
}

/**
 * @brief Whether an alive track of @p tp already follows a peak near @p freq.
 * @param[in] tp [const TrackedPoint&] Point owning the tracks.
 * @param[in] freq [float] Peak frequency in 1/ps.
 * @param[in] tol [float] Association tolerance in 1/ps.
 * @return [bool] true when an alive track's last frequency is within @p tol of @p freq.
 */
inline bool isTracking( const TrackedPoint& tp, float freq, float tol ) {
    for ( const auto& tr : tp.peak_tracks )
        if ( tr.alive && std::fabs( tr.last_freq - freq ) <= tol ) return true;
    return false;
}

/**
 * @brief Copies a deque into a contiguous vector.
 * std::deque has no data(), but ImPlot needs one.
 * @tparam T Element type.
 * @param[in] dq [const std::deque<T>&] Source deque.
 * @return [std::vector<T>] The elements in order.
 */
template <typename T>
std::vector<T> toVec( const std::deque<T>& dq ) {
    return std::vector<T>( dq.begin(), dq.end() );
}

}

#endif
