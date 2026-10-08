#pragma once

/**
 * @file tracked_cuts_window.hpp
 * @brief "Kymograph" window for tracked line cuts and its FFT sub-windows.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Stable ImGui window id / menu label for a kymograph FFT sub-window
 *        (k-space spatial FFT or f-space spectrogram) of tracked cut @p cut_idx.
 *        Shared by window_dispatch (which registers the entries) and renderFftWindow
 *        (which begins the window under the same id).
 */
inline std::string kymoFftWindowId( int cut_idx, bool spatial ) {
    return spatial ? "Kymo k-FFT##sfft_" + std::to_string( cut_idx )
                   : "Kymo f-FFT##tfft_" + std::to_string( cut_idx );
}

/**
 * @brief "Kymograph" window: space-time heatmaps of tracked line cuts, with
 *        optional k-space (spatial FFT) and spectrogram (temporal FFT) panels.
 *
 * The FFT panels are separate dispatch-table windows (see renderFftWindow) so
 * each can be docked anywhere or popped into its own OS window.
 */
class TrackedCutsWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the Kymograph window body. */
    void render( GuiContext& ctx );

    /**
     * @brief Render one k-space / spectrogram window for tracked cut @p cut_idx.
     *        Registered as a dispatch-table entry, so it docks and pops out exactly
     *        like any other window. @p spatial selects the k-FFT (true) vs f-FFT
     *        (false) panel.
     */
    void renderFftWindow( GuiContext& ctx, int cut_idx, bool spatial );

    /**
     * @brief Display-window depth (frames shown / FFT'd). Distinct from the
     *        retained-buffer cap on TrackedCutSeries.
     */
    int  windowDepth() const { return hist_window_; }
    /** @brief Set the display-window depth (clamped to a minimum of 10). */
    void setWindowDepth( int w ) { hist_window_ = std::max( 10, w ); }

   private:
    int   hist_window_    = 256;  ///< how many frames to show and FFT
    float fft_interval_s_ = 0.5f; ///< "Default FFT rate": seeded into each cut's cadences on first sight

    float cut_list_h_           = 0.f; ///< cut-list pane height; 0 = auto-fit to content
    float cut_list_h_effective_ = 0.f; ///< height used last frame (seeds the first drag)

    /** @brief Message from the last Export CSV, faded by exportStatusLine() after ~5 s. */
    std::string last_export_;
    float       last_export_age_ = 0.f; ///< seconds since the last export message

    /** @brief Collapsed-toolbar group flags (one per bubble; several may be open). */
    bool card_history_ = false, card_fft_ = false, card_export_ = false, card_actions_ = false;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
