#pragma once

/**
 * @file tracked_cuts_window.hpp
 * @brief "Kymograph" window for tracked line cuts and its FFT sub-windows.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <string>

#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief ImGui window id of a kymograph FFT sub-window of tracked cut @p cut_idx.
 * The visible title names the cut, so several cuts stay distinguishable in tabs, menus and
 * popouts; the `###` suffix is the stable identity, independent of the label.
 * @param[in] cut_label [const std::string&] Label of the tracked cut; any ImGui id suffix is dropped.
 * @param[in] cut_idx [int] Index of the tracked cut.
 * @param[in] spatial [bool] True for the spatial k-FFT window, false for the temporal f-FFT window.
 * @return [std::string] The ImGui window id, "<cut> k-FFT###sfft_<i>" or "<cut> f-FFT###tfft_<i>".
 * @note Shared by window_dispatch (which registers the entries) and renderFftWindow
 * (which begins the window under the same id).
 */
inline std::string kymoFftWindowId( const std::string& cut_label, int cut_idx, bool spatial ) {
    const std::string idx = std::to_string( cut_idx );
    return stripImGuiId( cut_label ) + ( spatial ? " k-FFT###sfft_" : " f-FFT###tfft_" ) + idx;
}

/**
 * @brief "Kymograph" window: space-time heatmaps of tracked line cuts, with optional
 * k-space (spatial FFT) and spectrogram (temporal FFT) panels.
 * @note The FFT panels are separate dispatch-table windows (see renderFftWindow), so
 * each can be docked anywhere or popped into its own OS window.
 */
class TrackedCutsWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the kymograph toolbar, the cut list and one heatmap per cut.
     * A cut created elsewhere still carries the FftCadence struct default, so the
     * window's default rate is seeded into it once; after that the per-popout
     * controls own the values.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief Render one k-space / spectrogram window for tracked cut @p cut_idx.
     * The FFT toggles double as the window-open flags: closing the window clears
     * the toggle, which drops the dispatch-table entry on the next frame. A changed
     * display window always recomputes whatever the cadence, so a slow rate cannot
     * leave the transform showing a window the user has scrolled away from;
     * fftCadenceDue() advances the last-time stamp itself.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] cut_idx [int] Index of the cut the popout belongs to.
     * @param[in] spatial [bool] true selects the k-FFT panel, false the f-FFT panel.
     * Registered as a dispatch-table entry, so it docks and pops out like any window.
     */
    void renderFftWindow( GuiContext& ctx, int cut_idx, bool spatial );

    /**
     * @brief Display-window depth (frames shown / FFT'd), distinct from the
     * retained-buffer cap on TrackedCutSeries.
     * @return [int] Display-window depth in frames.
     */
    int  windowDepth() const { return hist_window_; }
    /**
     * @brief Set the display-window depth (clamped to a minimum of 10).
     * @param[in] w [int] Requested depth in frames; values below 10 are raised to 10.
     */
    void setWindowDepth( int w ) { hist_window_ = std::max( 10, w ); }

   private:
    int   hist_window_    = 256;  ///< how many frames to show and FFT
    float fft_interval_s_ = 0.5f; ///< "Default FFT rate": seeded into each cut's cadences on first sight

    float cut_list_h_           = 0.f; ///< cut-list pane height; 0 = auto-fit to content
    float cut_list_h_effective_ = 0.f; ///< height used last frame (seeds the first drag)

    std::string last_export_; ///< Message from the last Export CSV, faded by exportStatusLine() after ~5 s.
    float       last_export_age_ = 0.f; ///< seconds since the last export message

    bool card_history_ = false, card_fft_ = false, card_export_ = false, card_actions_ = false; ///< Collapsed-toolbar group flags (one per bubble; several may be open).
};

}

#endif
