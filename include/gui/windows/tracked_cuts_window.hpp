#pragma once

/**
 * @file tracked_cuts_window.hpp
 * @brief "Kymograph" window for tracked line cuts and its FFT sub-windows.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <string>

#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/tracked_cuts.hpp"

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
     * @brief Draws the compact toolbar and one card per cut: a header row with its controls over its heatmap.
     * A cut created elsewhere still carries the FftCadence struct default, so the
     * window's default rate is seeded into it once; after that the per-popout
     * controls own the values.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief Render one k-space / spectrogram window for tracked cut @p cut_idx.
     * On its first appearance the window docks into the node the Kymograph window sits in (the analysis
     * dock in the default layout) and stays floating when the Kymograph window is itself undocked.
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

    /**
     * @brief Removes a cut from the analysis engine and the window, renumbering the engine indices above it.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the engine and solver pause.
     * @param[in] index [int] Index into the tracked cut list.
     */
    void removeCut( GuiContext& ctx, int index );

   private:
    int   hist_window_    = 256;  ///< how many frames to show and FFT
    float fft_interval_s_ = 0.5f; ///< "Default FFT rate": seeded into each cut's cadences on first sight

    ExportStatus last_export_; ///< Message from the last export, shown for about 5 s.

    std::vector<int> header_lines_; ///< Rows each card header occupied last frame, so a collapsed card can reserve their height; one entry per cut.

    /**
     * @brief Draws the toolbar: history, FFT rate, clear and export popovers.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderToolbar( GuiContext& ctx );

    /**
     * @brief Body of the History popover: display window, buffer capacity and the defaults of the next tracked cut.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderHistoryMenu( GuiContext& ctx );

    /**
     * @brief Body of the FFT-rate popover: the default recompute interval and "apply to all".
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderFftRateMenu( GuiContext& ctx );

    /**
     * @brief Body of the Export popover: CSV export through the analysis engine and a window PNG.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderExportMenu( GuiContext& ctx );

    /**
     * @brief Draws one bordered card per cut, dividing the window height between the visible ones.
     * Removal is applied after the loop so the cut list is never mutated while it is drawn.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderCards( GuiContext& ctx );

    /**
     * @brief Draws a card's header: visibility switch, name, component bar, Display popover, FFT switches and remove button.
     * Each switch is one unit with its label, and units that no longer fit the card width wrap to the next row.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] tc [TrackedCut&] Cut the card belongs to.
     * @param[out] rows [int&] Number of rows the header occupied.
     * @return [bool] True when the remove button was pressed.
     */
    bool renderCardHeader( GuiContext& ctx, TrackedCut& tc, int& rows );

    /**
     * @brief Body of a card's Display popover: colour range, colormap, follow, minimap, time line and max track.
     * The max track is disabled unless the displayed component is a magnitude.
     * @param[in,out] ctx [GuiContext&] Supplies the colormap store.
     * @param[in,out] tc [TrackedCut&] Cut whose display settings are edited.
     */
    void renderDisplayMenu( GuiContext& ctx, TrackedCut& tc );


    /**
     * @brief Draws a cut's kymograph heatmap with its time line and max-position track, filling the card.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] tc [TrackedCut&] Cut to draw; its heatmap cache is refreshed when the inputs change.
     * @param[in] index [int] Index of the cut, used for the plot id.
     */
    void renderMainHeatmap( GuiContext& ctx, TrackedCut& tc, int index );

    /**
     * @brief Draws the toolbar of an FFT window: display, recompute and PNG popovers.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] tc [TrackedCut&] Cut whose FFT settings are edited.
     * @param[in] spatial [bool] true for the k-FFT window, false for the f-FFT window.
     */
    void renderFftToolbar( GuiContext& ctx, TrackedCut& tc, bool spatial );
};

}

#endif
