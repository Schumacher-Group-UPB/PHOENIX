#pragma once

/**
 * @file history_viewer_window.hpp
 * @brief History viewer tab body: browse exported history-matrix frames.
 */

#ifdef SFML_RENDER

#include <future>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "gui/history/history_index.hpp"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief History viewer: lazily loads the exported history matrices (the
 *        matrices/<batch>/ subfolder) and shows a single frame in a full 2D/1D/3D
 *        matrix panel.
 *
 * Uses the same renderMatrixPanelBody the Matrix View windows use, with scales,
 * colormaps and colorbars, plus a playable timeline. It is a TAB BODY inside
 * HistoryMatrixWindow ("History Matrix##histmat"), not a window of its own; it
 * does not own a beginWindow/endWindow or an `open` flag.
 */
class HistoryViewerWindow {
   public:
    /** @brief Render the history-viewer tab body. */
    void renderBody( GuiContext& ctx );

    /**
     * @brief Ask for a directory rescan on the next renderBody (used by the container
     *        when the user jumps to the Browse tab so freshly recorded frames show up).
     */
    void requestRescan() { dirty_ = true; }

   private:
    /**
     * @brief Push the loaded frame into the embedded matrix panel (marked dirty
     *        so the panel re-colourises it on the next renderMatrixPanelBody call).
     */
    void setFrame( const HistoryFrame& f, const std::vector<Type::complex>& data );

    /** @brief Save the currently displayed frame to PNG (from the embedded panel's 2D image). */
    void exportPng( GuiContext& ctx );

    /** @brief Delete the selected frame's full time-slice (all keys at that time) from disk. */
    void deleteFrame( GuiContext& ctx );
    /** @brief Delete every history .txt file in the output directory. */
    void deleteAll( GuiContext& ctx );

    HistoryIndex  index_;       ///< indexed list of available history frames
    std::string   dir_;         ///< directory currently being browsed
    bool          dirty_ = true; ///< needs a directory rescan
    bool          confirm_delete_all_ = false; ///< armed "Delete All" confirm dialog

    std::string   key_;           ///< selected matrix key
    int           frame_idx_ = 0; ///< selected frame index
    HistoryFrame  loaded_;        ///< frame currently in frame_panel_

    /**
     * @brief The embedded matrix panel. It renders the loaded frame as a result panel
     *        (is_result = true) from result_complex, so 2D/1D/3D views, scales,
     *        colormaps and colorbars all work exactly as in the Matrix View windows.
     */
    MatrixPanel   frame_panel_;

    /**
     * @brief Non-blocking load state: pending_ is the outstanding read for
     *        pending_frame_; the last loaded frame keeps rendering while it is
     *        outstanding. last_frame_idx_ drives the scroll-direction prefetch.
     */
    std::shared_future<std::shared_ptr<const FileHandler::LoadResult>> pending_;
    HistoryFrame  pending_frame_;       ///< frame the outstanding read will produce
    int           last_frame_idx_ = -1; ///< last frame index, drives scroll prefetch

    bool          playing_ = false;       ///< whether timeline playback is running
    double        play_timer_ = 0;        ///< accumulated playback time
    float         playback_fps_ = 5.f;    ///< playback speed of the frame timeline
    float         loading_spinner_ = 0.f; ///< phase for the "loading…" spinner
    std::string   status_;                ///< status line text

    /** @brief Collapsed-toolbar group flags (one per bubble; several may be open). */
    bool card_source_ = false, card_playback_ = false, card_cache_ = false;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER

