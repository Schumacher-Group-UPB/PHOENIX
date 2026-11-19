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
 * @brief History viewer: lazily loads the exported history matrices and shows a single
 * frame in a full 2D/1D/3D matrix panel.
 *
 * Uses the same renderMatrixPanelBody the Matrix View windows use, plus a playable
 * timeline.
 * @note It is a TAB BODY inside HistoryMatrixWindow ("History Matrix##histmat"), not a
 * window of its own: it owns neither a beginWindow/endWindow nor an `open` flag.
 */
class HistoryViewerWindow {
   public:
    /**
     * @brief Draws the source/playback/cache toolbar, the frame scrubber and the panel.
     * Frame reads never block: the previous frame keeps rendering while the read is
     * outstanding, and the neighbours in the scroll direction are prefetched so
     * stepping is instant after the first couple of frames. A failed read stays
     * requested so a broken file is not re-read every frame.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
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
     * The panel is a result panel and never bound to the live registry, so it goes
     * through the same 2D/1D/3D body as a Matrix View window; result_dirty makes
     * that body re-blit and resize its image to the frame's grid.
     * @param[in] f [const HistoryFrame&] Frame whose data is shown; identifies the matrix key and time.
     * @param[in] data [const std::vector<Type::complex>&] Complex values of the frame, Nc*Nr elements.
     */
    void setFrame( const HistoryFrame& f, const std::vector<Type::complex>& data );

    /**
     * @brief Save the currently displayed frame to PNG (from the embedded panel's 2D image).
     * @param[in,out] ctx [GuiContext&] GUI context supplying the output paths.
     */
    void exportPng( GuiContext& ctx );

    /**
     * @brief Delete the selected frame's full time-slice (all keys at that time) from disk.
     * Parks the solver and drains the async write queue first: a file still being
     * written cannot be removed on Windows and the delete would silently fail. The
     * matrix cache is dropped so a re-recorded file at the same path is not stale.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the history folder.
     */
    void deleteFrame( GuiContext& ctx );
    /**
     * @brief Deletes every `.txt`, `.npy` and `.ash` file in the history folder.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the history folder.
     */
    void deleteAll( GuiContext& ctx );

    HistoryIndex  index_;       ///< indexed list of available history frames
    std::string   dir_;         ///< directory currently being browsed
    bool          dirty_ = true; ///< needs a directory rescan
    bool          confirm_delete_all_ = false; ///< armed "Delete All" confirm dialog

    std::string   key_;           ///< selected matrix key
    int           frame_idx_ = 0; ///< selected frame index
    HistoryFrame  loaded_;        ///< frame currently in frame_panel_

    MatrixPanel   frame_panel_; ///< The embedded matrix panel. Renders the loaded frame as a result panel (is_result = true), so 2D/1D/3D views, scales, colormaps and colorbars all work exactly as in the Matrix View windows.

    std::shared_future<std::shared_ptr<const FileHandler::LoadResult>> pending_; ///< Non-blocking load state: pending_ is the outstanding read for pending_frame_, and the last loaded frame keeps rendering while it is outstanding.
    HistoryFrame  pending_frame_;       ///< frame the outstanding read will produce
    int           last_frame_idx_ = -1; ///< last frame index, drives scroll prefetch

    bool          playing_ = false;       ///< whether timeline playback is running
    double        play_timer_ = 0;        ///< accumulated playback time
    float         playback_fps_ = 5.f;    ///< playback speed of the frame timeline
    float         loading_spinner_ = 0.f; ///< phase for the "loading…" spinner
    std::string   status_;                ///< status line text

    bool card_source_ = false, card_playback_ = false, card_cache_ = false; ///< Collapsed-toolbar group flags (one per bubble; several may be open).
};

}

#endif

