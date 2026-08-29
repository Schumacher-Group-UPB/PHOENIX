#pragma once

#ifdef SFML_RENDER

#include <future>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "gui/history/history_index.hpp"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// History viewer: lazily loads the exported history matrices (the timeoutput/
// subfolder) and shows a single frame in a full 2D/1D/3D matrix panel — the same
// renderMatrixPanelBody the Matrix View windows use, with scales, colormaps and
// colorbars — plus a playable timeline. Since subplan 06 this is a TAB BODY
// inside HistoryMatrixWindow ("History Matrix##histmat"), not a window of its
// own; it no longer owns a beginWindow/endWindow or an `open` flag.
class HistoryViewerWindow {
   public:
    void renderBody( GuiContext& ctx );

    // Ask for a directory rescan on the next renderBody (used by the container
    // when the user jumps to the Browse tab so freshly recorded frames show up).
    void requestRescan() { dirty_ = true; }

   private:
    // Push the loaded frame into the embedded matrix panel (marked dirty so the
    // panel re-colourises it on the next renderMatrixPanelBody call).
    void setFrame( const HistoryFrame& f, const std::vector<Type::complex>& data );

    // Save the currently displayed frame to PNG (from the embedded panel's 2D image).
    void exportPng( GuiContext& ctx );

    // Delete the selected frame's full time-slice (all keys at that time) from disk.
    void deleteFrame( GuiContext& ctx );
    // Delete every history .txt file in the output directory.
    void deleteAll( GuiContext& ctx );

    HistoryIndex  index_;
    std::string   dir_;
    bool          dirty_ = true; // needs a directory rescan
    bool          confirm_delete_all_ = false; // armed "Delete All" confirm dialog

    std::string   key_;
    int           frame_idx_ = 0;
    HistoryFrame  loaded_; // frame currently in frame_panel_

    // The embedded matrix panel. It renders the loaded frame as a result panel
    // (is_result = true) from result_complex, so 2D/1D/3D views, scales,
    // colormaps and colorbars all work exactly as in the Matrix View windows.
    MatrixPanel   frame_panel_;

    // Non-blocking load state (subplan 06): pending_ is the outstanding read
    // for pending_frame_; the previously loaded frame keeps rendering while it
    // is outstanding. last_frame_idx_ drives the scroll-direction prefetch.
    std::shared_future<std::shared_ptr<const FileHandler::LoadResult>> pending_;
    HistoryFrame  pending_frame_;
    int           last_frame_idx_ = -1;

    bool          playing_ = false;
    double        play_timer_ = 0;
    float         playback_fps_ = 5.f; // playback speed of the frame timeline
    float         loading_spinner_ = 0.f; // phase for the "loading…" spinner
    std::string   status_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
