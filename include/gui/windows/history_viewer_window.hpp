#pragma once

#ifdef SFML_RENDER

#include <future>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "gui/history/history_index.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// History viewer: lazily loads the exported history matrices (the timeoutput/
// subfolder) and shows a single frame with a playable timeline. Since subplan
// 06 this is a TAB BODY inside HistoryMatrixWindow ("History Matrix##histmat"),
// not a window of its own — it no longer owns a beginWindow/endWindow or an
// `open` flag, and the container renders it only while its tab is visible.
// The diff, derivative, and multi-frame comparison build on the same
// HistoryIndex data layer in A2.
class HistoryViewerWindow {
   public:
    void renderBody( GuiContext& ctx );

    // Ask for a directory rescan on the next renderBody (used by the container
    // when the user jumps to the Browse tab so freshly recorded frames show up).
    void requestRescan() { dirty_ = true; }

   private:
    void rebuildPreview( GuiContext& ctx );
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
    std::vector<Type::complex> data_;
    HistoryFrame  loaded_; // frame currently in data_/image_

    // Non-blocking load state (subplan 06): pending_ is the outstanding read
    // for pending_frame_; the previously loaded frame keeps rendering while it
    // is outstanding. last_frame_idx_ drives the scroll-direction prefetch.
    std::shared_future<std::shared_ptr<const FileHandler::LoadResult>> pending_;
    HistoryFrame  pending_frame_;
    int           last_frame_idx_ = -1;

    PixelImage    image_;
    int           colormap_idx_ = -1;
    DisplayMode   display_mode_ = DisplayMode::Abs2;
    bool          log_scale_ = false; // log10 display transform (like the matrix panels)
    bool          playing_ = false;
    double        play_timer_ = 0;
    float         loading_spinner_ = 0.f; // phase for the "loading…" spinner
    std::string   status_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
