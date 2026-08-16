#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "cuda/typedef.cuh"
#include "gui/history/history_index.hpp"
#include "gui/render/pixel_image.hpp"
#include "gui/render/value_transform.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// History viewer: lazily loads the exported history matrices (the timeoutput/
// subfolder) and shows a single frame with a playable timeline. The diff,
// derivative, and multi-frame comparison build on the same HistoryIndex data
// layer in A2.
class HistoryViewerWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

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

    PixelImage    image_;
    int           colormap_idx_ = -1;
    DisplayMode   display_mode_ = DisplayMode::Abs2;
    bool          log_scale_ = false; // log10 display transform (like the matrix panels)
    bool          playing_ = false;
    double        play_timer_ = 0;
    std::string   status_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
