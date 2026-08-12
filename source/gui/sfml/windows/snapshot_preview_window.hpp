#pragma once

#ifdef SFML_RENDER

#include <string>
#include "source/gui/sfml/render/pixel_image.hpp"
#include "source/gui/sfml/windows/snapshot_manager.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// Popup window showing a snapshot's wavefunction matrix (small abs2 image) and
// the parameter list captured with the snapshot. Opened via the "Preview"
// button in the Control window's snapshot section.
class SnapshotPreviewWindow {
   public:
    bool open = false;
    int  snapshot_index = -1;

    void openFor( int index ) {
        snapshot_index = index;
        open           = true;
        preview_dirty_ = true;
    }

    void render( GuiContext& ctx );

   private:
    // Cached preview image (rebuilt when the snapshot changes or is dirty).
    PixelImage preview_;
    int        preview_index_ = -1;
    int        preview_mode_  = 0; // 0 = abs2, 1 = real, 2 = imag
    int        colormap_idx_  = -1;
    bool       preview_dirty_ = true;

    void rebuildPreview( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
