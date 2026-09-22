#pragma once

/**
 * @file snapshot_preview_window.hpp
 * @brief Popup preview of a stored snapshot's wavefunction and parameters.
 */

#ifdef SFML_RENDER

#include <string>
#include "gui/render/pixel_image.hpp"
#include "gui/windows/snapshot_manager.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Popup window showing a snapshot's wavefunction matrix (small abs2
 *        image) and the parameter list captured with the snapshot.
 *
 * Opened via the "Preview" button in the Control window's snapshot section.
 */
class SnapshotPreviewWindow {
   public:
    bool open = false;          ///< whether the popup is open
    int  snapshot_index = -1;   ///< index of the previewed snapshot, or -1

    /** @brief Open the popup for the snapshot at @p index and force a rebuild. */
    void openFor( int index ) {
        snapshot_index = index;
        open           = true;
        preview_dirty_ = true;
    }

    /** @brief Render the preview popup. */
    void render( GuiContext& ctx );

   private:
    /** @brief Cached preview image (rebuilt when the snapshot changes or is dirty). */
    PixelImage preview_;
    int        preview_index_ = -1; ///< snapshot index the cached image was built from
    int        preview_mode_  = 0;  ///< 0 = abs2, 1 = real, 2 = imag
    int        colormap_idx_  = -1; ///< colormap index, -1 = auto
    bool       preview_dirty_ = true; ///< whether the cached image must be rebuilt

    /** @brief Rebuild the cached preview image from the current snapshot. */
    void rebuildPreview( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
