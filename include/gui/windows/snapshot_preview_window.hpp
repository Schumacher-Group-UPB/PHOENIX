#pragma once

/**
 * @file snapshot_preview_window.hpp
 * @brief Popup preview of a stored snapshot's wavefunction and parameters.
 */

#ifdef SFML_RENDER

#include <string>
#include "gui/panels/matrix_panel_state.hpp"
#include "gui/windows/snapshot_manager.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Popup showing a snapshot's wavefunction in the full Matrix View body
 *        (2D / line cut / 3D, scales, colormaps, colorbars, zoom/pan, export)
 *        plus the captured parameters and envelope summary.
 *
 * Opened via the "Preview" button in the Snapshots window. The snapshot's host
 * data is fed into an owned MatrixPanel as a RESULT panel, so every control the
 * regular Matrix View windows have is available without touching the live
 * solver or the matrix registry.
 */
class SnapshotPreviewWindow {
   public:
    bool open = false;          ///< whether the popup is open
    int  snapshot_index = -1;   ///< index of the previewed snapshot, or -1

    /** @brief Open the popup for the snapshot at @p index and force a reload. */
    void openFor( int index ) {
        snapshot_index = index;
        open           = true;
        reload_        = true;
    }

    /** @brief Render the preview popup. */
    void render( GuiContext& ctx );

   private:
    /**
     * @brief The embedded matrix panel. It renders the selected snapshot state
     *        component as a result panel (is_result = true) from result_complex,
     *        so 2D/1D/3D views, scales, colormaps and colorbars all behave
     *        exactly as in the Matrix View windows.
     */
    MatrixPanel frame_panel_;

    std::string field_;            ///< selected state-component name ("" = first available)
    int         built_index_ = -1; ///< snapshot index currently loaded into frame_panel_
    bool        reload_ = true;    ///< reload the selected field on the next render

    /**
     * @brief Copy the selected snapshot state component into frame_panel_ as a
     *        result panel and mark it dirty so it re-colourises on the next
     *        renderMatrixPanelBody call.
     */
    void loadField( GuiContext& ctx, const std::string& component );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
