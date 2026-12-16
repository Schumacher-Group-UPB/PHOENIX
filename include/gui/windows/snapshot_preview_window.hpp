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
 * (2D / line cut / 3D, scales, colormaps, colorbars, zoom/pan, export) plus the
 * captured parameters and envelope summary.
 *
 * Opened via the "Preview" button in the Snapshots window.
 * @note The snapshot's host data is fed into an owned MatrixPanel as a RESULT panel, so
 * every Matrix View control is available without touching the live solver or the
 * matrix registry.
 */
class SnapshotPreviewWindow {
   public:
    bool open = false;          ///< whether the popup is open
    int  snapshot_index = -1;   ///< index of the previewed snapshot, or -1

    /**
     * @brief Open the popup for the snapshot at @p index and force a reload.
     * @param[in] index [int] Snapshot-list index to show.
     */
    void openFor( int index ) {
        snapshot_index = index;
        open           = true;
        reload_        = true;
    }

    /**
     * @brief Draws the preview popup: field selector, matrix body and captured state tables.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    MatrixPanel frame_panel_; ///< The embedded matrix panel. Renders the selected snapshot state component as a result panel (is_result = true) from result_complex, so 2D/1D/3D views, scales, colormaps and colorbars behave exactly as in the Matrix View windows.

    std::string field_;            ///< selected state-component name ("" = first available)
    int         built_index_ = -1; ///< snapshot index currently loaded into frame_panel_
    bool        reload_ = true;    ///< reload the selected field on the next render

    /**
     * @brief Copy the selected snapshot state component into frame_panel_ and mark it
     * dirty so it re-colourises on the next renderMatrixPanelBody call.
     * The snapshot may have been taken on a different grid, so only the captured data is fed through,
     * and result_dirty makes renderMatrixPanelBody re-blit and re-size the image to N_c x N_r.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the snapshot manager and colormaps.
     * @param[in] component [const std::string&] Declared state-component name to show.
     */
    void loadField( GuiContext& ctx, const std::string& component );
};

}

#endif
