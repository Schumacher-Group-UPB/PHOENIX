#pragma once

#ifdef SFML_RENDER

/**
 * @file envelope_editor_window.hpp
 * @brief Owns all Envelope Editor panels.
 */

#include <vector>
#include "gui/envelope/envelope_edit_state.hpp"
#include "misc/matrix_io.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Owns all Envelope Editor panels. Each panel edits one target matrix:
 * spatial components with per-component temporal/noise settings, a live
 * CPU preview, apply-to-GPU and a revision history.
 *
 * Implementation is split across three files:
 *   envelope_editor_window.cpp - window frame + left column (target, list,
 *                                component editor, apply, revisions)
 *   envelope_preview.cpp       - right column (spatial drag canvas, temporal plot)
 *   envelope_apply.cpp         - preview rebuild + apply-to-matrix
 */
class EnvelopeEditorManager {
   public:
    std::vector<EnvelopeEditorPanel> panels; ///< the open editor panels.

    /** @brief Open a new editor panel docked into the default node. */
    void add( GuiContext& ctx );

    /** @brief Drop panels the user closed via the × button. */
    void removeClosed();

    /**
     * @brief Render one panel. Public because the window dispatch table addresses
     * panels individually (each can be popped out into its own OS window).
     */
    void renderPanel( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Host-evaluate an envelope slot at time @p t and upload it to its
     *        device matrix (visualization only; no write-back to the source).
     *
     * Used by the matrix panel's opt-in Envelope card for slots whose envelope
     * is computed inside the physics kernel. @p status receives a short message.
     * @return true when a matrix was written.
     */
    bool recomputeEnvelopeToMatrix( GuiContext& ctx, const std::string& matrix_name,
                                    Type::real t, std::string& status );

   private:
    int next_id_ = 1; ///< next panel id to hand out.

    /** @brief Render the left column: target, component list and editor, apply, revisions. */
    void renderLeftColumn( GuiContext& ctx, EnvelopeEditorPanel& p );
    /** @brief Render the selected component's editor form. */
    void renderComponentEditor( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Load revision `idx`'s components into the panel and rebuild the preview
     * (shared by the "Preview" and "Restore (Apply)" revision buttons).
     */
    void applyRevision( EnvelopeEditorPanel& p, int idx );

    // envelope_preview.cpp
    /** @brief Render the right column: spatial canvas and temporal plot. */
    void renderPreviewColumn( GuiContext& ctx, EnvelopeEditorPanel& p );
    /** @brief Render the interactive spatial drag canvas. */
    void renderSpatialCanvas( GuiContext& ctx, EnvelopeEditorPanel& p );
    /** @brief Render the temporal preview plot. */
    void renderTemporalPlot( GuiContext& ctx, EnvelopeEditorPanel& p );

    // envelope_apply.cpp
    /** @brief Rebuild the CPU preview image from the panel's components. */
    void rebuildPreview( GuiContext& ctx, EnvelopeEditorPanel& p );
    /** @brief Apply the panel's envelope (and noise) to its target matrix. */
    void applyToMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision = true );

    /**
     * @brief Evaluate the panel's components into a standalone host grid (row-major,
     *        N_r x N_c). No device target / solver required. Returns false on an
     *        empty/degenerate grid; `p.last_apply_status` carries the reason.
     */
    bool buildPanelMatrixData( GuiContext& ctx, EnvelopeEditorPanel& p,
                               PHOENIX::Output::MatrixData& out );

    /** @brief Evaluate the panel's envelope and write it to @p path via Output::writeMatrixFile. */
    bool savePanelMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, const std::string& path );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
