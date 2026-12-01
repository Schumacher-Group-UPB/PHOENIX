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
 * @brief Owns all Envelope Editor panels.
 *
 * Each panel edits one target matrix: spatial components with per-component
 * temporal and noise settings, a live CPU preview, apply-to-GPU and a revision
 * history.
 */
class EnvelopeEditorManager {
   public:
    std::vector<EnvelopeEditorPanel> panels; ///< the open editor panels.

    /**
     * @brief Open a new editor panel docked into the default node.
     * A pending `request_mode_build` opens a reference-mode panel instead: it starts
     * from one empty component and offers "Save as mode reference", but still keeps a
     * valid target so the preview and polarization work. Seeding from the target reads
     * host data, which downloads from the device, so the solver is parked around it.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registries and the default dock node.
     * @param[in] target_label [const std::string&] Label of the envelope target to open on (case-insensitive, for example `pulse`); empty or unknown selects the first available target.
     */
    void add( GuiContext& ctx, const std::string& target_label = {} );

    /**
     * @brief Renames each editor after the envelope it currently targets.
     * Only the visible part of the title changes; the `###enved_<id>` suffix is the stable
     * identity. Reference-mode editors keep "Mode Reference". Runs once per frame before the
     * window table is built, so a table entry and its window always carry the same id.
     * @param[in] ctx [const GuiContext&] GUI context supplying the envelope registry.
     */
    void refreshTitles( const GuiContext& ctx );

    /**
     * @brief Drop panels the user closed via the × button.
     */
    void removeClosed();

    /**
     * @brief Render one panel. Public because the window dispatch table addresses
     * panels individually (each can be popped out into its own OS window).
     * The preview is rebuilt and, when Live is on, written straight to the matrix
     * before the window body is drawn, so the panel always shows the state that was
     * just applied. saved_dock_id is only overwritten by a non-zero node id: a window
     * hosted in its own OS window reports node 0, which would otherwise erase where
     * it should return to.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel to render.
     */
    void renderPanel( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Host-evaluate an envelope slot at time @p t and upload it to its
     *        device matrix (visualization only; no write-back to the source).
     *
     * Used by the matrix panel's opt-in Envelope card for slots whose envelope
     * is computed inside the physics kernel. @p status receives a short message.
     * Visualisation only: nothing is written back to the source envelope. Runs under
     * ScopedSolverPause so the upload cannot race the display sync, and stops at the
     * target's slot count rather than the envelope's group count.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and matrix registry.
     * @param[in] matrix_name [const std::string&] Name of the envelope slot (matrix) to evaluate and upload.
     * @param[in] t [Type::real] Simulation time at which the envelope is evaluated.
     * @param[in,out] status [std::string&] Receives a short status message.
     * @return [bool] true when at least one matrix slot was written.
     */
    bool recomputeEnvelopeToMatrix( GuiContext& ctx, const std::string& matrix_name,
                                    Type::real t, std::string& status );

   private:
    int next_id_ = 1; ///< next panel id to hand out.

    /**
     * @brief Render the left column: target, component list and editor, apply, revisions.
     * The apply footer is pinned below a fixed-height scrolling body so a long
     * component list can never push the Apply controls off-screen. Applying also
     * records a timeline event under the slot name with the polarization suffix
     * stripped, so a later replay targets the same slot.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel being edited.
     */
    void renderLeftColumn( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Draws the target matrix selector and the compute strategy.
     * Switching the target reloads the components from the target's envelope under a solver pause.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the envelope registry.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel being edited.
     */
    void renderTargetControls( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Draws the component table (enabled, index, amplitude, position, size) with add and remove.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose components are listed and edited.
     */
    void renderComponentList( EnvelopeEditorPanel& p );

    /**
     * @brief Draws the pinned apply bar: Apply to matrix, the Live chip, Revisions and the state sentence.
     * In reference mode it offers Save as mode reference instead.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel being applied.
     */
    void renderApplyBar( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Draws the revisions popup opened from the apply bar.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose revisions are listed.
     */
    void renderRevisionsPopover( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Records the just-applied envelope and its noise layers as timeline events.
     * The envelope is recorded under the slot name with the polarization suffix stripped, so a later
     * replay targets the same slot.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the timeline recorder.
     * @param[in] p [const EnvelopeEditorPanel&] Panel that was applied.
     */
    void recordApply( GuiContext& ctx, const EnvelopeEditorPanel& p );
    /**
     * @brief Renders the selected component's form, one collapsible section per group.
     * The section open flags are per panel rather than per component, so the layout a
     * user sets up survives switching components. Shape, Placement and Movement exist
     * only for regular layers; a noise layer shows its NoiseState widgets instead.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel being edited.
     */
    void renderComponentEditor( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Load revision `idx`'s components into the panel and rebuild the preview
     * (shared by the "Preview" and "Restore (Apply)" revision buttons).
     * @param[in,out] p [EnvelopeEditorPanel&] Panel receiving the revision's components.
     * @param[in] idx [int] Revision index into the panel's revision list.
     */
    void applyRevision( EnvelopeEditorPanel& p, int idx );

    /**
     * @brief Draws the preview tab strip, its controls and the selected canvas.
     * Every control marks the panel's preview dirty rather than recomputing here, so
     * a frame with many changes still rebuilds the image once.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose preview is shown.
     */
    void renderPreviewColumn( GuiContext& ctx, EnvelopeEditorPanel& p );
    /**
     * @brief Draws the preview image with pan, zoom and the component drag handles.
     * The image quad is V-flipped so physical +y points up, and a screen-down drag
     * therefore decreases physical y. Panning is suppressed while a component drag is
     * active so the two gestures stay exclusive. The hit-testing button spans the whole
     * layout area but only acts inside the drawn image, so the letterbox does not
     * capture clicks.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose spatial preview is drawn and dragged.
     */
    void renderSpatialCanvas( GuiContext& ctx, EnvelopeEditorPanel& p );
    /**
     * @brief Plots the temporal envelopes of every enabled layer with drag handles.
     * Constant-temporal layers participate as a flat line at 1.0 rather than being
     * dropped. The auto range spans each non-constant component's t0 ± 4σ. Drag
     * handles exist only for the selected, unlocked component and edit its first
     * temporal component, which the editor treats as the primary one.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose temporal envelopes are plotted.
     */
    void renderTemporalPlot( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Rebuild the CPU preview image from the panel's components.
     * Static mode sums the raw spatial parts of every temporal group at weight 1;
     * time mode weights each group by its temporal envelope at the preview time,
     * which is the superposition the solver drives. calculate() clears the envelope's
     * cache at the end of every call, so the cache is refilled before each group pass;
     * resize() rather than assign() because the entries are move-only. Noise is added
     * after evaluation, which zeroes the buffer unconditionally.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the grid dimensions.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose preview image is rebuilt.
     */
    void rebuildPreview( GuiContext& ctx, EnvelopeEditorPanel& p );
    /**
     * @brief Writes the panel's envelope and noise layers into the selected target matrix.
     * The write runs under ScopedSolverPause, because the device-to-host display sync
     * would otherwise race the host-to-device upload. The envelope is built first so
     * its group count can drive ensureMatrix(), and the registries are rebuilt
     * whenever storage is allocated. More temporal groups than target slots are
     * collapsed onto one shared group, so the kernel loop cannot read past the
     * buffers. A device-mode slot is never written: the kernel inlines it, so the
     * matrix would only be a redundant second evaluation. The compute mode is
     * normalised after the layers are finalised, which resolves a cached mode on a
     * moving envelope to device — a live edit never passes through validateInputs().
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver and matrix registry.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose layers are written; its status message is updated.
     * @param[in] push_revision [bool] True to record the applied state as a new revision.
     */
    void applyToMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision = true );

    /**
     * @brief Evaluate the panel's components into a standalone host grid (row-major,
     *        N_r x N_c). No device target / solver required. Returns false on an
     *        empty/degenerate grid; `p.last_apply_status` carries the reason.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the grid dimensions.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose components are evaluated.
     * @param[in,out] out [PHOENIX::Output::MatrixData&] Receives the evaluated host grid.
     * @return [bool] false when the grid is degenerate, with the reason in p.last_apply_status.
     */
    bool buildPanelMatrixData( GuiContext& ctx, EnvelopeEditorPanel& p,
                               PHOENIX::Output::MatrixData& out );

    /**
     * @brief Evaluate the panel's envelope and write it to @p path via Output::writeMatrixFile.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the grid dimensions.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose envelope is evaluated.
     * @param[in] path [const std::string&] Destination matrix file path.
     * @return [bool] false when evaluation fails or the file cannot be written.
     */
    bool savePanelMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, const std::string& path );
};

}

#endif
