#pragma once

#ifdef SFML_RENDER

/**
 * @file envelope_editor_window.hpp
 * @brief Owns all Envelope Editor panels.
 */

#include <map>
#include <string>
#include <vector>
#include "gui/envelope/envelope_edit_state.hpp"
#include "misc/matrix_io.hpp"

namespace PHOENIX::Gui {

constexpr const char* kEnvelopeViewWindowId = "Envelope View##envview"; ///< ImGui window id of the Envelope View editor. @note Must match the dispatch-table registration and the beginWindow() call.

struct GuiContext;
struct EnvelopeDescriptor;

/**
 * @brief Owns all Envelope Editor panels.
 *
 * Each panel edits one target matrix: spatial components with per-component
 * temporal and noise settings, a live CPU preview, apply-to-GPU and a revision
 * history. A panel is the single editing state of its envelope slot: an open
 * viewport window (`panels`) or, while no viewport is open, a parked panel
 * (`slot_panels`). The Properties Sources tab edits the panel selected by
 * `sources_target_id`, so a slot's viewport and its Sources entry always share
 * one object. Mode Reference panels are tied to no slot and are listed in
 * Sources beside the slots.
 */
class EnvelopeEditorManager {
   public:
    std::vector<EnvelopeEditorPanel> panels;           ///< the open editor panels (viewport windows), reference panels included.
    std::map<int, EnvelopeEditorPanel> slot_panels;    ///< slot index -> panel parked while no viewport shows the slot; created on first selection in Sources, moved into `panels` when a viewport opens and back when it closes.
    int                                sources_target_id = 0; ///< `panel_id` of the panel the Sources tab edits; 0 selects a default.
    bool                               sources_link_tetm = false; ///< Link TE/TM: every commit also writes the partner polarization slot.
    bool                               view_open = false; ///< The Envelope View window is shown.
    unsigned                           view_dock_id = 0;  ///< Dock node the Envelope View window last sat in; 0 = default node.

    /**
     * @brief Renders the Envelope View window (nothing while `view_open` is false): the spatial image above the temporal plot of the envelope the Sources tab has selected.
     * The view is read-only and follows the Sources selection, so it switches with the selection and redraws
     * while the envelope is edited (the preview is rebuilt here when dirty, even when the slot has no editor
     * viewport). Zoom, pan, colormap and temporal axis options are the selected panel's, shared with its
     * editor viewport. Its settings sidebar holds the spatial and temporal view sections.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registries, dock state and run time.
     */
    void renderView( GuiContext& ctx );

    /**
     * @brief Finds a panel by its id among the open and parked panels.
     * @param[in] panel_id [int] Panel id.
     * @return [EnvelopeEditorPanel*] The panel, or nullptr when no panel has that id.
     */
    EnvelopeEditorPanel* findPanel( int panel_id );

    /**
     * @brief Finds the panel that edits an envelope slot: its open viewport, else its parked panel.
     * Reference panels are tied to no slot and never match.
     * @param[in] slot [int] Index into the envelope registry.
     * @return [EnvelopeEditorPanel*] The panel, or nullptr when none exists yet.
     */
    EnvelopeEditorPanel* panelForSlot( int slot );

    /**
     * @brief Moves the slot's parked panel into `panels` as a viewport; the state is moved, not copied.
     * Sets the window title and marks the panel open.
     * @param[in] slot [int] Index into the envelope registry.
     * @return [bool] true when a parked panel existed and was moved.
     */
    bool adoptSlotPanel( int slot );

    /**
     * @brief Open a new editor panel docked into the default node.
     * A pending `request_mode_build` opens a reference-mode panel instead: it starts
     * from one empty component and offers "Save as mode reference", but still keeps a
     * valid target so the preview and polarization work. Seeding from the target reads
     * host data, which downloads from the device, so the solver is parked around it.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registries and the default dock node.
     * @param[in] target_label [const std::string&] Label of the envelope target to open on (case-insensitive, for example `pulse`); empty or unknown selects the first available target.
     * @return [bool] true when a new editor was opened; false when an editor of the target already exists (it is only focused) or no target is available.
     */
    bool add( GuiContext& ctx, const std::string& target_label = {} );

    /**
     * @brief Renames each editor after the envelope it currently targets.
     * Only the visible part of the title changes; the `###enved_<id>` suffix is the stable
     * identity. Reference-mode editors keep "Mode Reference". Runs once per frame before the
     * window table is built, so a table entry and its window always carry the same id.
     * @param[in] ctx [const GuiContext&] GUI context supplying the envelope registry.
     */
    void refreshTitles( const GuiContext& ctx );

    /**
     * @brief Drops panels the user closed via the × button.
     * A closed slot viewport is parked in `slot_panels` instead of destroyed, so the Sources tab keeps its staged edits, revisions and Live setting;
     * a closed reference panel is discarded.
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

    /**
     * @brief Draws the Sources rail tab: the Envelopes list (slots and reference panels), the target panel's components, presets and apply controls.
     * Edits go to the target panel (`sources_target_id`), the same object a viewport of that slot shows. Works before a launch
     * (edits are staged into the slot envelopes, so the launch runstring and its preview reflect them) and while running
     * (edits are applied to the solver through applyToMatrix).
     * @param[in,out] ctx [GuiContext&] GUI context supplying the envelope registry, solver and workspace.
     */
    void renderSources( GuiContext& ctx );

   private:
    int next_id_ = 1; ///< next panel id to hand out.

    /**
     * @brief Returns the panel that edits a slot, creating and loading a parked one on first use.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registry and solver.
     * @param[in] slot [int] Index into the envelope registry.
     * @return [EnvelopeEditorPanel&] The slot's viewport panel or parked panel.
     */
    EnvelopeEditorPanel& slotPanel( GuiContext& ctx, int slot );

    /**
     * @brief The panel the Sources tab edits; falls back to the first slot that has an envelope when the target is unset or gone.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registry.
     * @return [EnvelopeEditorPanel*] The target panel, or nullptr when no slot is available.
     */
    EnvelopeEditorPanel* sourcesPanel( GuiContext& ctx );

    /**
     * @brief Reads the panel's components from its slot envelope when it was never loaded, or when the envelope changed elsewhere and no edit is staged.
     * The first load also downloads the target matrix snapshot, which parks the solver around the device read.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registry and solver.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel synchronised; reference panels are left alone.
     */
    void syncPanel( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Writes the panel to its slot (and to the TE/TM partner when linked): to the solver while a run exists, otherwise staged for the launch.
     * Clears the staged flag and records the new slot text as synchronised. Reference panels have no slot and are left alone.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registry, solver and timeline.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel committed; `selected_target` is restored on return.
     * @param[in] push_revision [bool] True to record a revision.
     * @param[in] record [bool] True to record the apply on the timeline (only for a run).
     */
    void commitPanel( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision, bool record );

    /**
     * @brief Consumes a pending edit: commits it at once when Live is on, otherwise marks the panel staged.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose `pending_edit` flag is consumed.
     */
    void flushEdit( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Rebuilds a slot's source envelope from the panel's regular components without touching any device.
     * Sets the compute mode and cache steps, normalises the mode and resets the temporal weights.
     * @param[in,out] desc [EnvelopeDescriptor&] Slot whose `source_env` is replaced.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel supplying components; its compute mode index is normalised.
     * @param[in] use_per_group [bool] True to keep every component's temporal list, false to share the first one.
     */
    void commitSourceEnvelope( EnvelopeDescriptor& desc, EnvelopeEditorPanel& p, bool use_per_group );

    /**
     * @brief Stages the panel into its target slot's source envelope only (no solver required).
     * @param[in,out] ctx [GuiContext&] GUI context supplying the envelope registry.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel staged.
     * @param[in] push_revision [bool] True to record a revision.
     * @return [bool] false when the target has no source envelope.
     */
    bool stageToSource( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision );

    /**
     * @brief Records the just-applied envelope and its noise layers as timeline events.
     * The envelope is recorded under the slot name with the polarization suffix stripped, so a later
     * replay targets the same slot.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the timeline recorder.
     * @param[in] p [const EnvelopeEditorPanel&] Panel that was applied.
     */
    void recordApply( GuiContext& ctx, const EnvelopeEditorPanel& p );
    /**
     * @brief Load revision `idx`'s components into the panel and rebuild the preview
     * (shared by the "Preview" and "Restore (Apply)" revision buttons).
     * @param[in,out] p [EnvelopeEditorPanel&] Panel receiving the revision's components.
     * @param[in] idx [int] Revision index into the panel's revision list.
     */
    void applyRevision( EnvelopeEditorPanel& p, int idx );

    /**
     * @brief Draws the canvas of the panel's selected preview tab (spatial or temporal), filling the window body.
     * The tab is switched by previewTabSwitch() in the header and its options live in the sidebar
     * (previewSidebar()); no toolbar strip is drawn.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose preview is shown.
     */
    void renderPreviewColumn( GuiContext& ctx, EnvelopeEditorPanel& p );

    /**
     * @brief Draws the Spatial / Temporal switch of the editor header.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose `active_preview_tab` is edited.
     */
    static void previewTabSwitch( EnvelopeEditorPanel& p );

    /**
     * @brief Draws the preview view sections of the settings sidebar.
     * Every control marks the panel's preview dirty rather than recomputing here, so
     * a frame with many changes still rebuilds the image once.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps, the system and the registry.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose preview options are edited.
     * @param[in] spatial [bool] Draw the spatial section (component, colormap, scale, range, evaluation time, reset).
     * @param[in] temporal [bool] Draw the temporal section (time range, curves, samples).
     */
    void previewSidebar( GuiContext& ctx, EnvelopeEditorPanel& p, bool spatial, bool temporal );
    /**
     * @brief Draws the preview image with pan, zoom and the component drag handles.
     * The image is letterboxed to the physical aspect ratio L_x:L_y, so a round pulse draws round.
     * The image quad is V-flipped so physical +y points up, and a screen-down drag
     * therefore decreases physical y. Panning is suppressed while a component drag is
     * active so the two gestures stay exclusive. The hit-testing button spans the whole
     * layout area but only acts inside the drawn image, so the letterbox does not
     * capture clicks.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose spatial preview is drawn and dragged.
     * @param[in] interactive [bool] true for the editor viewport: component handles, drags and the right-click
     *        "add component". false for the read-only view: only zoom, pan and the component circles.
     */
    void renderSpatialCanvas( GuiContext& ctx, EnvelopeEditorPanel& p, bool interactive = true );
    /**
     * @brief Plots the temporal envelopes of every enabled layer with drag handles.
     * Constant-temporal layers participate as a flat line at 1.0 rather than being
     * dropped. The auto range spans each non-constant component's t0 ± 4σ. Drag
     * handles exist only for the selected, unlocked component and edit its first
     * temporal component, which the editor treats as the primary one.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in,out] p [EnvelopeEditorPanel&] Panel whose temporal envelopes are plotted.
     * @param[in] interactive [bool] false for the read-only view: the drag handles are not drawn.
     */
    void renderTemporalPlot( GuiContext& ctx, EnvelopeEditorPanel& p, bool interactive = true );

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
