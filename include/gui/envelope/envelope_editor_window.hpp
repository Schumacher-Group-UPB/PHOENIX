#pragma once

#ifdef SFML_RENDER

#include <vector>
#include "gui/envelope/envelope_edit_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// Owns all Envelope Editor panels. Each panel edits one target matrix:
// spatial components with per-component temporal/noise settings, a live
// CPU preview, apply-to-GPU and a revision history.
//
// Implementation is split across three files:
//   envelope_editor_window.cu - window frame + left column (target, list,
//                               component editor, apply, revisions)
//   envelope_preview.cu       - right column (spatial drag canvas, temporal plot)
//   envelope_apply.cpp         - preview rebuild + apply-to-matrix
class EnvelopeEditorManager {
   public:
    std::vector<EnvelopeEditorPanel> panels;

    // Open a new editor panel docked into the default node.
    void add( GuiContext& ctx );

    // Drop panels the user closed via the × button.
    void removeClosed();

    // Render one panel. Public because the window dispatch table addresses
    // panels individually (each can be popped out into its own OS window).
    void renderPanel( GuiContext& ctx, EnvelopeEditorPanel& p );

   private:
    int next_id_ = 1;

    void renderLeftColumn( GuiContext& ctx, EnvelopeEditorPanel& p );
    void renderComponentEditor( GuiContext& ctx, EnvelopeEditorPanel& p );

    // Load revision `idx`'s components into the panel and rebuild the preview
    // (shared by the "Preview" and "Restore (Apply)" revision buttons).
    void applyRevision( EnvelopeEditorPanel& p, int idx );

    // envelope_preview.cu
    void renderPreviewColumn( GuiContext& ctx, EnvelopeEditorPanel& p );
    void renderSpatialCanvas( GuiContext& ctx, EnvelopeEditorPanel& p );
    void renderTemporalPlot( GuiContext& ctx, EnvelopeEditorPanel& p );

    // envelope_apply.cpp
    void rebuildPreview( GuiContext& ctx, EnvelopeEditorPanel& p );
    void applyToMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision = true );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
