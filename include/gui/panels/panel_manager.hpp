#pragma once

#ifdef SFML_RENDER

#include <cstddef>
#include <string>
#include <vector>
#include "misc/colormap.hpp"
#include "gui/render/pixel_blit.hpp"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
struct MatrixDescriptor;
struct PanelLayoutState;

// Owns all matrix viewer panels: creation, per-frame texture updates
// (GPU host-mirror → colorized pixels) and removal of closed panels.
class PanelManager {
   public:
    std::vector<MatrixPanel> panels;

    // Create a new panel viewing the given registry entry, docked into the
    // default right-side node.
    void add( GuiContext& ctx, int initial_selected = 0 );

    // Restore a panel from persisted layout state. Resolves the stored matrix
    // label back to a registry index; returns false when the matrix is not
    // present in this simulation (caller should warn and skip).
    [[nodiscard]] bool addFromState( GuiContext& ctx, const PanelLayoutState& state );

    // Close every panel (used when applying a loaded layout).
    void clear();

    // Drop panels the user closed via the × button.
    void removeClosed();

    // Refresh all panel textures from the synced host data (locks the
    // display mutex). Honors per-panel freeze and download cadence.
    void updateAll( GuiContext& ctx );

    // Titles of all open panels (for tiling and the Views list).
    [[nodiscard]] std::vector<std::string> openTitles() const;

    // Re-colorize a result panel from its OWN retained host buffer. No-op
    // unless the panel is a result panel and one of its colorize controls
    // changed (p.result_dirty). Called from updateAll() and, more importantly,
    // from the panel window itself: after a stop there is no solver, so the
    // frame loop stops calling updateAll() altogether.
    void refreshResultIfDirty( GuiContext& ctx, MatrixPanel& p );

    // Total host memory held by the retained result buffers of all panels.
    // Closing a result panel (removeClosed) releases its share.
    [[nodiscard]] std::size_t retainedResultBytes() const;

   private:
    int next_panel_id_ = 1;

    void update( GuiContext& ctx, MatrixPanel& p );

    // Transform + colormap pipeline. Takes a plain host pointer so the live
    // path (descriptor host mirror) and the result path (retained buffer) share
    // one implementation. `append_history` is false for result re-renders,
    // which are not new time samples.
    template <typename T>
    void blit( MatrixPanel& p, const T* data, std::size_t count, ColorPalette& cp,
               bool append_history );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
