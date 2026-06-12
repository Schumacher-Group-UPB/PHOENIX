#pragma once

#ifdef SFML_RENDER

#include <string>
#include <vector>
#include "misc/colormap.hpp"
#include "source/gui/sfml/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
struct MatrixDescriptor;

// Owns all matrix viewer panels: creation, per-frame texture updates
// (GPU host-mirror → colorized pixels) and removal of closed panels.
class PanelManager {
   public:
    std::vector<MatrixPanel> panels;

    // Create a new panel viewing the given registry entry, docked into the
    // default right-side node.
    void add( GuiContext& ctx, int initial_selected = 0 );

    // Drop panels the user closed via the × button.
    void removeClosed();

    // Refresh all panel textures from the synced host data (locks the
    // display mutex). Honors per-panel freeze and download cadence.
    void updateAll( GuiContext& ctx );

    // Titles of all open panels (for tiling and the Views list).
    std::vector<std::string> openTitles() const;

   private:
    int next_panel_id_ = 1;

    void update( GuiContext& ctx, MatrixPanel& p );

    template <typename T>
    void blit( MatrixPanel& p, const MatrixDescriptor& desc, ColorPalette& cp );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
