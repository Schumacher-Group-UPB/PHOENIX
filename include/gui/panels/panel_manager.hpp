#pragma once

#ifdef SFML_RENDER

/**
 * @file panel_manager.hpp
 * @brief Owns all matrix viewer panels.
 */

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

/**
 * @brief Owns all matrix viewer panels: creation, per-frame texture updates
 * (GPU host-mirror → colorized pixels) and removal of closed panels.
 */
class PanelManager {
   public:
    std::vector<MatrixPanel> panels; ///< the open viewer panels.

    /**
     * @brief Create a new panel viewing the given registry entry, docked into the
     * default right-side node.
     */
    void add( GuiContext& ctx, int initial_selected = 0 );

    /**
     * @brief Create a result panel from values retained by the Run Summary.
     *
     * Used after the solver is gone: the panel owns the moved buffer, has no
     * registry row (`selected == -1`) and renders through the same result path
     * as a panel frozen at stop. Returns the new panel id, or 0 when there is
     * nothing to display.
     */
    [[nodiscard]] int addResult( GuiContext& ctx, const std::string& label,
                                 std::vector<Type::complex>&& complex_data,
                                 std::vector<Type::real>&& real_data, bool is_complex,
                                 int N_c, int N_r, double L_x, double L_y, double t );

    /**
     * @brief Restore a panel from persisted layout state. Resolves the stored matrix
     * label back to a registry index; returns false when the matrix is not
     * present in this simulation (caller should warn and skip).
     */
    [[nodiscard]] bool addFromState( GuiContext& ctx, const PanelLayoutState& state );

    /** @brief Close every panel (used when applying a loaded layout). */
    void clear();

    /** @brief Drop panels the user closed via the × button. */
    void removeClosed();

    /**
     * @brief Refresh all panel textures from the synced host data (locks the
     * display mutex). Honors per-panel freeze and download cadence.
     */
    void updateAll( GuiContext& ctx );

    /**
     * @brief Refresh only the LIVE panels that requested a one-shot redraw
     * (MatrixPanel::needs_redraw), regardless of the download cadence.
     *
     * Used when the solver is paused/absent, where updateAll() is not called:
     * a source or colorize change made at a standstill must still be shown
     * once. Frozen panels are left untouched (freeze wins).
     */
    void updateDirty( GuiContext& ctx );

    /** @brief Titles of all open panels (for tiling and the Views list). */
    [[nodiscard]] std::vector<std::string> openTitles() const;

    /**
     * @brief Re-colorize a result panel from its OWN retained host buffer. No-op
     * unless the panel is a result panel and one of its colorize controls
     * changed (p.result_dirty). Called from updateAll() and, more importantly,
     * from the panel window itself: after a stop there is no solver, so the
     * frame loop stops calling updateAll() altogether.
     */
    void refreshResultIfDirty( GuiContext& ctx, MatrixPanel& p );

    /**
     * @brief Total host memory held by the retained result buffers of all panels.
     * Closing a result panel (removeClosed) releases its share.
     */
    [[nodiscard]] std::size_t retainedResultBytes() const;

   private:
    int next_panel_id_ = 1; ///< next stable panel id to hand out.

    /** @brief Refresh one panel's texture from the synced host data. */
    void update( GuiContext& ctx, MatrixPanel& p );

    /** @brief Shared live-panel blit: lock the display mirror and colorize.
     *  @return false when the solver held the display mutex (nothing was drawn). */
    bool blitLive( GuiContext& ctx, MatrixPanel& p, const MatrixDescriptor& desc );

    /**
     * @brief Transform + colormap pipeline. Takes a plain host pointer so the live
     * path (descriptor host mirror) and the result path (retained buffer) share
     * one implementation. `append_history` is false for result re-renders,
     * which are not new time samples.
     */
    template <typename T>
    void blit( MatrixPanel& p, const T* data, std::size_t count, ColorPalette& cp,
               bool append_history );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
