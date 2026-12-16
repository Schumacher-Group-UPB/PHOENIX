#pragma once

#ifdef SFML_RENDER

/**
 * @file panel_manager.hpp
 * @brief Owns all matrix viewer panels.
 */

#include <cstddef>
#include <limits>
#include <string>
#include <vector>
#include "misc/colormap.hpp"
#include "gui/render/pixel_blit.hpp"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Zones {
class PatchHierarchy;
}

namespace PHOENIX::Gui {

struct GuiContext;
struct MatrixDescriptor;
struct PanelLayoutState;

/**
 * @brief A result panel queued by queueResult(), created by flushResults() at the frame boundary.
 */
struct ResultPanelRequest {
    int                        panel_id;     ///< Id reserved for the panel when it was queued.
    std::string                label;        ///< Label of the matrix the data came from.
    std::vector<Type::complex> complex_data; ///< Retained complex samples; used when @ref is_complex.
    std::vector<Type::real>    real_data;    ///< Retained real samples; used when not @ref is_complex.
    bool                       is_complex;   ///< true when the data is in @ref complex_data.
    int                        N_c;          ///< Grid width in cells.
    int                        N_r;          ///< Grid height in cells.
    double                     L_x;          ///< Physical width of the grid.
    double                     L_y;          ///< Physical height of the grid.
    double                     t;            ///< Simulation time the data was captured at.
};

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
     * The 3D subsample is derived from the grid so the initial surface is about 100×100, and
     * needs_redraw is set because the per-tick gate would otherwise leave a fresh panel black
     * until the next published frame.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registries and the default dock node.
     * @param[in] initial_selected [int] Index of the matrix registry entry the panel views.
     */
    void add( GuiContext& ctx, int initial_selected = 0 );

    /**
     * @brief Create a result panel from values retained by the Run Summary.
     *
     * Used after the solver is gone: the panel owns the moved buffer, has no
     * registry row (`selected == -1`) and renders through the same result path as a
     * panel frozen at stop.
     * selected stays -1 because no registry row belongs to the panel; the first render paints it
     * through refreshResultIfDirty(), as there is no live updateAll() path without a solver.
     * Grows `panels`, so it must run at the frame boundary; windows use queueResult() instead.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the dock node and registries.
     * @param[in] panel_id [int] Stable id of the new panel, reserved by queueResult().
     * @param[in] label [const std::string&] Label of the matrix the data came from.
     * @param[in] complex_data [std::vector<Type::complex>&&] Retained complex samples, moved into the panel; used when @p is_complex.
     * @param[in] real_data [std::vector<Type::real>&&] Retained real samples, moved into the panel; used when not @p is_complex.
     * @param[in] is_complex [bool] True when the data is in @p complex_data, false when in @p real_data.
     * @param[in] N_c [int] Grid width in cells.
     * @param[in] N_r [int] Grid height in cells.
     * @param[in] L_x [double] Physical width of the grid.
     * @param[in] L_y [double] Physical height of the grid.
     * @param[in] t [double] Simulation time the data was captured at.
     * @return [int] The new panel id (@p panel_id), or 0 when there is nothing to display.
     */
    [[nodiscard]] int addResult( GuiContext& ctx, int panel_id, const std::string& label,
                                 std::vector<Type::complex>&& complex_data,
                                 std::vector<Type::real>&& real_data, bool is_complex,
                                 int N_c, int N_r, double L_x, double L_y, double t );

    /**
     * @brief Queues a result panel; safe to call from inside a window's render.
     * Reserves the panel id and keeps the data until flushResults() creates the panel, so `panels` does not grow
     * while a window holds references into it. Takes the same data as addResult(), moved only when a panel is queued.
     * @param[in] label [const std::string&] Label of the matrix the data came from.
     * @param[in,out] complex_data [std::vector<Type::complex>&] Retained complex samples; moved from when queued.
     * @param[in,out] real_data [std::vector<Type::real>&] Retained real samples; moved from when queued.
     * @param[in] is_complex [bool] True when the data is in @p complex_data.
     * @param[in] N_c [int] Grid width in cells.
     * @param[in] N_r [int] Grid height in cells.
     * @param[in] L_x [double] Physical width of the grid.
     * @param[in] L_y [double] Physical height of the grid.
     * @param[in] t [double] Simulation time the data was captured at.
     * @return [int] The reserved panel id, or 0 when there is nothing to display (nothing is queued).
     */
    [[nodiscard]] int queueResult( const std::string& label, std::vector<Type::complex>& complex_data,
                                   std::vector<Type::real>& real_data, bool is_complex,
                                   int N_c, int N_r, double L_x, double L_y, double t );

    /**
     * @brief Creates the panels of all queued results via addResult(). Call once per frame before the window table is built.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the dock node and registries.
     */
    void flushResults( GuiContext& ctx );

    /**
     * @brief Restore a panel from persisted layout state.
     *
     * Resolves the stored matrix label back to a registry index.
     * The layout state carries its own stride, so it is applied before the texture is sized. A zero
     * saved_dock_id lets the restored imgui.ini re-dock the window by its ID.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the registries.
     * @param[in] state [const PanelLayoutState&] Persisted panel state to restore.
     * @return [bool] false when the matrix is absent from this simulation, in which case
     *         the caller should warn and skip.
     */
    [[nodiscard]] bool addFromState( GuiContext& ctx, const PanelLayoutState& state );

    /**
     * @brief Close every panel (used when applying a loaded layout).
     */
    void clear();

    /**
     * @brief Drop panels the user closed via the × button.
     */
    void removeClosed();

    /**
     * @brief Refresh all panel textures from the synced host data (locks the
     * display mutex). Honors per-panel freeze and download cadence. A panel that
     * was not drawn last frame (collapsed, or a hidden dock tab) is skipped and
     * marked for redraw, so it refreshes the moment it is shown again.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control and registries.
     */
    void updateAll( GuiContext& ctx );

    /**
     * @brief Refresh only the live panels that requested a one-shot redraw, ignoring
     * the download cadence.
     *
     * Used while the solver is paused or absent, where updateAll() is not called: a
     * source or colorize change made at a standstill must still be shown once.
     * Frozen and invisible panels are left untouched.
     * No cadence gate applies: a deliberate source or colorize change must be shown exactly once.
     * A redraw the display mutex refused stays pending, so the next frame retries.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control and registries.
     */
    void updateDirty( GuiContext& ctx );

    /**
     * @brief Makes the visible titles unique by numbering later duplicates, "psi_plus (2)".
     * Only the visible part changes; the `###view_<id>` suffix is the panel's stable identity, so
     * dock placement and saved layouts are unaffected. Idempotent: a panel already numbered keeps
     * its name while that name stays unique.
     */
    void disambiguateTitles();

    /**
     * @brief Titles of all open panels (for tiling and the Views list).
     * @return [std::vector<std::string>] Titles of the open panels.
     */
    [[nodiscard]] std::vector<std::string> openTitles() const;

    /**
     * @brief Re-colorize a result panel from its own retained host buffer.
     *
     * No-op unless the panel is a result panel and a colorize control changed
     * (`p.result_dirty`). Called from updateAll() and, more importantly, from the
     * panel window itself: after a stop there is no solver, so the frame loop stops
     * calling updateAll() altogether.
     * The retained buffer, not the live grid, defines the geometry: after a relaunch at a different
     * grid the image may still be sized for the previous run, so it is re-initialised from the
     * captured N_c/N_r. No display lock is taken, since no solver thread can write this copy.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the colormaps.
     * @param[in,out] p [MatrixPanel&] Result panel to refresh.
     */
    void refreshResultIfDirty( GuiContext& ctx, MatrixPanel& p );

    /**
     * @brief Total host memory held by the retained result buffers of all panels.
     * @return [std::size_t] Total of MatrixPanel::retainedBytes() over all panels.
     */
    [[nodiscard]] std::size_t retainedResultBytes() const;

    /**
     * @brief Whether any panel needs the refined levels' atlases copied to the host with the next display refresh.
     * True for a live, unfrozen, visible 2D panel with "Fine levels" on and no FFT shift. GuiApp publishes it every frame as
     * SolverThreadState::level_display_wanted, so a run without such a panel never pays the device-to-host copy.
     * @return [bool] true when a panel will draw the levels.
     */
    [[nodiscard]] bool wantsLevelData() const;

   private:
    int next_panel_id_ = 1; ///< next stable panel id to hand out.
    std::vector<ResultPanelRequest> pending_results_; ///< Result panels queued by queueResult(), created by flushResults().

    /**
     * @brief Refreshes one panel when the published frame changed or a redraw was requested.
     * The mirror serial gates the rebuild: without that gate a 4096² panel re-colorized 16.7M pixels
     * and re-uploaded 200 MB of vertices every frame. A result panel has no registry row and no
     * solver, so it re-renders from the buffer it retained at stop. download_every decimates
     * published frames rather than rendered ones, so the serial and the counter stay in step and a
     * skipped frame is not reconsidered. A busy display mutex leaves needs_redraw set for the next
     * frame.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control and registries.
     * @param[in,out] p [MatrixPanel&] Panel to refresh.
     */
    void update( GuiContext& ctx, MatrixPanel& p );

    /**
     * @brief Shared live-panel blit: lock the display mirror and colorize.
     * getDisplayData() rather than getHostPtr(): the GUI must not trigger a device read from its own
     * thread, and a multi-group envelope matrix must be shown as the sum over its groups, not as
     * group 0 alone. The lock is taken non-blocking so a publishing solver never freezes the GUI, and is held only while the host data is copied into the panel's scratch buffer; the colourising runs after it is released.
     * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control and colormaps.
     * @param[in,out] p [MatrixPanel&] Panel to blit into.
     * @param[in] desc [const MatrixDescriptor&] Descriptor of the matrix whose host mirror is read.
     * @return [bool] false when the display mutex was busy or the descriptor holds no buffer.
     * @note With zones and "Fine levels" on, the level atlases of the same matrix are copied under the same lock; their block cores widen the
     * auto colour range and are colorized onto that shared scale (colorizeLevels()); levels whose copy is not of the mirror refresh the base was read from are left out. Without zones nothing extra is read or allocated.
     */
    bool blitLive( GuiContext& ctx, MatrixPanel& p, const MatrixDescriptor& desc );

    /**
     * @brief Colorizes the copied level atlases of @p p into its level textures on the colour scale the base used.
     * @param[in,out] p [MatrixPanel&] Panel whose `scratch_levels` hold one atlas per level; `level_images` are (re)built.
     * @param[in,out] cp [ColorPalette&] Palette of the panel.
     * @param[in] hierarchy [const Zones::PatchHierarchy&] Atlas sizes of the levels.
     * @param[in] range [const BlitRange&] Range the base blit applied (display-transformed).
     */
    void colorizeLevels( MatrixPanel& p, ColorPalette& cp, const Zones::PatchHierarchy& hierarchy, const BlitRange& range );

    template <typename T>
    /**
     * @brief Blits @p data into @p p's texture, appending a history sample when asked.
     *
     * Takes a plain host pointer so the live path (descriptor host mirror) and the
     * result path (retained buffer) share one implementation. `append_history` is
     * false for result re-renders, which are not new time samples.
     * A result re-render is the same instant in a new display mode, not a new time sample, so it
     * leaves the run's history series untouched and publishes its range through
     * result_range_valid instead.
     * @tparam T Sample element type, complex or real.
     * @param[in,out] p [MatrixPanel&] Panel whose texture and history are updated.
     * @param[in] data [const T*] Host samples, row-major.
     * @param[in] count [std::size_t] Number of elements in @p data.
     * @param[in,out] cp [ColorPalette&] Palette used to colorize the samples.
     * @param[in] append_history [bool] True to append a history sample, false for result re-renders.
     * @param[in] extra_raw_min [double] Raw component minimum of data drawn on top (refined level cores); infinity (with @p extra_raw_max -infinity) for none.
     * @param[in] extra_raw_max [double] Raw component maximum of data drawn on top.
     * @return [BlitRange] The range the blit applied; `.valid` is false when nothing was drawn.
     */
    BlitRange blit( MatrixPanel& p, const T* data, std::size_t count, ColorPalette& cp,
                    bool append_history,
                    double extra_raw_min = std::numeric_limits<double>::infinity(),
                    double extra_raw_max = -std::numeric_limits<double>::infinity() );
};

}

#endif
