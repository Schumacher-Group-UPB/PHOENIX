#pragma once

#ifdef SFML_RENDER

/**
 * @file matrix_panel_window.hpp
 * @brief Matrix viewer window rendering: frame, toolbar and view modes.
 */

#include "imgui.h"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Draws one matrix panel window: its frame and the shared toolbar and view body.
 * The last real dock node is kept, because a window rendered outside the main dockspace (popped out
 * into its own OS window) reports node 0, which would otherwise erase where it must return to.
 * @param[in,out] ctx [GuiContext&] GUI context.
 * @param[in,out] p [MatrixPanel&] Panel to draw.
 */
void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p );

constexpr const char* kMatrixPlaceholderWindowId = "Matrix###view_none"; ///< ImGui window id of the placeholder Matrix editor; the `###view_` prefix makes it an editor of type Matrix.

/**
 * @brief Draws the stand-in Matrix editor shown while no matrix view exists (no run yet): the editor frame with an empty state whose action launches the configured run.
 * @param[in,out] ctx [GuiContext&] GUI context.
 */
void renderMatrixPlaceholderWindow( GuiContext& ctx );

/**
 * @brief Toolbar and view-mode dispatch with no OS-window frame.
 *
 * The history viewer calls this to embed a full 2D, 1D or 3D matrix plot with scales
 * and colorbars inside a tab instead of opening its own window.
 * The body is separate from the frame so the history viewer can embed the same plot inside a tab.
 * A result panel answers the complex/has-data questions from what it captured, never from the
 * registry: its row is detached and a later run may not even have that matrix. The 2D PNG export
 * flips the texture rows, since the texture is drawn V-flipped for physical +y up and the file
 * would otherwise be mirrored vertically.
 * @param[in,out] ctx [GuiContext&] GUI context.
 * @param[in,out] p [MatrixPanel&] Panel to draw.
 */
void renderMatrixPanelBody( GuiContext& ctx, MatrixPanel& p );

/**
 * @brief 2D colormap image with zoom/pan, hover readout, right-click tracking and
 * overlays.
 * The texture uploads with data row 0 first (row 0 = physical y = -L/2) and the quad is
 * drawn V-flipped, so +y points up; every screen-to-row mapping goes through
 * rowToScreenV()/screenVToRow(). The history region's end indices are exclusive. Live host
 * pixels are read under lockDisplay(), because the solver thread writes them under the
 * display mutex. The point popup is pushed under the panel id so per-panel "##pt_menu"
 * popups cannot collide.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control, tracked series and registries.
 * @param[in,out] p [MatrixPanel&] Panel whose matrix image is drawn.
 * @param[in] avail [ImVec2] Content region available to the image, in pixels; the image fills it (top-aligned,
 *        aspect kept with Square pixels) minus the margins of the axis labels and the colour bar with its labels.
 * @note A docked or restored window can report a zero-width content region for one frame;
 * ImGui asserts on a zero-size InvisibleButton, so the panel returns before drawing.
 */
void renderMatrixPanelImage2D( GuiContext& ctx, MatrixPanel& p, ImVec2 avail );

/**
 * @brief Draws the line-cut panel: axis and index controls, the cut plot and its minimap.
 * A result panel samples the buffer it retained at stop on the grid that buffer was captured
 * with; a live panel reads the host mirror under lockDisplay() and skips the frame rather than
 * freezing the GUI while the solver publishes. Freezing pins the sampled data, not the cut
 * selection: the cache key includes slice_index, so moving the slider while frozen takes one
 * fresh sample at the new position. A manual y-range is applied with ImPlotCond_Always so it
 * wins over AutoFit; the computed range is only the initial fit. The minimap passes the full
 * extent as its viewport, so it is a plain thumbnail of the whole matrix.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control and registries.
 * @param[in,out] p [MatrixPanel&] Panel whose line cut is drawn.
 * @param[in] avail [ImVec2] Content region available to the plot, in pixels.
 */
void renderMatrixPanelLineCut( GuiContext& ctx, MatrixPanel& p, ImVec2 avail );

/**
 * @brief Samples the panel's matrix on a subsampled grid and plots it as an ImPlot3D surface.
 * A result panel reads the buffer it owns and the extent captured with it; a live panel reads
 * the registry's host mirror under lockDisplay() and skips the frame rather than freezing the
 * GUI while the solver publishes. PlotSurface wants flat xs/ys/zs arrays of x_count*y_count
 * entries, so both coordinate grids are built in full rather than from 1D axes. Freezing pins
 * the data, not the geometry: the cache key covers everything that changes the surface's shape
 * or colour, so xs/ys are recomputed every frame. The view reset snaps the camera through the
 * internal plot state because ImPlot3D has no programmatic reset, then clears RangeCond and
 * RotationCond so the user can rotate and zoom again; the request lasts one frame.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the solver control and registries.
 * @param[in,out] p [MatrixPanel&] Panel whose surface is plotted.
 */
void renderMatrixPanelSurface3D( GuiContext& ctx, MatrixPanel& p );

}

#endif
