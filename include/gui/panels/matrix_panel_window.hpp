#pragma once

#ifdef SFML_RENDER

/**
 * @file matrix_panel_window.hpp
 * @brief Matrix viewer window rendering: frame, toolbar and view modes.
 *
 * The frame + toolbar live in matrix_panel_window.cpp; the three view modes are
 * each in their own file.
 */

#include "imgui.h"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/** @brief Window frame, toolbar rows and view-mode dispatch. */
void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p );

/**
 * @brief Toolbar + view-mode dispatch WITHOUT the OS-window frame. Called directly by
 * the history viewer to embed a full 2D/1D/3D matrix plot with scales and
 * colorbars inside a tab instead of opening its own window.
 */
void renderMatrixPanelBody( GuiContext& ctx, MatrixPanel& p );

/**
 * @brief 2D colormap image with zoom/pan, hover readout, right-click tracking and
 * overlays (matrix_panel_image2d.cpp).
 */
void renderMatrixPanelImage2D( GuiContext& ctx, MatrixPanel& p, ImVec2 avail );

/**
 * @brief 1D line-cut view with axis/index selection and cut tracking
 * (matrix_panel_linecut.cpp).
 */
void renderMatrixPanelLineCut( GuiContext& ctx, MatrixPanel& p, ImVec2 avail );

/** @brief 3D surface view via ImPlot3D (matrix_panel_surface3d.cpp). */
void renderMatrixPanelSurface3D( GuiContext& ctx, MatrixPanel& p );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
