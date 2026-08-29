#pragma once

#ifdef SFML_RENDER

#include "imgui.h"
#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// Matrix viewer window rendering: frame + toolbar in matrix_panel_window.cpp,
// the three view modes in their own files.

// Window frame, toolbar rows and view-mode dispatch.
void renderMatrixPanelWindow( GuiContext& ctx, MatrixPanel& p );

// 2D colormap image with zoom/pan, hover readout, right-click tracking and
// overlays (matrix_panel_image2d.cpp).
void renderMatrixPanelImage2D( GuiContext& ctx, MatrixPanel& p, ImVec2 avail );

// 1D line-cut view with axis/index selection and cut tracking
// (matrix_panel_linecut.cpp).
void renderMatrixPanelLineCut( GuiContext& ctx, MatrixPanel& p, ImVec2 avail );

// 3D surface view via ImPlot3D (matrix_panel_surface3d.cpp).
void renderMatrixPanelSurface3D( GuiContext& ctx, MatrixPanel& p );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
