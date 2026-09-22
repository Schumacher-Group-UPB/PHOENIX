#pragma once

#ifdef SFML_RENDER

/**
 * @file window_frame.hpp
 * @brief Drop-in replacement for ImGui::Begin/End used by every PHOENIX
 *        subwindow.
 *
 * Same contract as ImGui's: endWindow() must be called whether or not
 * beginWindow() returned true.
 *
 * On the main surface it adds a "pop out" button to the window's title bar (or
 * to its dock tab bar when the window is docked). On a popped-out surface the
 * hosted window is expanded to fill the OS window and gets a "dock back" button
 * instead.
 *
 * Windows must not call ImGui::Begin directly — the only exceptions are the
 * dockspace host and the notification toasts, neither of which is a dockable
 * subwindow.
 */

#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief Begin a subwindow frame with the pop-out/dock-back affordance.
 * @param ctx      the shared GUI context.
 * @param title_id the window's ImGui id string.
 * @param p_open   optional open flag, as in ImGui::Begin.
 * @param flags    ImGui window flags.
 * @return whether the window is visible; endWindow() must be called either way.
 */
bool beginWindow( GuiContext& ctx, const char* title_id, bool* p_open, ImGuiWindowFlags flags = 0 );

/** @brief End a frame opened with beginWindow(). Must be called unconditionally. */
void endWindow();

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
