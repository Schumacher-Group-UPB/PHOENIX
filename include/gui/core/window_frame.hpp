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

#include <functional>
#include <string>
#include <vector>

#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief One tab page of a window: its ImGui label and the call that renders its body.
 *
 * Windows build their tab list through a single `tabs()` method that returns
 * these, and draw them with tabBar(). Because that same method is what
 * buildWindowTable() queries for the tab labels, every tab is automatically a
 * screenshot candidate — there is no second list to keep in sync.
 */
struct TabPage {
    std::string                      label;  ///< ImGui tab label.
    std::function<void( GuiContext& )> render; ///< renders the tab body.
};

/**
 * @brief Render a tab bar from a window's TabPage list.
 *
 * @param ctx   the shared GUI context.
 * @param id    the ImGui tab-bar id (e.g. "##dev_tabs").
 * @param pages the tab pages, in display order.
 * @param force one-shot tab to force-select this frame (e.g. a programmatic
 *              jump), or -1 for none. During an offscreen screenshot capture
 *              ctx.screenshot_force_tab overrides this so each tab can be
 *              rendered and captured in isolation.
 */
void tabBar( GuiContext& ctx, const char* id, const std::vector<TabPage>& pages, int force = -1 );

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
