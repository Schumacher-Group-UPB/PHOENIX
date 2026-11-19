#pragma once

#ifdef SFML_RENDER

/**
 * @file window_frame.hpp
 * @brief Drop-in replacement for ImGui::Begin/End used by every PHOENIX subwindow.
 *
 * Same contract as ImGui's: endWindow() must be called whether or not beginWindow()
 * returned true. On the main surface a "pop out" button is added to the title bar or
 * dock tab bar; on a popped-out surface the hosted window fills the OS window and
 * gets a "dock back" button instead.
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
 * Windows return their tab list from a single `tabs()` method and draw it with
 * tabBar(). That same method is what buildWindowTable() queries for the labels, so
 * every tab is automatically a screenshot candidate.
 */
struct TabPage {
    std::string                      label;  ///< ImGui tab label.
    std::function<void( GuiContext& )> render; ///< renders the tab body.
};

/**
 * @brief Renders a window's tab pages, forcing one selectable tab per frame.
 * During an offscreen screenshot capture the forced tab comes from
 * ctx.screenshot_force_tab and overrides any programmatic jump, so each tab can
 * be rendered and captured in isolation.
 * @param[in,out] ctx [GuiContext&] GUI context; supplies the screenshot tab override and popout state.
 * @param[in] id [const char*] ImGui id of the tab bar.
 * @param[in] pages [const std::vector<TabPage>&] Tab pages to draw, in order.
 * @param[in] force [int] One-shot tab to force-select this frame, e.g. a programmatic jump,
 *        or -1 for none. During an offscreen screenshot capture
 *        ctx.screenshot_force_tab overrides it so each tab is captured in
 *        isolation.
 */
void tabBar( GuiContext& ctx, const char* id, const std::vector<TabPage>& pages, int force = -1 );

/**
 * @brief Starts a subwindow and adds the pop-out affordance where it applies.
 * On a popout host the window fills the OS window and p_open is ignored: the OS
 * close button is the close, and it docks back instead of hiding the window.
 * Windows nested inside a popout never get a pop-out button, so a popout cannot
 * spawn another one.
 * @param[in,out] ctx [GuiContext&] GUI context; supplies the popout state.
 * @param[in] title_id [const char*] Window title, doubling as the ImGui window id and popout id.
 * @param[in,out] p_open [bool*] Optional open flag, as in ImGui::Begin.
 * @param[in] flags [ImGuiWindowFlags] ImGui window flags.
 * @return [bool] Whether the window is visible; endWindow() must be called either way.
 */
bool beginWindow( GuiContext& ctx, const char* title_id, bool* p_open, ImGuiWindowFlags flags = 0 );

/**
 * @brief Closes the frame opened by beginWindow(), adding the dock-back button when hosted.
 */
void endWindow();

}

#endif
