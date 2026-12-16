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

constexpr const char* kEditorDragPayload = "PHX_EDITOR"; ///< ImGui drag-and-drop payload type of an editor dragged by its header type chip; the data is the NUL-terminated ImGui id of the editor window. Accepted by the workbench tabs and the "+" button of the top bar.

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
 * @note The tabs are user-reorderable (ImGuiTabBarFlags_Reorderable); `force` and the screenshot override address
 *       pages by their index in @p pages, not by their displayed position.
 */
void tabBar( GuiContext& ctx, const char* id, const std::vector<TabPage>& pages, int force = -1 );

/**
 * @brief Size class of a window: its first-use size and the minimum it can be resized to.
 * Both scale with the UI scale. Every window picks one class instead of its own pixel sizes.
 */
enum class WindowSize {
    Small,  ///< Narrow tool window: 440 x 600, min 340 x 240.
    Medium, ///< Single-purpose window: 720 x 520, min 480 x 320.
    Large,  ///< Plot-heavy window: 900 x 700, min 640 x 420.
};

/**
 * @brief One action button of the editor header, drawn between the data slot and the settings gear, or listed in the
 * "More" menu when the header is too narrow.
 */
struct HeaderAction {
    std::string           id;               ///< ImGui id of the button (unique within the header).
    const char*           icon = nullptr;   ///< Icon from the Icon:: table.
    std::string           label;            ///< Optional text after the icon; empty makes a square icon button.
    std::string           tooltip;          ///< Hover text, "Name: explanation" for an action without a label: the "More" menu shows the part before the colon. Empty falls back to the id.
    bool                  active = false;   ///< Draw as toggled on.
    std::function<void()> on_click;         ///< Called on the frame the button is clicked.
    bool                  disabled = false; ///< Draw greyed and ignore clicks.
};

/**
 * @brief What an editor window contributes to the uniform editor header and its settings sidebar.
 *
 * Set with setEditorChrome() just before beginWindow(); the callbacks run inside beginWindow() (data) and
 * endWindow() (sidebar), so they may capture the caller's locals by reference.
 */
struct EditorChrome {
    std::vector<std::function<void()>> data; ///< Items of the data slot (data selector, view switch), drawn right of the type chip, or wrapped into rows below it when the header is too narrow; may be empty.
    std::vector<HeaderAction> actions; ///< Header actions drawn left of the settings gear (Save, Export, Add ...).
    std::function<void()> sidebar; ///< Draws the body of the settings sidebar (kit sections); empty shows a placeholder.
    bool sidebar_default_open = false; ///< Whether the sidebar is open before the user toggles the gear.
};

/**
 * @brief Registers the header content of the next beginWindow() call; ignored when that window is not an editor.
 * @param[in] chrome [EditorChrome] Data selector and sidebar of the editor.
 */
void setEditorChrome( EditorChrome chrome );

/**
 * @brief Draws an action button of the innermost open editor window: it appears in the editor header, left of the
 * settings gear, and the call returns true on the frame it was clicked.
 * The header is drawn before the body, so the button shows up one frame after the first call and goes away one
 * frame after the call stops; a click is delivered to the call of the same frame. Inside a ScopedDisabled block
 * the button is drawn disabled. Outside an editor window it falls back to an in-body toolbarButton().
 * @param[in] id [const char*] Id of the action, unique within the window.
 * @param[in] icon [const char*] Icon from the Icon:: table.
 * @param[in] label [const char*] Text after the icon; empty (or nullptr) makes a square icon button.
 * @param[in] tooltip [const char*] Hover text, or nullptr.
 * @param[in] active [bool] Draw as toggled on.
 * @return [bool] true when the button was clicked this frame.
 */
bool headerAction( const char* id, const char* icon, const char* label, const char* tooltip = nullptr, bool active = false );

/**
 * @brief Whether the innermost open window is an editor with the uniform header, so its settings go to the sidebar.
 * @return [bool] true between beginWindow() and endWindow() of an editor window.
 */
bool editorSidebarActive();

/**
 * @brief Adds a section to the settings sidebar of the innermost open editor window.
 * The body runs inside endWindow(), so it may capture the caller's state by reference but not its locals.
 * @param[in] id [const std::string&] Stable section id (unique within the editor).
 * @param[in] icon [const char*] Icon from the Icon:: table, or nullptr.
 * @param[in] title [const std::string&] Section title.
 * @param[in] body [std::function<void()>] Draws the section content.
 */
void addSidebarSection( const std::string& id, const char* icon, const std::string& title, std::function<void()> body );

/**
 * @brief Draws a pop-out icon button (or the dock-back button when the window is hosted in a pop-out) at the cursor.
 * For windows that draw their own header row instead of using the editor header.
 * @param[in,out] ctx [GuiContext&] GUI context whose pop-out manager receives the request.
 * @param[in] title_id [const char*] ImGui id of the window.
 */
void headerPopoutButton( GuiContext& ctx, const char* title_id );

/**
 * @brief Starts a subwindow and adds the pop-out affordance where it applies.
 * Editor windows (see editorTypeOf()) additionally get the uniform editor header: type chip with the
 * type switcher, the data selector slot, the settings gear, pop-out and close. The gear opens a settings
 * sidebar at the right of the window (320 design px, resizable); endWindow() draws it. A docked editor is
 * a rounded card with no ImGui tab bar of its own (the bar appears only while several editors share a dock
 * node), and its free header area drags and undocks it.
 * On a popout host the window fills the OS window and p_open is ignored: the OS
 * close button is the close, and it docks back instead of hiding the window.
 * Windows nested inside a popout never get a pop-out button, so a popout cannot
 * spawn another one.
 * @param[in,out] ctx [GuiContext&] GUI context; supplies the popout state.
 * @param[in] title_id [const char*] Window title, doubling as the ImGui window id and popout id.
 * @param[in,out] p_open [bool*] Optional open flag, as in ImGui::Begin.
 * @param[in] flags [ImGuiWindowFlags] ImGui window flags.
 * @param[in] size [WindowSize] Size class: sets the first-use size and the minimum size, unless the
 *        window is a popout host, which always fills its OS window.
 * @return [bool] Whether the window is visible; endWindow() must be called either way.
 */
bool beginWindow( GuiContext& ctx, const char* title_id, bool* p_open, ImGuiWindowFlags flags = 0,
                  WindowSize size = WindowSize::Medium );

/**
 * @brief Closes the frame opened by beginWindow(), adding the dock-back button when hosted.
 */
void endWindow();

}

#endif
