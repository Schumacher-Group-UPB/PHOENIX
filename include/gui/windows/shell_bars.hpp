#pragma once

/**
 * @file shell_bars.hpp
 * @brief The shell chrome around the dock area: slim top bar, left icon rail and bottom status bar.
 */
#ifdef SFML_RENDER

#include <optional>

#include <SFML/Graphics/Texture.hpp>

#include "gui/core/bar_fit.hpp"
#include "gui/core/window_dispatch.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief The three viewport side bars of the shell.
 *
 * The top bar holds the banner logo, the File / Window / Help menus, the workbench tabs, the run state and
 * the Launch / Pause / Stop transport. The rail (56 px) switches the Properties tab. The status bar (32 px)
 * shows run state, time, step cost, ETA, the idle grid summary and the last notification. All three are
 * submitted before the dockspace host so the dock area is laid out inside their remainder.
 */
class ShellBars {
   public:
    /**
     * @brief Draws top bar, status bar and rail as viewport side bars and executes the commands the user issues in them.
     * Every item of the former Run, View, Analysis, Data, Project and Help menus is reachable from the File and
     * Window menus; window entries bind to each window's open flag, so the checkmark is the window state. Layout work
     * is recorded on the context as a pending request and applied at the frame boundary, against the workspace root.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @param[in] table [const WindowTable&] Windows offered by the "Pop out" submenu.
     */
    void render( GuiContext& ctx, const WindowTable& table );

   private:
    /**
     * @brief Draws the top bar.
     * The tabs are centred while there is room; a bar that is too narrow drops parts in the order of fitTopBar().
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in] table [const WindowTable&] Windows offered by the "Pop out" submenu.
     */
    void topBar( GuiContext& ctx, const WindowTable& table );

    /**
     * @brief Draws the File, Window and Help menu buttons and their popups.
     * @param[in,out] ctx [GuiContext&] GUI context.
     * @param[in] table [const WindowTable&] Windows offered by the "Pop out" submenu.
     */
    void menus( GuiContext& ctx, const WindowTable& table );

    /**
     * @brief Draws the workbench tabs, the add button and the per-tab context menu.
     * Every tab and the add button accept an editor dragged by its header type chip (kEditorDragPayload) and raise
     * WorkbenchSet::requestMoveEditor() for it: into that workbench, or into a new one for the add button.
     * With TabsFit::List only the active tab is drawn, and a click on it lists all workbenches.
     * @param[in,out] ctx [GuiContext&] GUI context whose workbench set receives the requests.
     * @param[in] x0 [float] Left edge of the tabs in window coordinates.
     * @param[in] fit [TabsFit] How the tabs are drawn.
     */
    void workbenchTabs( GuiContext& ctx, float x0, TabsFit fit );

    /**
     * @brief Draws the run-state readout and the Launch / Pause / Stop buttons.
     * @param[in,out] ctx [GuiContext&] GUI context receiving the launch, pause and stop requests.
     * @param[in] x0 [float] Left edge of the block in window coordinates.
     * @param[in] fit [const TopBarFit&] Whether the run state and the button labels are shown.
     */
    void transport( GuiContext& ctx, float x0, const TopBarFit& fit );

    /**
     * @brief Draws the left icon rail.
     * @param[in,out] ctx [GuiContext&] GUI context; the clicked tab is shown in the Properties window.
     */
    void rail( GuiContext& ctx );

    /**
     * @brief Draws the bottom status bar.
     * @param[in,out] ctx [GuiContext&] GUI context supplying run state and notifications.
     */
    void statusBar( GuiContext& ctx );

    std::optional<sf::Texture> banner_;       ///< The banner logo, decoded on first use.
    int                        rename_index_ = -1; ///< Workbench being renamed, or -1.
    char                       rename_buf_[64] = {}; ///< Edit buffer of the rename popup.
};

}

#endif
