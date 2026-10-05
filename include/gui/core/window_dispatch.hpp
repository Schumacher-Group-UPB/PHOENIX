#pragma once

#ifdef SFML_RENDER

/**
 * @file window_dispatch.hpp
 * @brief The single dispatch table of poppable subwindows.
 *
 * Every entry is invoked exactly once per frame, on exactly one surface — the
 * main window or the popout that hosts it. Windows must NOT be rendered twice:
 * several of them do work before their Begin (GPU applies in the envelope
 * editor, dt sampling in the control window, queued SetNextWindow* state), so a
 * second call per frame would duplicate side effects.
 */

#include <functional>
#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief One poppable subwindow: its ImGui id string, a human label for menus,
 * the call that renders it, its open flag and its tab labels.
 *
 * This is the single registration point: the dispatch table built from these
 * entries drives frame rendering, the popout menu, AND the Developer ->
 * Screenshot capture (every entry is a screenshot candidate; every label in
 * @ref tabs is a per-tab candidate). Adding a window or tab here (or via a
 * window's own tabs()) therefore needs no parallel list anywhere else.
 */
struct WindowEntry {
    std::string                      id;    ///< exact ImGui::Begin id, e.g. "Timeline##timeline"
    std::string                      label; ///< menu label
    std::function<void( GuiContext& )> render; ///< renders this window.
    /**
     * @brief The window's open flag, so a caller can transiently open/close it.
     * nullptr for the always-present, non-closable windows (Control / Setup).
     */
    bool* open = nullptr;
    /**
     * @brief Tab labels, in display order. Empty for windows without tabs.
     * Captured one PNG per entry by the screenshot action.
     */
    std::vector<std::string> tabs;
};

/** @brief The per-frame list of poppable subwindows. */
using WindowTable = std::vector<WindowEntry>;

/**
 * @brief Build the single list of poppable subwindows.
 *
 * Rebuilt every frame so the dynamic sets (matrix panels, envelope editors)
 * stay in sync. The menu bar and the modal config dialogs are deliberately
 * absent: neither is a dockable window, so neither can be popped out.
 *
 * @param ctx                the shared GUI context.
 * @param include_other_mode also list the mode-exclusive window of the OTHER
 *                           mode (Setup while running). Off for frame rendering
 *                           (exactly one of Control/Setup is submitted), on for
 *                           the screenshot capture so it can materialise both.
 * @return the dispatch table for this frame.
 */
WindowTable buildWindowTable( GuiContext& ctx, bool include_other_mode = false );

/**
 * @brief Find a dispatch entry by id.
 * @param table the table to search.
 * @param id    the ImGui id string.
 * @return the entry, or nullptr when no entry carries that id.
 */
const WindowEntry* findWindow( const WindowTable& table, const std::string& id );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
