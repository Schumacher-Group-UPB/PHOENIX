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
 * @brief One poppable subwindow: its ImGui id string, a menu label, the call that
 * renders it, its open flag and its tab labels.
 *
 * This is the single registration point: the table built from these entries drives
 * frame rendering, the popout menu and the Developer screenshot capture, so adding a
 * window or tab here (or via a window's own tabs()) needs no parallel list.
 */
struct WindowEntry {
    std::string                      id;    ///< exact ImGui::Begin id, e.g. "Timeline##timeline"
    std::string                      label; ///< menu label
    std::function<void( GuiContext& )> render; ///< renders this window.
    bool* open = nullptr; ///< The window's open flag, so a caller can transiently open/close it. nullptr for the always-present, non-closable windows (Control / Setup).
    std::function<std::vector<std::string>()> tabs; ///< Builds the tab labels in display order; empty for windows without tabs. Lazy because most frames never read it: only the screenshot batch does. It borrows the window and context it was built from, so it is valid only while the table's frame is. One PNG per label is captured by the screenshot action.
};

/**
 * @brief The per-frame list of poppable subwindows.
 */
using WindowTable = std::vector<WindowEntry>;

/**
 * @brief Builds the single list of poppable subwindows.
 *
 * Rebuilt every frame so the dynamic sets (matrix panels, envelope editors) stay in
 * sync. The menu bar and the modal config dialogs are deliberately absent: neither
 * is a dockable window, so neither can be popped out.
 * Entry ids must equal each window's own Begin id: they are the keys users'
 * imgui.ini dock layouts reference. Ids with a `###` suffix keep their identity while the
 * visible title before it changes, so a title can be improved without losing the layout. Windows
 * fall into three tiers — mode-exclusive (one of Control/Setup), parameters-only
 * (present in both modes, guarded internally by hasSolver()) and solver-backed
 * (dropped from the table rather than shown empty). Benchmarking is the one
 * solver-backed exception: it stays listed while it holds the stopped run's
 * timings, which outlive the solver. FFT popouts are listed only while their
 * toggle is on, and pumpAll() docks one back through findWindow()'s null check
 * when it disappears.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the mode and window state the entries bind to.
 * @param[in] include_other_mode [bool] Also list the mode-exclusive window of the other mode
 *        (Setup while running). Off for frame rendering, which submits exactly one
 *        of Control and Setup; on for the screenshot capture, which materialises
 *        both.
 * @return [WindowTable] The window entries.
 */
WindowTable buildWindowTable( GuiContext& ctx, bool include_other_mode = false );

/**
 * @brief Finds the entry carrying @p id, or null when the table has none.
 * @param[in] table [const WindowTable&] Table to search.
 * @param[in] id [const std::string&] Window id to look up.
 * @return [const WindowEntry*] The entry, or nullptr when no entry carries that id.
 */
const WindowEntry* findWindow( const WindowTable& table, const std::string& id );

}

#endif
