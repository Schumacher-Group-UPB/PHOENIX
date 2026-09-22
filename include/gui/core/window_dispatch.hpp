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
 * @brief One poppable subwindow: its ImGui id string, a human label for menus, and the
 * call that renders it.
 */
struct WindowEntry {
    std::string                      id;    ///< exact ImGui::Begin id, e.g. "Timeline##timeline"
    std::string                      label; ///< menu label
    std::function<void( GuiContext& )> render; ///< renders this window.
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
 * @param ctx the shared GUI context.
 * @return the dispatch table for this frame.
 */
WindowTable buildWindowTable( GuiContext& ctx );

/**
 * @brief Find a dispatch entry by id.
 * @param table the table to search.
 * @param id    the ImGui id string.
 * @return the entry, or nullptr when no entry carries that id.
 */
const WindowEntry* findWindow( const WindowTable& table, const std::string& id );

/**
 * @brief The `open` flag backing a dispatch-table window, so a caller can
 *        transiently open (or close) any window by id.
 *
 * Flags for the dynamic windows (matrix panels, envelope editors, per-cut FFT
 * popouts) are resolved by scanning the owning containers; their dispatch id is
 * the window's title or the kymoFftWindowId() string.
 *
 * @param ctx the shared GUI context.
 * @param id  the window id.
 * @return the open flag, or nullptr for windows that are always present and have
 *         no toggle (Control / Setup) and for ids that are not a live window.
 */
bool* windowOpenFlag( GuiContext& ctx, const std::string& id );

/**
 * @brief The full set of window ids the app can show as a poppable subwindow.
 *
 * The current mode's dispatch table, PLUS the mode-exclusive window of the
 * other mode (Setup when running, so a screenshot can capture both Control and
 * Setup), PLUS the conditional FFT-popout ids (Time Evolution FFT + each
 * tracked cut's k-space/f-space popouts), de-duplicated. Used by the Developer
 * -> Screenshot "Capture all" action so it can materialise every real window;
 * the returned ids may need their mode or open flag set transiently when
 * captured.
 *
 * @param ctx the shared GUI context.
 * @return the de-duplicated id list.
 */
std::vector<std::string> collectPoppableWindowIds( GuiContext& ctx );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
