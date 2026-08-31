#pragma once

#ifdef SFML_RENDER

#include <functional>
#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

// One poppable subwindow: its ImGui id string, a human label for menus, and
// the call that renders it.
struct WindowEntry {
    std::string                      id;    // exact ImGui::Begin id, e.g. "Timeline##timeline"
    std::string                      label; // menu label
    std::function<void( GuiContext& )> render;
};

using WindowTable = std::vector<WindowEntry>;

// The single list of poppable subwindows, rebuilt every frame so the dynamic
// sets (matrix panels, envelope editors) stay in sync. Every entry is invoked
// exactly once per frame, on exactly one surface — the main window or the
// popout that hosts it. Windows must NOT be rendered twice: several of them do
// work before their Begin (GPU applies in the envelope editor, dt sampling in
// the control window, queued SetNextWindow* state), so a second call per frame
// would duplicate side effects.
//
// The menu bar and the modal config dialogs are deliberately absent: neither is
// a dockable window, so neither can be popped out.
WindowTable buildWindowTable( GuiContext& ctx );

// Nullptr when no entry carries that id.
const WindowEntry* findWindow( const WindowTable& table, const std::string& id );

// The `open` flag backing a dispatch-table window, so a caller can transiently
// open (or close) any window by id. Returns nullptr for windows that are always
// present and have no toggle (Control / Setup — they render in every frame their
// mode is active), and for ids that are not a live window. Flags for the dynamic
// windows (matrix panels, envelope editors, per-cut FFT popouts) are resolved by
// scanning the owning containers; their dispatch id is the window's title or the
// kymoFftWindowId() string.
bool* windowOpenFlag( GuiContext& ctx, const std::string& id );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
