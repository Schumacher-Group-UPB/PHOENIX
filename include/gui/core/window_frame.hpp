#pragma once

#ifdef SFML_RENDER

#include "imgui.h"

namespace PHOENIX::Gui {

struct GuiContext;

// Drop-in replacement for ImGui::Begin/End used by every PHOENIX subwindow.
// Same contract as ImGui's: endWindow() must be called whether or not
// beginWindow() returned true.
//
// On the main surface it adds a "pop out" button to the window's title bar
// (or to its dock tab bar when the window is docked). On a popped-out surface
// the hosted window is expanded to fill the OS window and gets a "dock back"
// button instead.
//
// Windows must not call ImGui::Begin directly any more — the only exceptions
// are the dockspace host and the notification toasts, neither of which is a
// dockable subwindow.
bool beginWindow( GuiContext& ctx, const char* title_id, bool* p_open, ImGuiWindowFlags flags = 0 );
void endWindow();

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
