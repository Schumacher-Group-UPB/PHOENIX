#pragma once

#ifdef SFML_RENDER

#include "imgui.h"
#include "gui/windows/history_viewer_window.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "History Matrix" panel: the container for the merged history feature (subplan
// 06). Its two tabs are the former History Matrix window (Record: enable,
// region, subsample, cadence) and the former History Viewer window (Browse: the
// frame browser). The ImGui window id stays exactly "History Matrix##histmat" —
// renaming it would break users' imgui.ini dock layouts; the tabs make the
// content obvious.
class HistoryMatrixWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    void renderRecordTab( GuiContext& ctx );

    HistoryViewerWindow viewer_; // Browse tab body (owns its own index/load state)

    // Tab selection. active_tab_ (0 = Record, 1 = Browse) mirrors the selected
    // tab; request_browse_ is a one-shot flag from the Record tab's
    // "Browse recorded frames" button, driving ImGuiTabItemFlags_SetSelected
    // (the vendored imgui has no public SetTabItemSelected).
    int  active_tab_ = 0;
    bool request_browse_ = false;

    // Animation phase for the ImSpinner active-history indicator; advanced each
    // frame while drawing so the thickness wave travels (see ControlWindow).
    float spinner_nextdot_ = 0.f;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
