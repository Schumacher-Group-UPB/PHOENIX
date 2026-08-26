#pragma once

#ifdef SFML_RENDER

#include "gui/core/render_window.hpp"

struct ImGuiContext;
struct ImPlotContext;
struct ImPlot3DContext;

namespace PHOENIX::Gui {

class ColormapStore;

// One render surface = one OS window + the full set of per-context UI state
// that belongs to it (ImGui, ImPlot, ImPlot3D, font atlas, style, colormaps).
//
// ImGui-SFML gives every sf::RenderWindow passed to Init() its own ImGuiContext
// (imgui-SFML.cpp: the s_windowContexts vector + SetCurrentWindow), which is
// what lets a subwindow be "popped out" into a real OS window. All three
// library contexts are globals that must be switched TOGETHER — makeCurrent()
// is the only place in the codebase that does so. Never call
// ImGui::SetCurrentContext / ImPlot::SetCurrentContext directly.
struct ImGuiSurface {
    RenderWindow     rw;
    ImGuiContext*    imgui    = nullptr;
    ImPlotContext*   implot   = nullptr;
    ImPlot3DContext* implot3d = nullptr;
    bool             alive    = false;

    // ini_filename: "imgui.ini" for the main window, nullptr for popouts (a
    // popout hosts a single fullscreen window, so there is nothing to persist).
    void create( unsigned width, unsigned height, const char* title, ColormapStore& colormaps,
                 bool docking, const char* ini_filename, bool vsync = true );

    void makeCurrent();

    // Tears down this surface's contexts only. Never use the no-argument
    // ImGui::SFML::Shutdown(): it destroys every registered context, including
    // the popouts that are still alive.
    void destroy();
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
