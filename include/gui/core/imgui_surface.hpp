#pragma once

#ifdef SFML_RENDER

/**
 * @file imgui_surface.hpp
 * @brief One render surface = one OS window plus its per-context UI state.
 */

#include "gui/core/render_window.hpp"

struct ImGuiContext;
struct ImPlotContext;
struct ImPlot3DContext;

namespace PHOENIX::Gui {

class ColormapStore;

/**
 * @brief One render surface = one OS window + the full set of per-context UI state
 * that belongs to it (ImGui, ImPlot, ImPlot3D, font atlas, style, colormaps).
 *
 * ImGui-SFML gives every sf::RenderWindow passed to Init() its own ImGuiContext
 * (imgui-SFML.cpp: the s_windowContexts vector + SetCurrentWindow), which is
 * what lets a subwindow be "popped out" into a real OS window. All three
 * library contexts are globals that must be switched TOGETHER — makeCurrent()
 * is the only place in the codebase that does so. Never call
 * ImGui::SetCurrentContext / ImPlot::SetCurrentContext directly.
 */
struct ImGuiSurface {
    RenderWindow     rw;                 ///< the surface's OS window and clock.
    ImGuiContext*    imgui    = nullptr; ///< this surface's ImGui context.
    ImPlotContext*   implot   = nullptr; ///< this surface's ImPlot context.
    ImPlot3DContext* implot3d = nullptr; ///< this surface's ImPlot3D context.
    bool             alive    = false;   ///< whether create() succeeded.

    /**
     * @brief Create this surface's OS window and the ImGui/ImPlot/ImPlot3D contexts
     * bound to it.
     * @param width        window width in pixels.
     * @param height       window height in pixels.
     * @param title        window title.
     * @param colormaps    store re-registered into this surface's plot contexts.
     * @param docking      enable ImGui docking for this surface.
     * @param ini_filename ini file to persist to, or nullptr for popouts (a
     *                     popout hosts a single fullscreen window, so there is
     *                     nothing to persist).
     * @param vsync        enable vertical sync (else a framerate limit).
     */
    void create( unsigned width, unsigned height, const char* title, ColormapStore& colormaps,
                 bool docking, const char* ini_filename, bool vsync = true );

    /** @brief Make this surface's ImGui/ImPlot/ImPlot3D contexts current, together. */
    void makeCurrent();

    /**
     * @brief Tears down this surface's contexts only. Never use the no-argument
     * ImGui::SFML::Shutdown(): it destroys every registered context, including
     * the popouts that are still alive.
     */
    void destroy();
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
