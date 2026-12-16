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
 * @brief One render surface = one OS window plus the per-context UI state it owns:
 * ImGui, ImPlot, ImPlot3D, font atlas, style and colormaps.
 *
 * imgui-SFML gives every sf::RenderWindow passed to Init() its own ImGuiContext,
 * which is what lets a subwindow be popped out into a real OS window.
 * @warning All three library contexts are globals and must be switched together:
 * makeCurrent() is the only place that does so. Never call
 * ImGui::SetCurrentContext or ImPlot::SetCurrentContext directly.
 */
struct ImGuiSurface {
    RenderWindow     rw;                 ///< the surface's OS window and clock.
    ImGuiContext*    imgui    = nullptr; ///< this surface's ImGui context.
    ImPlotContext*   implot   = nullptr; ///< this surface's ImPlot context.
    ImPlot3DContext* implot3d = nullptr; ///< this surface's ImPlot3D context.
    bool             alive    = false;   ///< whether create() succeeded.
    float            applied_scale = 0.f; ///< UI scale the font atlas and style were last built at; 0 before create().

    /**
     * @brief Creates this surface's OS window and the ImGui, ImPlot and ImPlot3D
     * contexts bound to it.
     * ImGui::SFML::Init() creates a fresh ImGuiContext for the window and makes it current.
     * CreateContext() only makes a plot context current when none is set, so the ImPlot and ImPlot3D
     * contexts are switched in explicitly before the colormaps are registered: otherwise a popout
     * created while the main contexts are current registers the palettes into the main context again.
     * Fonts and style are built by refreshAppearance(), so a surface created at any time starts at the
     * current UI scale.
     * @param[in] width [unsigned] Window client width in pixels.
     * @param[in] height [unsigned] Window client height in pixels.
     * @param[in] title [const char*] Window title.
     * @param[in,out] colormaps [ColormapStore&] Store re-registered into this surface's plot contexts.
     * @param[in] docking [bool] Enables ImGui docking and viewport flags on this surface.
     * @param[in] ini_filename [const char*] Ini file to persist to, or nullptr for popouts: a popout
     *        hosts one fullscreen window, so there is nothing to persist.
     * @param[in] vsync [bool] Enable vertical sync; otherwise a framerate limit.
     * @param[in] host [sf::WindowHandle] Existing native window to adopt instead of creating one (see
     *        RenderWindow::create()), or a null handle.
     * @param[in] hidden [bool] Hide the OS window right after it is created, before the contexts are set up.
     */
    void create( unsigned width, unsigned height, const char* title, ColormapStore& colormaps,
                 bool docking, const char* ini_filename, bool vsync = true, sf::WindowHandle host = {},
                 bool hidden = false );

    /**
     * @brief Make this surface's ImGui/ImPlot/ImPlot3D contexts current, together.
     */
    void makeCurrent();

    /**
     * @brief Brings fonts and style up to the current GuiAppearance scale.
     * When guiAppearance().scale differs from @ref applied_scale, makes this surface current (inside create()
     * its fresh context already is), rebuilds its
     * font atlas at the new scale (loadUiFont(), which re-uploads the texture) and reapplies the theme
     * (applyGuiTheme()); otherwise does nothing. The caller restores whichever surface it needs current.
     * @note Must run outside a frame of this surface: GuiApp calls it at the frame boundary for the main
     * surface, PopoutManager::pumpAll() before each popout frame and PanelExporter before each capture.
     */
    void refreshAppearance();

    /**
     * @brief Tears down this surface's contexts only. Never use the no-argument
     * ImGui::SFML::Shutdown(): it destroys every registered context, including
     * the popouts that are still alive.
     * The no-argument ImGui::SFML::Shutdown() would destroy every registered context, including
     * popouts that are still alive, so only this surface is torn down.
     */
    void destroy();
};

}

#endif
