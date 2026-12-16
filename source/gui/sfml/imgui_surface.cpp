/**
 * @file imgui_surface.cpp
 * @brief Creation, context switching and teardown of one GUI surface.
 */

#include "gui/core/imgui_surface.hpp"

#ifdef SFML_RENDER

#include "imgui.h"
#include "imgui-SFML.h"
#include "implot.h"
#include "implot3d.h"

#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/phoenix_theme.hpp"

namespace PHOENIX::Gui {

void ImGuiSurface::create( unsigned width, unsigned height, const char* title, ColormapStore& colormaps,
                           bool docking, const char* ini_filename, bool vsync, sf::WindowHandle host,
                           bool hidden ) {
    rw.create( width, height, title, vsync, host, hidden );

    (void)ImGui::SFML::Init( rw.window );
    imgui = ImGui::GetCurrentContext();

    ImGui::GetIO().IniFilename = ini_filename;
    ImGui::GetIO().ConfigDragClickToInputText = true;
    if ( docking )
        ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    refreshAppearance();

    implot   = ImPlot::CreateContext();
    implot3d = ImPlot3D::CreateContext();
    ImPlot::SetCurrentContext( implot );
    ImPlot3D::SetCurrentContext( implot3d );
    colormaps.registerWithPlotLibs();

    alive = true;
}

void ImGuiSurface::makeCurrent() {
    if ( !alive )
        return;
    ImGui::SFML::SetCurrentWindow( rw.window );
    ImGui::SetCurrentContext( imgui );
    ImPlot::SetCurrentContext( implot );
    ImPlot3D::SetCurrentContext( implot3d );
}

void ImGuiSurface::refreshAppearance() {
    const float scale = guiAppearance().scale > 0.f ? guiAppearance().scale : 1.f;
    if ( !imgui || scale == applied_scale )
        return;
    makeCurrent();
    loadUiFont( scale );
    applyGuiTheme();
    applied_scale = scale;
}

void ImGuiSurface::destroy() {
    if ( !alive )
        return;
    makeCurrent();
    ImPlot3D::DestroyContext( implot3d );
    ImPlot::DestroyContext( implot );
    ImGui::SFML::Shutdown( rw.window );
    rw.window.close();
    imgui    = nullptr;
    implot   = nullptr;
    implot3d = nullptr;
    alive    = false;
    applied_scale = 0.f;
}

}

#endif
