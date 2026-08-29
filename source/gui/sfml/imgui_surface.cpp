#include "gui/core/imgui_surface.hpp"

#ifdef SFML_RENDER

#include "imgui.h"
#include "imgui-SFML.h"
#include "implot.h"
#include "implot3d.h"

#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_fonts.hpp"
#include "gui/core/imgui_spectrum.h"

namespace PHOENIX::Gui {

void ImGuiSurface::create( unsigned width, unsigned height, const char* title, ColormapStore& colormaps,
                           bool docking, const char* ini_filename, bool vsync ) {
    rw.create( width, height, title, vsync );

    // Init() creates a fresh ImGuiContext for this window and makes it current.
    (void)ImGui::SFML::Init( rw.window );
    imgui = ImGui::GetCurrentContext();

    ImGui::GetIO().IniFilename = ini_filename;
    // DragXxx widgets (see dragOrEdit* in plot_controls.hpp) turn a plain
    // click-release into a text input; double-click-to-type is native. Set for
    // every per-surface context so the envelope editor and the shared plot
    // controls behave the same on popouts.
    ImGui::GetIO().ConfigDragClickToInputText = true;
    if ( docking )
        ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_DockingEnable;

    loadUiFont();
    ImGui::Spectrum::StyleColorsSpectrum( true );

    implot   = ImPlot::CreateContext();
    implot3d = ImPlot3D::CreateContext();
    // CreateContext() only makes the new context current when none is set, so
    // a popout surface created while the main contexts are current would leave
    // them current — and registerWithPlotLibs() below would then register the
    // palettes into the MAIN context a second time ("colormap name has already
    // been used!") and corrupt ColormapStore::implot_base_. Switch first so
    // every surface registers into its own contexts.
    ImPlot::SetCurrentContext( implot );
    ImPlot3D::SetCurrentContext( implot3d );
    // Colormap ids are per-plot-context, so every surface registers its own.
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
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
