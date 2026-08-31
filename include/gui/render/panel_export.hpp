#pragma once

#ifdef SFML_RENDER

#include <functional>
#include <memory>
#include <string>

#include <SFML/Graphics.hpp>

#include "gui/core/imgui_surface.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
class ColormapStore;

// Frame-to-texture renderer for WYSIWYG window capture (Developer -> Screenshot).
//
// imgui-SFML registers a separate ImGui/ImPlot/ImPlot3D context per OS window,
// which is exactly what lets a subwindow be re-rendered into an isolated
// surface. This class owns ONE such surface — a small, hidden real
// sf::RenderWindow used only as the context host — plus a reusable
// sf::RenderTexture, and renders any dispatch-table window into it by
// re-submitting that window's render lambda.
//
// Context discipline: the whole point is that a window rendered here must not
// interleave with the main surface's frame. captureWindow() therefore switches
// the ImGui/ImPlot/ImPlot3D contexts, so it may only be called at the GUI's
// post-frame boundary (no frame open on any surface), and it always restores
// the main surface afterwards.
class PanelExporter {
   public:
    PanelExporter( ImGuiSurface& main_surface, ColormapStore& colormaps );
    ~PanelExporter();

    PanelExporter( const PanelExporter& ) = delete;
    PanelExporter& operator=( const PanelExporter& ) = delete;

    // Render `render` (the dispatch-table lambda for `window_id`) into the
    // offscreen frame and return it cropped to the window's actual rect. An
    // EMPTY image (size 0) means the window was closed / not submitted and
    // produced no frame — not an error; the caller should count it as skipped
    // rather than failed.
    sf::Image captureWindow( GuiContext& ctx, const std::string& window_id,
                             const std::function<void( GuiContext& )>& render );

    // Destroy the offscreen surface. Idempotent. Must be called before the main
    // surface is destroyed (it restores the main context), i.e. from GuiApp's
    // teardown right after PopoutManager::shutdown().
    void shutdown();

    // Create the offscreen surface eagerly (e.g. once at GUI init, right after
    // the main surface) so the small hidden host window is never created —
    // and briefly shown — at the moment of a capture.
    void ensureCreated();

   private:
    void ensureSurface();
    static void hideWindow( sf::Window& w );

    ImGuiSurface&                 main_;
    ColormapStore&                colormaps_;
    std::unique_ptr<ImGuiSurface> offscreen_;
    sf::RenderTexture             target_;
};

// Save a full-window capture of the main OS window to the run's screenshots
// folder — the plot-panel fallback: ImPlot panels (kymograph, FFT) have no
// RenderTexture to copyToImage from, so the whole window is captured instead,
// exactly like the matrix panel's line-cut/3D fallback. `t` stamps the filename
// (pass the panel's result time for a frozen/result panel). Returns the written
// path, or an empty string on failure.
std::string saveWindowPng( const GuiContext& ctx, const std::string& window_kind,
                           const std::string& matrix_label, const char* kind, double t );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
