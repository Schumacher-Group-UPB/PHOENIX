#pragma once

#ifdef SFML_RENDER

/**
 * @file panel_export.hpp
 * @brief Frame-to-texture renderer for WYSIWYG window capture.
 */

#include <functional>
#include <memory>
#include <string>

#include <SFML/Graphics.hpp>

#include "gui/core/imgui_surface.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
class ColormapStore;

/**
 * @brief Frame-to-texture renderer for WYSIWYG window capture.
 *
 * imgui-SFML registers a separate ImGui, ImPlot and ImPlot3D context per OS window,
 * which is what lets a subwindow be re-rendered into an isolated surface. This owns
 * one such surface — a small hidden real sf::RenderWindow used only as the context
 * host — plus a reusable sf::RenderTexture, and renders a dispatch-table window into
 * it by re-submitting that window's render lambda.
 * A window rendered here must not interleave with the main surface's frame, so
 * captureWindow() switches the ImGui, ImPlot and ImPlot3D contexts and may only be
 * called at the GUI's post-frame boundary, where no frame is open on any surface. It
 * always restores the main surface afterwards.
 */
class PanelExporter {
   public:
    /**
     * @brief Construct over the main surface and the palette store.
     * @param[in,out] main_surface [ImGuiSurface&] Main surface, made current again after every capture.
     * @param[in,out] colormaps [ColormapStore&] Palette store registered into the offscreen surface.
     */
    PanelExporter( ImGuiSurface& main_surface, ColormapStore& colormaps );
    /**
     * @brief Destroy the exporter, releasing the offscreen surface.
     */
    ~PanelExporter();

    /**
     * @brief Non-copyable: owns unique surface and texture resources.
     */
    PanelExporter( const PanelExporter& ) = delete;
    /**
     * @brief Non-copyable: owns unique surface and texture resources.
     */
    PanelExporter& operator=( const PanelExporter& ) = delete;

    /**
     * @brief Renders @p render — the dispatch-table lambda for @p window_id — into the
     * offscreen frame and returns it cropped to the window's actual rect.
     *
     * An empty image (size 0) means the window was closed or not submitted and
     * produced no frame; that is not an error, so the caller counts it as skipped.
     * The RenderTexture is resized while the offscreen context is current, otherwise it belongs to
     * the main context and the draw never lands in it. imgui-SFML draws into the FBO directly, so
     * display() is what resolves it into the texture copyToImage() reads. ImGuiTabItemFlags_SetSelected
     * only takes effect on the next frame (TabBarQueueFocus sets NextSelectedTabId), so one discarded
     * frame is primed before the captured one. Every exit path restores the main surface.
     * @param[in,out] ctx [GuiContext&] GUI context rendered against.
     * @param[in] window_id [const std::string&] Dispatch-table id of the window, used to find its rect.
     * @param[in] render [const std::function<void( GuiContext& )>&] Draws the window's content for one frame.
     * @return [sf::Image] The capture cropped to the window's rect; empty when it produced no frame.
     */
    sf::Image captureWindow( GuiContext& ctx, const std::string& window_id,
                             const std::function<void( GuiContext& )>& render );

    /**
     * @brief Destroys the offscreen surface; idempotent.
     *
     * Must be called before the main surface is destroyed, since it restores the main
     * context: from GuiApp's teardown right after PopoutManager::shutdown().
     * The main context is restored before the offscreen surface shuts down, so the latter cannot
     * leave a dangling current context behind.
     */
    void shutdown();

    /**
     * @brief Creates the offscreen surface eagerly, e.g. once at GUI init.
     *
     * Keeps the small hidden host window from being created, and briefly shown, at
     * the moment of a capture.
     */
    void ensureCreated();

   private:
    /**
     * @brief Creates the hidden capture surface once, with its OS window hidden.
     */
    void ensureSurface();
    /**
     * @brief Hide a native SFML window (no portable SFML API for this).
     * On Windows getNativeHandle() is already the HWND, so hiding it keeps the host window off the
     * screen and the taskbar; elsewhere there is no portable hidden window and it is parked far
     * off-screen instead.
     * @param[in,out] w [sf::Window&] Native window to hide.
     */
    static void hideWindow( sf::Window& w );

    ImGuiSurface&                 main_;      ///< main surface, restored after every capture.
    ColormapStore&                colormaps_; ///< palette store registered into the offscreen contexts.
    std::unique_ptr<ImGuiSurface> offscreen_; ///< hidden host surface, or null until ensureCreated().
    sf::RenderTexture             target_;    ///< reusable offscreen render target.
};

/**
 * @brief Saves a full-window capture of the main OS window to the run's screenshots
 * folder, as the plot-panel fallback.
 *
 * ImPlot panels (kymograph, FFT) have no RenderTexture to copyToImage from, so the
 * whole window is captured instead, exactly like the matrix panel's line-cut and 3D
 * fallback.
 * @param[in] ctx [const GuiContext&] GUI context supplying the main window and the output paths.
 * @param[in] window_kind [const std::string&] Window family used in the file name, for example "matrix" or "kymograph".
 * @param[in] matrix_label [const std::string&] Matrix or series label used in the file name.
 * @param[in] kind [const char*] Capture kind used in the file name, for example "heatmap".
 * @param[in] t [double] Stamps the filename; pass the panel's result time for a frozen panel.
 * @return [std::string] The written path, or an empty string on failure.
 */
std::string saveWindowPng( const GuiContext& ctx, const std::string& window_kind,
                           const std::string& matrix_label, const char* kind, double t );

}

#endif
