#pragma once

#ifdef SFML_RENDER

/**
 * @file panel_export.hpp
 * @brief Frame-to-texture renderer for WYSIWYG window capture.
 */

#include <functional>
#include <memory>
#include <string>
#include <unordered_map>

#include <SFML/Graphics.hpp>

#include "gui/core/imgui_surface.hpp"

namespace PHOENIX::Gui {

struct GuiContext;
class ColormapStore;

/**
 * @brief One offscreen window capture and the measurements taken while producing it.
 */
struct CaptureResult {
    sf::Image    image;                  ///< The window's rect; size 0 when the window produced no frame.
    sf::Vector2f size    = { 0.f, 0.f }; ///< Final window size in pixels.
    sf::Vector2f content = { 0.f, 0.f }; ///< Content extent ImGui measured, for judging how much the window had to grow.
    sf::Vector2f overflow = { 0.f, 0.f }; ///< Remaining ImGuiWindow::ScrollMax: how far content still extends past the window's rect.
    bool         truncated = false;      ///< True when the window still scrolls after growing, so part of its content is outside the image: it hit the canvas limit, or its content tracks the window size (a plot filling the available height) so growing does not help.
};

/**
 * @brief Frame-to-texture renderer for WYSIWYG window capture.
 *
 * imgui-SFML registers a separate ImGui, ImPlot and ImPlot3D context per OS window,
 * which is what lets a subwindow be re-rendered into an isolated surface. This owns
 * one such surface — a hidden real sf::RenderWindow used only as the context host,
 * created on the first capture — plus a reusable sf::RenderTexture, and renders a
 * dispatch-table window into it by re-submitting that window's render lambda.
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
     * offscreen frame, grown to fit its content, and returns it cropped to the window's rect.
     *
     * An empty image (size 0) means the window was closed or not submitted and
     * produced no frame; that is not an error, so the caller counts it as skipped.
     * The canvas is sf::Texture::getMaximumSize() capped at 4096 and is recreated only when that
     * size changes. A window is first rendered at the size it took on its first capture
     * (remembered per window id, so a tab never inherits the previous tab's growth) with its scroll
     * reset and its position forced to the canvas origin (a window's own first-use position would otherwise win), then drawn until its size and content size are unchanged for two frames, at least
     * three and at most twelve: tab selection, plot fitting and available-region sizing each need a
     * frame to propagate. The hidden capture surface is created on the first call (see ensureSurface()) and brought up to the current UI scale on every call (ImGuiSurface::refreshAppearance()), so a capture always matches the main window. While it still scrolls it is enlarged by ImGuiWindow::ScrollMax and settled
     * again, up to three rounds, never beyond the canvas. The mouse is parked off-canvas so no hover
     * state is drawn. The RenderTexture is resized while the offscreen context is current, otherwise
     * it belongs to the main context and the draw never lands in it. imgui-SFML draws into the FBO
     * directly, so display() is what resolves it into the texture copyToImage() reads. Every exit
     * path restores the main surface.
     * @param[in,out] ctx [GuiContext&] GUI context rendered against.
     * @param[in] window_id [const std::string&] Dispatch-table id of the window, used to find its rect.
     * @param[in] render [const std::function<void( GuiContext& )>&] Draws the window's content for one frame.
     * @return [CaptureResult] The capture cropped to the window's rect with its measurements; an empty image when no frame was produced.
     */
    CaptureResult captureWindow( GuiContext& ctx, const std::string& window_id,
                                 const std::function<void( GuiContext& )>& render );

    /**
     * @brief Destroys the offscreen surface and, on Windows, its native host window; idempotent.
     *
     * Must be called before the main surface is destroyed, since it restores the main
     * context: from GuiApp's teardown right after PopoutManager::shutdown().
     * The main context is restored before the offscreen surface shuts down, so the latter cannot
     * leave a dangling current context behind.
     */
    void shutdown();

    /**
     * @brief Keep the main window out of sight for a hidden screenshot run.
     * On Windows it is hidden (ShowWindow SW_HIDE). Elsewhere it is parked far off-screen rather than
     * unmapped, so it stays mapped and its back buffer stays readable for the whole-window PNG fallback.
     * @param[in,out] w [sf::Window&] Main window.
     */
    static void hideWindow( sf::Window& w );

   private:
    /**
     * @brief Creates the hidden capture surface once, on the first capture.
     * Runs inside captureWindow(), i.e. at the frame boundary where no ImGui frame is open on any
     * surface, so creating a GL context and an ImGui-SFML context here cannot disturb a frame in
     * progress; captureWindow() restores the main surface afterwards. On Windows the surface adopts
     * a native child of a never-shown top-level window, so it never appears; elsewhere SFML creates
     * it and it is hidden with sf::Window::setVisible(false) right after creation, before the
     * contexts are set up and before any event is pumped. Exception-safe: the surface is only kept once
     * create() returned; if it throws, the main surface is made current again, the host window is
     * destroyed and the exception propagates, so the next capture retries from scratch.
     */
    void ensureSurface();

    /**
     * @brief Destroys the Windows host window (its never-shown parent and with it the child) and clears host_; no-op elsewhere or when none exists.
     */
    void destroyHost();
    ImGuiSurface&                 main_;      ///< main surface, restored after every capture.
    ColormapStore&                colormaps_; ///< palette store registered into the offscreen contexts.
    std::unique_ptr<ImGuiSurface> offscreen_; ///< hidden host surface, or null until the first capture.
    sf::WindowHandle              host_{};    ///< Windows: the native child window adopted by offscreen_; shutdown() destroys its never-shown parent and with it the child. Null elsewhere.
    sf::RenderTexture             target_;    ///< reusable offscreen render target.
    std::unordered_map<std::string, sf::Vector2f> baseline_; ///< Size each window id took on its first captured frame, restored before every later capture of that id.
};

/**
 * @brief Reads the main window's current back buffer into an image.
 * Only meaningful between ImGui::SFML::Render() and display(): before that the buffer holds
 * the clear colour, after it the content is undefined on some drivers.
 * @param[in] window [const sf::RenderWindow&] Window to read.
 * @return [sf::Image] The window's pixels; size 0 when the window has no area.
 */
sf::Image grabWindowImage( const sf::RenderWindow& window );

/**
 * @brief Queues a full-window capture of the main OS window for the run's screenshots
 * folder, as the plot-panel fallback.
 *
 * ImPlot panels (kymograph, FFT) have no RenderTexture to copyToImage from, so the
 * whole window is captured instead, exactly like the matrix panel's line-cut and 3D
 * fallback. The call comes from inside a window's render, when the back buffer is still
 * empty, so the path is only reserved here: GuiApp writes it after ImGui::SFML::Render()
 * and before display(), when the frame is complete.
 * @param[in,out] ctx [GuiContext&] GUI context supplying the pending list and the output paths.
 * @param[in] window_kind [const std::string&] Window family used in the file name, for example "matrix" or "kymograph".
 * @param[in] matrix_label [const std::string&] Matrix or series label used in the file name.
 * @param[in] kind [const char*] Capture kind used in the file name, for example "heatmap".
 * @param[in] t [double] Stamps the filename; pass the panel's result time for a frozen panel.
 * @return [std::string] The path the PNG will be written to at the end of the frame.
 */
std::string saveWindowPng( GuiContext& ctx, const std::string& window_kind,
                           const std::string& matrix_label, const char* kind, double t );

}

#endif
