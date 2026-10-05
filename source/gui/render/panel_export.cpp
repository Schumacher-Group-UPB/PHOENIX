#include "gui/render/panel_export.hpp"

#ifdef SFML_RENDER

#include <algorithm>

#include "imgui.h"
#include "imgui_internal.h" // ImGuiWindow (FindWindowByName->Size)
#include "imgui-SFML.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/render_window.hpp"
#include "gui/widgets/plot_controls.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace PHOENIX::Gui {

namespace {

// The main window's clear colour. The offscreen capture reuses it so a captured
// window sits on the same background rather than on stale texture data.
constexpr sf::Color kGuestBackground( 13, 13, 20 );

// Generous fixed canvas. ImGui clamps every window to the display size, so a
// window can never exceed the canvas and the crop in captureWindow() always
// succeeds. The window is forced to (0,0) and cropped, so the empty margin
// falls away.
constexpr unsigned kCanvasW = 2200;
constexpr unsigned kCanvasH = 1600;

} // namespace

PanelExporter::PanelExporter( ImGuiSurface& main_surface, ColormapStore& colormaps )
    : main_( main_surface ), colormaps_( colormaps ) {}

PanelExporter::~PanelExporter() {
    shutdown();
}

void PanelExporter::shutdown() {
    if ( !offscreen_ )
        return;
    // Restore the main context before the offscreen surface's own shutdown can
    // leave it dangling. Safe to run once; the unique_ptr reset makes any later
    // call a no-op.
    main_.makeCurrent();
    offscreen_->destroy();
    offscreen_.reset();
}

void PanelExporter::hideWindow( sf::Window& w ) {
#ifdef _WIN32
    // getNativeHandle() is already the HWND on Windows; hide so the host window
    // never appears on screen or the taskbar.
    if ( const auto handle = w.getNativeHandle() )
        ::ShowWindow( static_cast<HWND>( handle ), SW_HIDE );
#else
    // No portable "hidden" OS window; park it far off-screen.
    w.setPosition( { -32000, -32000 } );
#endif
}

void PanelExporter::ensureCreated() {
    ensureSurface();
}

void PanelExporter::ensureSurface() {
    if ( offscreen_ )
        return;
    offscreen_            = std::make_unique<ImGuiSurface>();
    offscreen_->create( 800, 600, "PHOENIX (capture)", colormaps_, /*docking=*/false,
                        /*ini_filename=*/nullptr, /*vsync=*/false );
    hideWindow( offscreen_->rw.window );
}

sf::Image PanelExporter::captureWindow( GuiContext& ctx, const std::string& window_id,
                                        const std::function<void( GuiContext& )>& render ) {
    ensureSurface();
    auto& off = *offscreen_;
    off.makeCurrent();

    // The RenderTexture must be (re)bound while the OFFSCREEN context is
    // current — otherwise it is created against the main context and the
    // subsequent draw never lands in it.
    if ( !target_.resize( { kCanvasW, kCanvasH } ) ) {
        main_.makeCurrent();
        return {};
    }

    try {
        // A normal ImGui frame, driven on the offscreen context and finished into
        // the RenderTexture rather than the (hidden) OS window. This is the
        // frame-to-texture path: the SFML window is only the context host.
        const auto drawFrame = [&]() {
            ImGui::SFML::Update( sf::Vector2i( 0, 0 ),
                                  sf::Vector2f( (float)kCanvasW, (float)kCanvasH ),
                                  sf::seconds( 1.f / 60.f ) );
            ImGui::SetNextWindowPos( { 0.f, 0.f }, ImGuiCond_Always );
            render( ctx );

            target_.clear( kGuestBackground );
            ImGui::SFML::Render( target_ );
            // imgui-SFML draws into the FBO directly; display() is what resolves
            // the FBO into the texture that copyToImage() reads. Without it the
            // capture is nothing but the clear colour.
            target_.display();
        };

        // ImGuiTabItemFlags_SetSelected (published by tabBar() for the forced
        // tab) only takes effect on the NEXT frame: TabBarQueueFocus sets
        // NextSelectedTabId, which BeginTabBar consumes at the start of the
        // following frame. So prime one discarded frame before the captured one,
        // otherwise every per-tab PNG shows the previously-queued tab.
        if ( ctx.screenshot_force_tab >= 0 )
            drawFrame();

        drawFrame();

        // Crop the canvas to the window's actual rect (its position was pinned to
        // the origin above, so the sub-rect is simply the window's size). A window
        // that is closed / not submitted exists nowhere in the context -> empty
        // image, counted as skipped by the caller.
        const ImGuiWindow* window = ImGui::FindWindowByName( window_id.c_str() );
        if ( window && window->Size.x > 0.f && window->Size.y > 0.f ) {
            const unsigned w = std::min( (unsigned)window->Size.x, kCanvasW );
            const unsigned h = std::min( (unsigned)window->Size.y, kCanvasH );
            const sf::Image full = target_.getTexture().copyToImage();
            sf::Image       result( sf::Vector2u( std::max( 1u, w ), std::max( 1u, h ) ),
                                    sf::Color::Black );
            (void)result.copy( full, sf::Vector2u( 0, 0 ),
                               sf::IntRect( sf::Vector2i( 0, 0 ), sf::Vector2i( (int)w, (int)h ) ) );
            main_.makeCurrent();
            return result;
        }
    } catch ( ... ) {
        // Fall through: main is restored below.
    }

    // Every path out must leave the main surface current for the next frame.
    main_.makeCurrent();
    return {};
}

std::string saveWindowPng( const GuiContext& ctx, const std::string& window_kind,
                           const std::string& matrix_label, const char* kind, double t ) {
    const auto& sys = ctx.system();
    const std::string path = uniqueExportPath(
        exportDir( sys, ExportKind::Screenshot ),
        exportFileName( window_kind, matrix_label, t, kind, "png" ) );

    const auto  winSize = ctx.window.window.getSize();
    sf::Texture capTex;
    (void)capTex.resize( { winSize.x, winSize.y } );
    capTex.update( ctx.window.window );
    sf::Image img = capTex.copyToImage();
    return img.saveToFile( path ) ? path : std::string();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
