/**
 * @file panel_export.cpp
 * @brief Offscreen frame-to-texture capture of a window, and the whole-window PNG fallback.
 */

#include "gui/render/panel_export.hpp"

#ifdef SFML_RENDER

#include <algorithm>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui-SFML.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/render_window.hpp"
#include "gui/widgets/plot_controls.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace PHOENIX::Gui {

namespace {

constexpr sf::Color kGuestBackground( 13, 13, 20 ); ///< The main window's clear colour, reused so a capture sits on the same background rather than on stale texture data.

constexpr unsigned kCanvasW = 2200; ///< Fixed offscreen canvas size. ImGui clamps every window to the display size, so a window can never exceed the canvas and the crop in captureWindow() always succeeds; the window is pinned to (0,0) so the empty margin falls away.
constexpr unsigned kCanvasH = 1600; ///< Fixed offscreen canvas height in pixels; see kCanvasW.

}

PanelExporter::PanelExporter( ImGuiSurface& main_surface, ColormapStore& colormaps )
    : main_( main_surface ), colormaps_( colormaps ) {}

PanelExporter::~PanelExporter() {
    shutdown();
}

void PanelExporter::shutdown() {
    if ( !offscreen_ )
        return;
    main_.makeCurrent();
    offscreen_->destroy();
    offscreen_.reset();
}

void PanelExporter::hideWindow( sf::Window& w ) {
#ifdef _WIN32
    if ( const auto handle = w.getNativeHandle() )
        ::ShowWindow( static_cast<HWND>( handle ), SW_HIDE );
#else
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
    offscreen_->create( 800, 600, "PHOENIX (capture)", colormaps_, false, nullptr, false );
    hideWindow( offscreen_->rw.window );
}

sf::Image PanelExporter::captureWindow( GuiContext& ctx, const std::string& window_id,
                                        const std::function<void( GuiContext& )>& render ) {
    ensureSurface();
    auto& off = *offscreen_;
    off.makeCurrent();

    if ( !target_.resize( { kCanvasW, kCanvasH } ) ) {
        main_.makeCurrent();
        return {};
    }

    try {
        const auto drawFrame = [&]() {
            ImGui::SFML::Update( sf::Vector2i( 0, 0 ),
                                  sf::Vector2f( (float)kCanvasW, (float)kCanvasH ),
                                  sf::seconds( 1.f / 60.f ) );
            ImGui::SetNextWindowPos( { 0.f, 0.f }, ImGuiCond_Always );
            render( ctx );

            target_.clear( kGuestBackground );
            ImGui::SFML::Render( target_ );
            target_.display();
        };

        if ( ctx.screenshot_force_tab >= 0 )
            drawFrame();

        drawFrame();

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
    }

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

}

#endif
