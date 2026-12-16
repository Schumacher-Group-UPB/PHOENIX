/**
 * @file panel_export.cpp
 * @brief Offscreen frame-to-texture capture of a window, and the whole-window PNG fallback.
 */

#include "gui/render/panel_export.hpp"

#ifdef SFML_RENDER

#include <algorithm>
#include <cmath>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui-SFML.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/render_window.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "misc/print.hpp"

#ifdef _WIN32
#include <windows.h>
#endif

namespace PHOENIX::Gui {

namespace {

constexpr unsigned kMaxCanvas      = 4096; ///< Upper bound of the square offscreen canvas side in pixels, further limited by the GPU's texture size. The window is pinned to (0,0), so the empty margin falls away in the crop.
constexpr int      kMinSettleFrames = 3;   ///< Frames drawn before a window may count as settled: a tab switch and available-region sizing each need one to propagate.
constexpr int      kMaxSettleFrames = 12;  ///< Frame cap of one settle pass, so a window that never converges still terminates.
constexpr int      kMaxBusyFrames   = 600; ///< Frames (10 ms each) one settle pass waits for a window that reports asynchronous data pending, so a stuck load cannot hang the capture.
constexpr int      kMaxGrowRounds   = 3;   ///< Enlarge-and-settle rounds applied to a window that still scrolls.
constexpr float    kScrollTolerance = 16.f; ///< Overflow in pixels below which a window counts as fitting.

/**
 * @brief Whether a window still scrolls, i.e. a visible part of its content is outside its rect.
 * Windows holding an item sized to the available height keep a constant overflow of about ten
 * pixels (bottom padding and spacing) however far they grow, and nothing visible is lost, so
 * only more than kScrollTolerance counts.
 * @param[in] w [const ImGuiWindow&] Window to test.
 * @return [bool] True when ScrollMax exceeds the tolerance on either axis.
 */
bool scrolls( const ImGuiWindow& w ) {
    return w.ScrollMax.x > kScrollTolerance || w.ScrollMax.y > kScrollTolerance;
}

constexpr float    kOffCanvas       = -1000.f; ///< Mouse position that keeps every item un-hovered.

#ifdef _WIN32
/**
 * @brief Creates the never-shown native window that hosts the capture surface's GL and ImGui contexts.
 * SFML shows every window it creates or adopts (WS_VISIBLE, then ShowWindow), so a window of its own
 * flashes on screen before it can be hidden. The host is instead a child of a top-level tool window
 * that is never shown: SFML may show the child, but a child of a hidden parent never appears, not even
 * in the taskbar. Destroying the parent destroys the child.
 * @return [HWND] The child window SFML adopts, or null when creation failed.
 */
HWND createHiddenHost() {
    static const wchar_t* const kClass = L"PHOENIXCaptureHost";
    static const bool registered = [] {
        WNDCLASSW wc{};
        wc.style         = CS_OWNDC;
        wc.lpfnWndProc   = DefWindowProcW;
        wc.hInstance     = GetModuleHandleW( nullptr );
        wc.lpszClassName = kClass;
        return RegisterClassW( &wc ) != 0;
    }();
    if ( !registered ) return nullptr;
    const HINSTANCE instance = GetModuleHandleW( nullptr );
    const HWND      parent   = CreateWindowExW( WS_EX_TOOLWINDOW, kClass, L"PHOENIX (capture)", WS_POPUP, 0, 0, 800, 600,
                                                nullptr, nullptr, instance, nullptr );
    if ( !parent ) return nullptr;
    const HWND child = CreateWindowExW( 0, kClass, L"", WS_CHILD | WS_CLIPSIBLINGS | WS_CLIPCHILDREN, 0, 0, 800, 600,
                                        parent, nullptr, instance, nullptr );
    if ( !child ) ::DestroyWindow( parent );
    return child;
}
#endif

}

PanelExporter::PanelExporter( ImGuiSurface& main_surface, ColormapStore& colormaps )
    : main_( main_surface ), colormaps_( colormaps ) {}

PanelExporter::~PanelExporter() {
    shutdown();
}

void PanelExporter::shutdown() {
    if ( offscreen_ ) {
        main_.makeCurrent();
        offscreen_->destroy();
        offscreen_.reset();
    }
    destroyHost();
}

void PanelExporter::destroyHost() {
#ifdef _WIN32
    if ( host_ ) ::DestroyWindow( ::GetParent( host_ ) );
#endif
    host_ = {};
}

void PanelExporter::hideWindow( sf::Window& w ) {
#ifdef _WIN32
    if ( const auto handle = w.getNativeHandle() )
        ::ShowWindow( static_cast<HWND>( handle ), SW_HIDE );
#else
    w.setPosition( { -32000, -32000 } );
#endif
}

void PanelExporter::ensureSurface() {
    if ( offscreen_ )
        return;
#ifdef _WIN32
    host_ = createHiddenHost();
#endif
    auto surface = std::make_unique<ImGuiSurface>();
    try {
        surface->create( 800, 600, "PHOENIX (capture)", colormaps_, false, nullptr, false, host_, true );
    } catch ( ... ) {
        surface.reset();
        main_.makeCurrent();
        destroyHost();
        throw;
    }
    offscreen_ = std::move( surface );
}

CaptureResult PanelExporter::captureWindow( GuiContext& ctx, const std::string& window_id,
                                            const std::function<void( GuiContext& )>& render ) {
    ensureSurface();
    auto& off = *offscreen_;
    off.makeCurrent();
    off.refreshAppearance();

    CaptureResult result;
    struct CaptureFlag {
        GuiContext& ctx;
        explicit CaptureFlag( GuiContext& c ) : ctx( c ) { ctx.capturing = true; }
        ~CaptureFlag() { ctx.capturing = false; ctx.capture_busy = false; }
    } capture_flag( ctx );
    const unsigned canvas = std::min( sf::Texture::getMaximumSize(), kMaxCanvas );
    if ( target_.getSize() != sf::Vector2u( canvas, canvas ) && !target_.resize( { canvas, canvas } ) ) {
        main_.makeCurrent();
        return result;
    }
    const float canvas_f = (float)canvas;

    try {
        const auto drawFrame = [&]() {
            ImGui::SFML::Update( sf::Vector2i( (int)kOffCanvas, (int)kOffCanvas ),
                                  sf::Vector2f( canvas_f, canvas_f ), sf::seconds( 1.f / 60.f ) );
            ImGui::SetNextWindowPos( { 0.f, 0.f }, ImGuiCond_Always );
            render( ctx );

            target_.clear( themeClearColor() );
            ImGui::SFML::Render( target_ );
            target_.display();
        };

        const auto settle = [&]() {
            ImVec2 prev_size( -1.f, -1.f ), prev_content( -1.f, -1.f );
            int    stable = 0;
            int    waited = 0;
            for ( int n = 0; n < kMaxSettleFrames; ++n ) {
                ctx.capture_busy = false;
                drawFrame();
                if ( ctx.capture_busy && waited < kMaxBusyFrames ) {
                    ++waited;
                    --n;
                    stable = 0;
                    sf::sleep( sf::milliseconds( 10 ) );
                    continue;
                }
                const ImGuiWindow* w = ImGui::FindWindowByName( window_id.c_str() );
                if ( !w || !w->Active ) return;
                const bool same = w->Size.x == prev_size.x && w->Size.y == prev_size.y &&
                                  w->ContentSize.x == prev_content.x && w->ContentSize.y == prev_content.y;
                stable       = same ? stable + 1 : 0;
                prev_size    = w->Size;
                prev_content = w->ContentSize;
                if ( n + 1 >= kMinSettleFrames && stable >= 1 ) return;
            }
        };

        ctx.capture_busy = false;
        drawFrame();
        ImGuiWindow* window = ImGui::FindWindowByName( window_id.c_str() );
        if ( !window || !window->Active ) {
            main_.makeCurrent();
            return result;
        }
        ImGui::SetWindowPos( window_id.c_str(), ImVec2( 0.f, 0.f ), ImGuiCond_Always );
        const auto base = baseline_.find( window_id );
        if ( base == baseline_.end() ) {
            baseline_[window_id] = { window->Size.x, window->Size.y };
        } else {
            ImGui::SetWindowSize( window_id.c_str(), ImVec2( base->second.x, base->second.y ), ImGuiCond_Always );
            ImGui::SetScrollX( window, 0.f );
            ImGui::SetScrollY( window, 0.f );
        }

        settle();
        for ( int round = 0; round < kMaxGrowRounds; ++round ) {
            window = ImGui::FindWindowByName( window_id.c_str() );
            if ( !window || !window->Active || !scrolls( *window ) ) break;
            const ImVec2 grown( std::min( window->Size.x + std::max( window->ScrollMax.x, 0.f ), canvas_f ),
                                std::min( window->Size.y + std::max( window->ScrollMax.y, 0.f ), canvas_f ) );
            if ( grown.x == window->Size.x && grown.y == window->Size.y ) break;
            ImGui::SetWindowSize( window_id.c_str(), grown, ImGuiCond_Always );
            settle();
        }

        window = ImGui::FindWindowByName( window_id.c_str() );
        result.truncated = window && window->Active && scrolls( *window );
        if ( window && window->Active && window->Size.x > 0.f && window->Size.y > 0.f ) {
            const unsigned x0 = std::min( (unsigned)std::max( window->Pos.x, 0.f ), canvas - 1 );
            const unsigned y0 = std::min( (unsigned)std::max( window->Pos.y, 0.f ), canvas - 1 );
            const unsigned w  = std::min( (unsigned)std::ceil( window->Size.x ), canvas - x0 );
            const unsigned h  = std::min( (unsigned)std::ceil( window->Size.y ), canvas - y0 );
            result.truncated = result.truncated || w < (unsigned)std::ceil( window->Size.x ) ||
                               h < (unsigned)std::ceil( window->Size.y );
            const sf::Image full = target_.getTexture().copyToImage();
            result.image = sf::Image( sf::Vector2u( w, h ), sf::Color::Black );
            (void)result.image.copy( full, sf::Vector2u( 0, 0 ),
                                     sf::IntRect( sf::Vector2i( (int)x0, (int)y0 ), sf::Vector2i( (int)w, (int)h ) ) );
            result.size    = { (float)w, (float)h };
            result.content  = { window->ContentSize.x, window->ContentSize.y };
            result.overflow = { window->ScrollMax.x, window->ScrollMax.y };
        }
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( "Screenshot of '" + window_id + "' failed: " + e.what() );
        result = CaptureResult{};
    } catch ( ... ) {
        result = CaptureResult{};
    }

    main_.makeCurrent();
    return result;
}

sf::Image grabWindowImage( const sf::RenderWindow& window ) {
    const auto size = window.getSize();
    if ( size.x == 0 || size.y == 0 ) return {};
    sf::Texture tex;
    if ( !tex.resize( { size.x, size.y } ) ) return {};
    tex.update( window );
    return tex.copyToImage();
}

std::string saveWindowPng( GuiContext& ctx, const std::string& window_kind,
                           const std::string& matrix_label, const char* kind, double t ) {
    const auto& sys = ctx.system();
    std::string path = uniqueExportPath(
        exportDir( sys, ExportKind::Screenshot ),
        exportFileName( window_kind, matrix_label, t, kind, "png" ) );
    ctx.pending_window_pngs.push_back( path );
    return path;
}

}

#endif
