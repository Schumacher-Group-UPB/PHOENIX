#include "gui/core/popout_manager.hpp"

#ifdef SFML_RENDER

#include <algorithm>

#include "imgui.h"
#include "imgui-SFML.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/shortcuts.hpp"

namespace PHOENIX::Gui {

namespace {
constexpr unsigned kMinPopoutSize = 240;
} // namespace

bool PopoutManager::isPoppedOut( const std::string& id ) const {
    return std::any_of( popouts_.begin(), popouts_.end(),
                        [&]( const auto& p ) { return p->window_id == id; } );
}

void PopoutManager::requestPopout( std::string id, ImVec2 pos, ImVec2 size ) {
    if ( isPoppedOut( id ) )
        return;
    to_open_.push_back( { std::move( id ), pos, size } );
}

void PopoutManager::requestDock( std::string id ) {
    to_close_.push_back( std::move( id ) );
}

std::vector<std::string> PopoutManager::openIds() const {
    std::vector<std::string> ids;
    ids.reserve( popouts_.size() );
    for ( const auto& p : popouts_ )
        ids.push_back( p->window_id );
    return ids;
}

void PopoutManager::pumpAll( GuiContext& ctx, const WindowTable& table ) {
    for ( auto& p : popouts_ ) {
        p->surface.makeCurrent();

        while ( const auto event = p->surface.rw.window.pollEvent() ) {
            ImGui::SFML::ProcessEvent( p->surface.rw.window, *event );
            if ( event->getIf<sf::Event::Closed>() )
                requestDock( p->window_id ); // closing the OS window docks back
            if ( const auto* kp = event->getIf<sf::Event::KeyPressed>() ) {
                // See gui_app.cpp: WantCaptureKeyboard stays true under keyboard
                // nav, so gate on WantTextInput instead.
                if ( !ImGui::GetIO().WantTextInput )
                    handleShortcut( kp->code, ctx );
            }
        }
        if ( !p->surface.rw.window.isOpen() )
            continue;

        ImGui::SFML::Update( p->surface.rw.window, p->surface.rw.tick() );
        p->surface.rw.window.clear( sf::Color( 13, 13, 20 ) );

        // The entry is gone when its window was closed on the main surface
        // (e.g. a matrix panel removed) — dock back so the popout does not
        // linger as an empty OS window.
        if ( const WindowEntry* e = findWindow( table, p->window_id ) ) {
            ctx.current_popout = p.get();
            e->render( ctx );
            ctx.current_popout = nullptr;
        } else {
            requestDock( p->window_id );
        }

        ImGui::SFML::Render( p->surface.rw.window );
        p->surface.rw.window.display();
    }

    // Every path out of this function must leave the main surface current.
    main_.makeCurrent();
}

void PopoutManager::processRequests() {
    for ( const auto& id : to_close_ ) {
        const auto it = std::find_if( popouts_.begin(), popouts_.end(),
                                      [&]( const auto& p ) { return p->window_id == id; } );
        if ( it == popouts_.end() )
            continue;
        ( *it )->surface.destroy();
        popouts_.erase( it );
    }
    to_close_.clear();

    for ( const auto& req : to_open_ ) {
        if ( isPoppedOut( req.id ) )
            continue;
        auto popout       = std::make_unique<Popout>();
        popout->window_id = req.id;

        const unsigned w = std::max( kMinPopoutSize, (unsigned)req.size.x );
        const unsigned h = std::max( kMinPopoutSize, (unsigned)req.size.y );
        // A popout hosts exactly one fullscreen window: no docking, and no ini
        // file (there is no geometry worth persisting per popout).
        popout->surface.create( w, h, req.id.c_str(), colormaps_,
                                /*docking=*/false, /*ini_filename=*/nullptr, /*vsync=*/false );

        // Place it over the ImGui window it replaces. Without multi-viewport
        // the main viewport is the main window's client area, so ImGui window
        // positions are client-relative.
        const sf::Vector2i origin = main_.rw.window.getPosition();
        popout->surface.rw.window.setPosition( origin + sf::Vector2i( (int)req.pos.x, (int)req.pos.y ) );

        popouts_.push_back( std::move( popout ) );
    }
    to_open_.clear();

    main_.makeCurrent();
}

void PopoutManager::shutdown() {
    // Popouts first: the main surface's destroy() must not run while other
    // contexts are still registered with ImGui-SFML.
    for ( auto& p : popouts_ )
        p->surface.destroy();
    popouts_.clear();
    to_open_.clear();
    to_close_.clear();
    // ImGui-SFML's "current window" is left dangling by a per-window Shutdown,
    // so always land back on the main surface.
    main_.makeCurrent();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
