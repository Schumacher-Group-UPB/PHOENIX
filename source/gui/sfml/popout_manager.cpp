/**
 * @file popout_manager.cpp
 * @brief Per-frame pumping of the popped-out windows and their deferred surface work.
 */

#include "gui/core/popout_manager.hpp"

#ifdef SFML_RENDER

#include <algorithm>

#include "imgui.h"
#include "imgui-SFML.h"

#include "gui/core/gui_context.hpp"
#include "gui/core/shortcuts.hpp"
#include "gui/widgets/gui_widgets.hpp"

namespace PHOENIX::Gui {

namespace {

constexpr unsigned kMinPopoutSize = 240; ///< Smallest OS window a popout is created with.

}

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
                requestDock( p->window_id );
            if ( const auto* kp = event->getIf<sf::Event::KeyPressed>() ) {
                if ( !ImGui::GetIO().WantTextInput )
                    handleShortcut( kp->code, ctx );
            }
        }
        if ( !p->surface.rw.window.isOpen() )
            continue;

        p->surface.refreshAppearance();
        ImGui::SFML::Update( p->surface.rw.window, p->surface.rw.tick() );
        p->surface.rw.window.clear( themeClearColor() );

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
        popout->surface.create( w, h, ( "PHOENIX | " + stripImGuiId( req.id ) ).c_str(), colormaps_, false, nullptr, false );

        const sf::Vector2i origin = main_.rw.window.getPosition();
        popout->surface.rw.window.setPosition( origin + sf::Vector2i( (int)req.pos.x, (int)req.pos.y ) );

        popouts_.push_back( std::move( popout ) );
    }
    to_open_.clear();

    main_.makeCurrent();
}

void PopoutManager::shutdown() {
    for ( auto& p : popouts_ )
        p->surface.destroy();
    popouts_.clear();
    to_open_.clear();
    to_close_.clear();
    main_.makeCurrent();
}

}

#endif
