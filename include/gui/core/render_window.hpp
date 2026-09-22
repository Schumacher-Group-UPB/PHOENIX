#pragma once

#ifdef SFML_RENDER

/**
 * @file render_window.hpp
 * @brief Slim SFML window wrapper plus per-frame clock/fps bookkeeping.
 */

#include <SFML/Graphics.hpp>
#include <SFML/Window.hpp>

#include "gui/sfml/app_icon.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Owns the render window plus the per-frame clock/fps bookkeeping the GUI
 * displays. Everything else (ImGui, plots, textures) is handled by the modules
 * that need it.
 */
struct RenderWindow {
    sf::RenderWindow window; ///< the OS window this surface renders into.
    sf::Clock        clock;  ///< frame clock restarted by tick().
    double           frametime = 0; ///< last frame time in milliseconds.
    int              fps       = 0; ///< instantaneous frames per second.

    /**
     * @brief Create the OS window and apply the app icon.
     *
     * vsync=false is used by popout windows: N vsynced windows pumped in
     * sequence on one thread would serialize into N*16ms per frame, so the
     * secondary windows use a framerate limit instead.
     *
     * @param width  window width in pixels.
     * @param height window height in pixels.
     * @param title  window title.
     * @param vsync  enable vertical sync (else a 60 fps limit).
     */
    void create( unsigned width, unsigned height, const char* title, bool vsync = true ) {
        window.create( sf::VideoMode( { width, height } ), title,
                       sf::Style::Default, sf::State::Windowed, sf::ContextSettings( 0, 0, 1, 2, 0 ) );
        // The embedded logo becomes this window's icon. Every OS window — the
        // main surface and each popped-out panel — goes through create(), so a
        // single call here covers them all.
        applyAppIcon( window );
        if ( vsync )
            window.setVerticalSyncEnabled( true );
        else
            window.setFramerateLimit( 60 );
    }

    /**
     * @brief Restart the frame clock and refresh frametime/fps.
     * @return the elapsed time since the previous tick.
     */
    sf::Time tick() {
        const sf::Time dt = clock.restart();
        frametime = dt.asMilliseconds();
        fps       = ( frametime > 0 ) ? (int)( 1000.0 / frametime ) : 0;
        return dt;
    }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
