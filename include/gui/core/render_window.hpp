#pragma once

#ifdef SFML_RENDER

#include <SFML/Graphics.hpp>
#include <SFML/Window.hpp>

namespace PHOENIX::Gui {

// Slim SFML window wrapper: owns the render window plus the per-frame
// clock/fps bookkeeping the GUI displays. Everything else (ImGui, plots,
// textures) is handled by the modules that need it.
struct RenderWindow {
    sf::RenderWindow window;
    sf::Clock        clock;
    double           frametime = 0;
    int              fps       = 0;

    void create( unsigned width, unsigned height, const char* title ) {
        window.create( sf::VideoMode( { width, height } ), title,
                       sf::Style::Default, sf::State::Windowed, sf::ContextSettings( 0, 0, 1, 2, 0 ) );
        window.setVerticalSyncEnabled( true );
    }

    // Restart the frame clock and refresh frametime/fps. Returns the delta time.
    sf::Time tick() {
        const sf::Time dt = clock.restart();
        frametime = dt.asMilliseconds();
        fps       = ( frametime > 0 ) ? (int)( 1000.0 / frametime ) : 0;
        return dt;
    }
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
