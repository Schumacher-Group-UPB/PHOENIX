#pragma once

#ifdef SFML_RENDER

/**
 * @file render_window.hpp
 * @brief Slim SFML window wrapper plus per-frame clock/fps bookkeeping.
 */

#include <SFML/Graphics.hpp>
#include <SFML/Window.hpp>

#include "imgui.h"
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
     * @brief Creates the OS window and applies the app icon.
     * Every OS window — the main surface and each popped-out panel — is created
     * here, so the icon is applied in this one place. Popouts pass vsync=false: N
     * vsynced windows pumped in sequence on one thread would serialize into
     * N*16 ms per frame, so they use a framerate limit instead. With a @p host the
     * window adopts that existing native window instead of creating one; the caller
     * owns @p host and destroys it after close(). SFML shows every window it creates
     * or adopts, so @p hidden hides it again right away, before anything else is set up.
     * @param[in] width [unsigned] Client width in pixels; ignored with a @p host.
     * @param[in] height [unsigned] Client height in pixels; ignored with a @p host.
     * @param[in] title [const char*] Window title; ignored with a @p host.
     * @param[in] vsync [bool] Enable vertical sync; otherwise the window is capped at 60 fps.
     * @param[in] host [sf::WindowHandle] Existing native window to adopt, or a null handle to create one.
     * @param[in] hidden [bool] Hide the window immediately after creation.
     */
    void create( unsigned width, unsigned height, const char* title, bool vsync = true, sf::WindowHandle host = {},
                 bool hidden = false ) {
        const sf::ContextSettings settings( 0, 0, 1, 2, 0 );
        if ( host )
            window.create( host, settings );
        else
            window.create( sf::VideoMode( { width, height } ), title, sf::Style::Default, sf::State::Windowed, settings );
        if ( hidden )
            window.setVisible( false );
        applyAppIcon( window );
        if ( vsync )
            window.setVerticalSyncEnabled( true );
        else
            window.setFramerateLimit( 60 );
    }

    /**
     * @brief Restarts the frame clock and refreshes frametime and fps.
     * @return [sf::Time] The time elapsed since the previous tick.
     */
    sf::Time tick() {
        const sf::Time dt = clock.restart();
        frametime = dt.asMilliseconds();
        fps       = ( frametime > 0 ) ? (int)( 1000.0 / frametime ) : 0;
        return dt;
    }
};

/**
 * @brief Clear colour of a GUI surface: the application background of the active theme (the colour behind the rail, the properties column and the dock splitters).
 * @return [sf::Color] Opaque colour read from the current ImGui style.
 */
inline sf::Color themeClearColor() {
    const ImVec4 bg = ImGui::GetStyleColorVec4( ImGuiCol_MenuBarBg );
    return sf::Color( (std::uint8_t)( bg.x * 255.f ), (std::uint8_t)( bg.y * 255.f ), (std::uint8_t)( bg.z * 255.f ) );
}

}

#endif
