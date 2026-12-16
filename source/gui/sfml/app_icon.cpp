/**
 * @file app_icon.cpp
 * @brief Caches the embedded logo and applies it as the icon of an OS window.
 */

#ifdef SFML_RENDER

#include "gui/sfml/app_icon.hpp"

#include <iostream>

#include <SFML/Graphics/Image.hpp>
#include <SFML/Window/WindowBase.hpp>

#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "resources/logo_png.hpp"

namespace PHOENIX::Gui {

void applyAppIcon( sf::WindowBase& window ) {
    static sf::Image img;
    static bool      loaded = false;
    if ( !loaded ) {
        loaded = true;
        if ( !img.loadFromMemory( PHOENIX::Misc::Resources::logo_png.data(),
                                  PHOENIX::Misc::Resources::logo_png.size() ) ) {
            PHOENIX::print::warn( "Failed to decode embedded logo; window icon left as default." );
        }
    }

    if ( img.getSize().x == 0 || img.getSize().y == 0 )
        return;

    window.setIcon( img.getSize(), img.getPixelsPtr() );
}

}

#endif
