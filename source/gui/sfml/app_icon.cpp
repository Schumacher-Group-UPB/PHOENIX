#ifdef SFML_RENDER

#include "gui/sfml/app_icon.hpp"

#include <iostream>

#include <SFML/Graphics/Image.hpp>
#include <SFML/Window/WindowBase.hpp>

#include "misc/commandline_io.hpp"
#include "resources/logo_png.hpp"

namespace PHOENIX::Gui {

void applyAppIcon( sf::WindowBase& window ) {
    // Decoded once, reused for every OS window. The loaded flag keeps the
    // decode out of the per-call path; the image member retains the RGBA pixels
    // for the whole process (setIcon copies them anyway, but keeping the
    // sf::Image alive is simplest).
    static sf::Image img;
    static bool      loaded = false;
    if ( !loaded ) {
        loaded = true;
        if ( !img.loadFromMemory( PHOENIX::Misc::Resources::logo_png.data(),
                                  PHOENIX::Misc::Resources::logo_png.size() ) ) {
            std::cout << CLIO::prettyPrint(
                             "Failed to decode embedded logo; window icon left as default.",
                             CLIO::Control::Warning )
                      << std::endl;
        }
    }

    if ( img.getSize().x == 0 || img.getSize().y == 0 )
        return; // decode failed, already warned above

    window.setIcon( img.getSize(), img.getPixelsPtr() );
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
