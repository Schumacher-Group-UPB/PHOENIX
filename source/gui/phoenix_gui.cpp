/**
 * @file phoenix_gui.cpp
 * @brief The PhoenixGUI facade: forwards to GuiApp in SFML builds and is an inert stub otherwise.
 */

#include "gui/phoenix_gui.hpp"

#include "misc/print.hpp"
#include "session/simulation_session.hpp"

#ifdef SFML_RENDER
#include "gui/sfml/detail/gui_app.hpp"
#endif

namespace PHOENIX {

PhoenixGUI::PhoenixGUI( SimulationSession& session, const ProjectDirective& project,
                        const std::vector<std::string>& boot_tokens )
    : session_( session ), project_( project ), boot_tokens_( boot_tokens ) {
    init();
}

PhoenixGUI::~PhoenixGUI() = default;

void PhoenixGUI::init() {
#ifdef SFML_RENDER
    if ( session_.system().disableRender ) {
        PHOENIX::print::warn( "SFML Renderer disabled" );
        return;
    }
    impl_ = std::make_unique<Gui::GuiApp>( session_, project_, boot_tokens_ );
    impl_->init();
#endif
}

bool PhoenixGUI::update() {
#ifdef SFML_RENDER
    if ( !impl_ ) return true;
    return impl_->update();
#else
    return true;
#endif
}

SimulationSession& PhoenixGUI::activeSession() {
#ifdef SFML_RENDER
    return impl_ ? impl_->session() : session_;
#else
    return session_;
#endif
}

int PhoenixGUI::exitCode() const {
#ifdef SFML_RENDER
    return impl_ ? impl_->exitCode() : 0;
#else
    return 0;
#endif
}

bool PhoenixGUI::is_paused() const {
#ifdef SFML_RENDER
    return impl_ ? impl_->paused() : false;
#else
    return false;
#endif
}

}
