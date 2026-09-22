#pragma once

/**
 * @file runstring_window.hpp
 * @brief "Runstring" window: read-only CLI reproduction of the system state.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
}

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Runstring" window: read-only view of the CLI string reproducing the
 *        current system state, with refresh and copy-to-clipboard.
 */
class RunstringWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Re-cache the runstring from the current system state. */
    void refresh( SystemParameters& system );

    /** @brief Render the Runstring window body. */
    void render( GuiContext& ctx );

   private:
    std::string       cache_; ///< cached runstring
    std::vector<char> buf_;   ///< ImGui requires a writable buffer even for read-only text
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
