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

    /**
     * @brief Rebuilds the cached runstring and the buffer that mirrors it.
     * @param[in,out] system [SystemParameters&] Parameters the runstring is generated from.
     */
    void refresh( SystemParameters& system );

    /**
     * @brief Draws the read-only text area with its Refresh and Copy buttons.
     * Both buttons act on the cache rather than the buffer, which only mirrors it.
     * The cache is filled on the first frame after opening so Copy never copies an
     * empty string.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    std::string       cache_; ///< cached runstring
    std::vector<char> buf_;   ///< ImGui requires a writable buffer even for read-only text
};

}

#endif
