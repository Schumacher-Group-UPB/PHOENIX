#pragma once

/**
 * @file runstring_window.hpp
 * @brief "Runstring" window: the canonical read-only view of the CLI command line for the current configuration.
 */

#ifdef SFML_RENDER

#include <string>

namespace PHOENIX {
class SystemParameters;
}

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Runstring" window: the one place that shows the CLI string reproducing the
 *        current configuration, with copy and save-as-config actions.
 *
 * While a run exists the text is the running system's runstring; in Setup mode it is the
 * launch runstring composed from the staged Setup settings. The text follows the
 * configuration automatically, so there is nothing to refresh by hand. While a run exists the
 * window can also show the "next launch" runstring: the Setup staging, which carries the
 * startup-only settings a running solver cannot change.
 */
class RunstringWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Rebuilds the cached runstring from @p system immediately.
     * The window also refreshes itself twice a second while it is open, so this only
     * matters when a caller wants the text current before the next frame.
     * @param[in,out] system [SystemParameters&] Parameters the runstring is generated from.
     */
    void refresh( SystemParameters& system );

    /**
     * @brief Opens the window on the runstring composed from the staged settings of the next launch.
     * The choice is only meaningful while a run exists; in Setup mode the staged runstring is always shown.
     */
    void openStaged();

    /**
     * @brief Draws the wrapped runstring with its Copy and Save actions.
     * In Setup mode the text is composed from the staged Setup settings. With a run the user
     * picks between the running configuration (read back from the system) and the staged
     * settings of the next launch. Both buttons act on the cache, which is filled on the
     * first frame after opening so they never act on an empty string.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    std::string cache_;               ///< cached runstring
    double      last_refresh_ = -1.0; ///< ImGui time of the last rebuild; negative until the first one.
    int         source_       = 0;    ///< With a run: 0 shows the running configuration, 1 the staged next launch.
};

}

#endif
