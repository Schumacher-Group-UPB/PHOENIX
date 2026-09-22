#pragma once

/**
 * @file project_dialog.hpp
 * @brief `.phoenix` project and plain-text config save modals.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <cstring>
#include <string>

#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief `.phoenix` project save modals.
 *
 * The LOAD side lives in the Setup window's Project tab (import review + diff +
 * export-at-end), so this class only owns the two save flavours:
 *   - config.txt  quick save: writes the runstring (staged or live) to a plain
 *     text file, the classic "export a shareable config" convenience.
 *   - .phoenix project save: profile-selectable Zip archive (config-only /
 *     config+state / full) writing layout/snapshots/timeline for the full one.
 */
class ProjectDialogs {
   public:
    /**
     * @brief Stage a plain-text config save. @p content non-empty = write exactly that
     *        (the Developer/Setup windows hand the runstring they are displaying, which
     *        may carry staged structural overrides the live system does not have);
     *        empty = the live system's toRunstring().
     */
    void openSaveConfig( std::string content = {} ) {
        save_config_.open = true;
        save_config_content_ = std::move( content );
    }
    /**
     * @brief Stage a `.phoenix` project save. @p content non-empty = write that as the
     *        config.runstring instead of the live one (rare; the Project menu uses the
     *        live runstring).
     */
    void openSaveProject( std::string content = {} ) {
        save_project_.open = true;
        save_project_content_ = std::move( content );
    }

    /** @brief Renders all outstanding modals (no-ops while closed). */
    void render( GuiContext& ctx );

   private:
    /** @brief State of one save modal. */
    struct SaveDialogState {
        bool open = false;                        ///< whether the modal is open
        char filepath[512];                       ///< destination path edit buffer
        int  profile = (int)PhoenixProfile::Full; ///< selected `.phoenix` profile
        /** @brief Zero the filepath buffer. */
        SaveDialogState() { std::fill( std::begin( filepath ), std::end( filepath ), '\0' ); }
    } save_config_, save_project_; ///< the config and project save modals

    std::string save_config_content_;  ///< staged config content (empty = live runstring)
    std::string save_project_content_; ///< staged project config content (empty = live runstring)

    /** @brief Render the plain-text config save modal. */
    void renderSaveConfig( GuiContext& ctx );
    /** @brief Render the `.phoenix` project save modal. */
    void renderSaveProject( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
