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
 * The LOAD side lives in the Setup window's Project tab, so this class only owns the
 * two save flavours: config.txt quick save (the runstring, staged or live, as plain
 * text), and a profile-selectable `.phoenix` Zip archive (config-only / config+state /
 * full, the last writing layout/snapshots/timeline).
 */
class ProjectDialogs {
   public:
    /**
     * @brief Stage a plain-text config save.
     * @param[in] content [std::string] non-empty = write exactly that (the Developer/Setup windows hand the
     * runstring they display, which may carry staged structural overrides); empty = the
     * live system's toRunstring().
     */
    void openSaveConfig( std::string content = {} ) {
        save_config_.open = true;
        save_config_content_ = std::move( content );
    }
    /**
     * @brief Stage a `.phoenix` project save.
     * @param[in] content [std::string] non-empty = use that as config.runstring instead of the live one.
     */
    void openSaveProject( std::string content = {} ) {
        save_project_.open = true;
        save_project_content_ = std::move( content );
    }

    /**
     * @brief Renders all outstanding modals (no-ops while closed).
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    /**
     * @brief State of one save modal.
     */
    struct SaveDialogState {
        bool open = false;                        ///< whether the modal is open
        char filepath[512];                       ///< destination path edit buffer
        int  profile = (int)PhoenixProfile::Full; ///< selected `.phoenix` profile
        /**
         * @brief Zero the filepath buffer.
         */
        SaveDialogState() { std::fill( std::begin( filepath ), std::end( filepath ), '\0' ); }
    } save_config_, save_project_; ///< the config and project save modals

    std::string save_config_content_;  ///< staged config content (empty = live runstring)
    std::string save_project_content_; ///< staged project config content (empty = live runstring)

    /**
     * @brief Draws the modal that writes the runstring to a plain text file.
     * The path is seeded from the workspace only while the buffer is empty, so a
     * reopen keeps whatever path was last used.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderSaveConfig( GuiContext& ctx );
    /**
     * @brief Draws the modal that archives the run under a chosen save profile.
     * Save only stages a pending_save_project request; the frame loop performs it
     * after Render so captureLayout() sees the finished frame and the device-to-host
     * gather parks under a solver pause.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderSaveProject( GuiContext& ctx );
};

}

#endif
