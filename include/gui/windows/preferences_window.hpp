#pragma once

/**
 * @file preferences_window.hpp
 * @brief "Preferences" window: per-user GUI settings, opened from File > Preferences.
 */

#ifdef SFML_RENDER

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Preferences" window. Its Interface section edits the UI scale: a factor field, preset buttons
 * (100 / 125 / 150 / 200 %) and an Auto switch that shows what Auto picks for the current display.
 * Every change is raised as UiScaleState::pending, which GuiApp applies between frames and persists in imgui.ini.
 */
class PreferencesWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the Interface section.
     * The scale field edits a local buffer and requests the factor once no item is active (after a drag, a typed
     * value or an arrow click), so a drag does not rebuild the font atlas on every frame and the field does not
     * resize under the cursor; an edit (drag or typed) cancelled with Escape requests nothing.
     * A preset or the Auto switch requests at once. The "Display" figure is what Auto picks now; GuiApp re-reads it
     * about once a second while this window is open.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

   private:
    double edit_scale_ = 1.0;   ///< Value of the scale field while it is being edited.
    bool   edit_dirty_ = false; ///< The field changed and its value is not requested yet.
};

}

#endif
