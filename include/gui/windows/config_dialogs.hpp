#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <cstring>
#include <string>

namespace PHOENIX::Gui {

struct GuiContext;

// "Save Config" / "Load Config" modal dialogs. Saving writes the current
// runstring to a config file; loading applies only the updatable subset of
// parameters (physics, time control) to the running simulation.
class ConfigDialogs {
   public:
    void openSaveDialog() {
        save_.open = true;
        save_content_.clear();
    }
    // Stage an EXPLICIT runstring for the next save. Empty (the default above)
    // means "write the live system's toRunstring()". The Developer window needs
    // this so that "Save as Config..." writes the runstring it is displaying,
    // which carries staged structural overrides the live system does not have —
    // a dialog that silently saved something else would be worse than no button.
    void openSaveDialog( std::string content ) {
        save_.open    = true;
        save_content_ = std::move( content );
    }
    void openLoadDialog() { load_.open = true; }

    // Renders both modals (no-ops while closed).
    void render( GuiContext& ctx );

   private:
    // Shared modal state: file path + status line. Save additionally tracks
    // whether matrices should be written alongside the config.
    struct DialogState {
        bool open = false;
        char filepath[512];
        std::string status_msg;
        DialogState() {
            std::fill( std::begin( filepath ), std::end( filepath ), '\0' );
            std::strncpy( filepath, "config.txt", sizeof( filepath ) - 1 );
        }
    } save_, load_;

    bool save_include_matrices_ = false;
    // Non-empty = write this instead of the live runstring (see openSaveDialog).
    std::string save_content_;

    void renderSaveDialog( GuiContext& ctx );
    void renderLoadDialog( GuiContext& ctx );
    void applyUpdatableParamsFromFile( GuiContext& ctx, const char* filepath );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
