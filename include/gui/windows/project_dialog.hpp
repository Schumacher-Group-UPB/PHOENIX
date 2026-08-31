#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <cstring>
#include <string>

#include "system/phoenix_project.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// `.phoenix` project save modals (A2 subplan 03). The LOAD side now lives in the
// Setup window's Project tab (import review + diff + export-at-end), so this
// class only owns the two save flavours:
//   - config.txt  quick save: writes the runstring (staged or live) to a plain
//     text file, the classic "export a shareable config" convenience.
//   - .phoenix project save: profile-selectable Zip archive (config-only /
//     config+state / full) writing layout/snapshots/timeline for the full one.
class ProjectDialogs {
   public:
    // Stage a plain-text config save. `content` non-empty = write exactly that
    // (the Developer/Setup windows hand the runstring they are displaying, which
    // may carry staged structural overrides the live system does not have);
    // empty = the live system's toRunstring().
    void openSaveConfig( std::string content = {} ) {
        save_config_.open = true;
        save_config_content_ = std::move( content );
    }
    // Stage a `.phoenix` project save. `content` non-empty = write that as the
    // config.runstring instead of the live one (rare; the Project menu uses the
    // live runstring).
    void openSaveProject( std::string content = {} ) {
        save_project_.open = true;
        save_project_content_ = std::move( content );
    }

    // Renders all outstanding modals (no-ops while closed).
    void render( GuiContext& ctx );

   private:
    struct SaveDialogState {
        bool open = false;
        char filepath[512];
        int  profile = (int)PhoenixProfile::Full;
        SaveDialogState() { std::fill( std::begin( filepath ), std::end( filepath ), '\0' ); }
    } save_config_, save_project_;

    std::string save_config_content_;
    std::string save_project_content_;

    void renderSaveConfig( GuiContext& ctx );
    void renderSaveProject( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
