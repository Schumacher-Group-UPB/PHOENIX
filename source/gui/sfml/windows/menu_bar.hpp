#pragma once

#ifdef SFML_RENDER

namespace PHOENIX::Gui {

struct GuiContext;

// Top application menu bar: window toggles and config save/load entries.
class MenuBar {
   public:
    void render( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
