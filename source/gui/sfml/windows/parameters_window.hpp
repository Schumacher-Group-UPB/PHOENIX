#pragma once

#ifdef SFML_RENDER

#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

// "Parameters" window: live editing of updatable physics/time parameters.
// Every edited section pauses the solver and marks the kernel parameters
// dirty so the solver picks the changes up safely.
class ParametersWindow {
   public:
    bool open = false;

    // Defaults for "Revert to Default"; initialized at startup.
    SystemParameters::KernelParameters saved {};

    void render( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
