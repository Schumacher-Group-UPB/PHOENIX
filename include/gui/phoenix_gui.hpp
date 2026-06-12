#pragma once

#include <cstddef>
#include <memory>

namespace PHOENIX {

class Solver;
struct SolverThreadState;

namespace Gui {
class GuiApp;
}

// Public facade of the SFML/ImGui GUI (see source/gui/sfml/README.md).
//
// The implementation lives behind a pimpl so that main.cu does not pull in
// any SFML/ImGui headers. When compiled without -DSFML=ON (no SFML_RENDER)
// or when --disableRender is set, no implementation is created and update()
// returns true immediately so the solver runs headless.
class PhoenixGUI {
   public:
    explicit PhoenixGUI( Solver& solver );
    ~PhoenixGUI();

    void init();

    // Per-frame entry point driven by the main loop. Returns false when the
    // window was closed and the application should shut down.
    bool update( double simulation_time, double elapsed_time, size_t iterations, SolverThreadState& st );

    bool is_paused() const;

   private:
    Solver&                      solver_;
    std::unique_ptr<Gui::GuiApp> impl_;
};

} // namespace PHOENIX
