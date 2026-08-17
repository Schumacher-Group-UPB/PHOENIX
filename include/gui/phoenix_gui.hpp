#pragma once

#include <cstddef>
#include <memory>

namespace PHOENIX {

class Solver;
struct SolverThreadState;

namespace Gui {
class GuiApp;
}

// Public facade of the SFML/ImGui GUI (see source/gui/sfml/README.md for the
// layout: headers in include/gui/, SFML-specific sources in source/gui/sfml/).
//
// The implementation lives behind a pimpl so that main.cu does not pull in
// any SFML/ImGui headers. When compiled without -DSFML=ON (no SFML_RENDER)
// or when --disableRender is set, no implementation is created and update()
// returns true immediately so the solver runs headless.
class PhoenixGUI {
   public:
    explicit PhoenixGUI( Solver& solver );
    ~PhoenixGUI();

    // Non-copyable/non-movable: holds a reference to the solver plus a pimpl
    // unique_ptr. Deleting explicitly for clarity.
    PhoenixGUI( const PhoenixGUI& ) = delete;
    PhoenixGUI& operator=( const PhoenixGUI& ) = delete;
    PhoenixGUI( PhoenixGUI&& ) = delete;
    PhoenixGUI& operator=( PhoenixGUI&& ) = delete;

    // Per-frame entry point driven by the main loop. Returns false when the
    // window was closed and the application should shut down. [[nodiscard]]:
    // ignoring the result silently keeps the solver running with a closed GUI.
    [[nodiscard]] bool update( double simulation_time, double elapsed_time, size_t iterations, SolverThreadState& st );

    bool is_paused() const;

   private:
    // Creates the GuiApp (called from the constructor). Private so it cannot
    // be invoked a second time — a public re-init would destroy the live
    // ImGui/SFML contexts and rebuild them behind the solver's back.
    void init();

    Solver& solver_;

// Without SFML (SFML_RENDER undefined) Gui::GuiApp is never defined, so a
// pimpl unique_ptr to it cannot be destroyed. Drop the member entirely; the
// headless PhoenixGUI is then just the solver reference + no-op update().
#ifdef SFML_RENDER
    std::unique_ptr<Gui::GuiApp> impl_;
#endif
};

} // namespace PHOENIX
