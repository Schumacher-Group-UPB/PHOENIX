#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"

namespace PHOENIX {

class Solver;
class SimulationSession;
struct SolverThreadState;

namespace Gui {
class GuiApp;
}

// Public facade of the SFML/ImGui GUI (see source/gui/sfml/README.md for the
// layout: headers in include/gui/, SFML-specific sources in source/gui/sfml/).
//
// The implementation lives behind a pimpl so that main.cpp does not pull in
// any SFML/ImGui headers. When compiled without -DSFML=ON (no SFML_RENDER)
// or when --disableRender is set, no implementation is created and update()
// returns true immediately so the solver runs headless.
class PhoenixGUI {
   public:
    // Takes the SESSION, not the solver: the session always exists, while its
    // solver is optional (none yet, or already stopped). Everything the GUI
    // needs unconditionally — the parameter set — comes off the session.
    // `project`/`boot_tokens` carry the parsed `--project` directive and the
    // original CLI tokens so the GUI can seed the Setup "Export at end" and
    // replay CLI>project precedence on a later import.
    explicit PhoenixGUI( SimulationSession& session,
                         const ProjectDirective& project = {},
                         const std::vector<std::string>& boot_tokens = {} );
    ~PhoenixGUI();

    // Non-copyable/non-movable: holds a reference to the session plus a pimpl
    // unique_ptr. Deleting explicitly for clarity.
    PhoenixGUI( const PhoenixGUI& ) = delete;
    PhoenixGUI& operator=( const PhoenixGUI& ) = delete;
    PhoenixGUI( PhoenixGUI&& ) = delete;
    PhoenixGUI& operator=( PhoenixGUI&& ) = delete;

    // Per-frame entry point driven by the main loop. Returns false when the
    // window was closed and the application should shut down. [[nodiscard]]:
    // ignoring the result silently keeps the solver running with a closed GUI.
    //
    // Takes no arguments any more. The GUI owns the run lifecycle: it can start
    // a session (Launch) and end one (Stop), so it — not the caller — knows
    // which SolverThreadState is current and which display values to read. A
    // SolverThreadState& handed in from outside would refer to a destroyed
    // session the moment a Launch replaced it.
    [[nodiscard]] bool update();

    // The session currently displayed, which is NOT necessarily the one this
    // facade was constructed with: a Launch builds a new one, owned by the GUI.
    // The run mode uses this for its end-of-application teardown.
    SimulationSession& activeSession();

    bool is_paused() const;

   private:
    // Creates the GuiApp (called from the constructor). Private so it cannot
    // be invoked a second time — a public re-init would destroy the live
    // ImGui/SFML contexts and rebuild them behind the solver's back.
    void init();

    SimulationSession& session_;
    ProjectDirective   project_;
    std::vector<std::string> boot_tokens_;

// Without SFML (SFML_RENDER undefined) Gui::GuiApp is never defined, so a
// pimpl unique_ptr to it cannot be destroyed. Drop the member entirely; the
// headless PhoenixGUI is then just the session reference + no-op update().
#ifdef SFML_RENDER
    std::unique_ptr<Gui::GuiApp> impl_;
#endif
};

} // namespace PHOENIX
