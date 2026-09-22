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

/**
 * @file phoenix_gui.hpp
 * @brief Public facade of the SFML/ImGui GUI.
 *
 * The implementation lives behind a pimpl so that main.cpp does not pull in any
 * SFML/ImGui headers. Without SFML_RENDER (no `-DSFML=ON`) or with
 * `--disableRender`, no implementation is created and update() returns true
 * immediately so the solver runs headless.
 */
class PhoenixGUI {
   public:
    /**
     * @brief Construct the facade over a session.
     *
     * Takes the SESSION, not the solver: the session always exists, while its
     * solver is optional (none yet, or already stopped). Everything the GUI
     * needs unconditionally — the parameter set — comes off the session.
     *
     * @param session     the session whose run the GUI displays and drives.
     * @param project     the parsed `--project` directive, so the GUI can seed
     *                    the Setup "Export at end" option.
     * @param boot_tokens the original CLI tokens, used to replay CLI > project
     *                    precedence on a later import.
     */
    explicit PhoenixGUI( SimulationSession& session,
                         const ProjectDirective& project = {},
                         const std::vector<std::string>& boot_tokens = {} );
    /** @brief Destructor; tears down the GUI implementation. */
    ~PhoenixGUI();

    /** @brief Non-copyable and non-movable: holds a session reference plus a pimpl. */
    PhoenixGUI( const PhoenixGUI& ) = delete;
    PhoenixGUI& operator=( const PhoenixGUI& ) = delete;
    PhoenixGUI( PhoenixGUI&& ) = delete;
    PhoenixGUI& operator=( PhoenixGUI&& ) = delete;

    /**
     * @brief Per-frame entry point driven by the main loop.
     *
     * The GUI owns the run lifecycle: it can start a session (Launch) and end
     * one (Stop), so it — not the caller — knows which SolverThreadState is
     * current and which display values to read. A SolverThreadState& handed in
     * from outside would refer to a destroyed session the moment a Launch
     * replaced it.
     *
     * @return false when the window was closed and the application should shut
     *         down. [[nodiscard]] because ignoring the result silently keeps the
     *         solver running with a closed GUI.
     */
    [[nodiscard]] bool update();

    /**
     * @brief The session currently displayed.
     *
     * Not necessarily the one this facade was constructed with: a Launch builds
     * a new one, owned by the GUI.
     *
     * @return the session the run mode uses for its end-of-application teardown.
     */
    SimulationSession& activeSession();

    /** @brief Whether the run is currently paused. */
    bool is_paused() const;

   private:
    /**
     * @brief Creates the GuiApp; private so a public re-init cannot destroy the live
     * ImGui/SFML contexts and rebuild them behind the solver's back.
     */
    void init();

    SimulationSession& session_;            ///< the session displayed at construction.
    ProjectDirective   project_;            ///< parsed --project directive.
    std::vector<std::string> boot_tokens_;  ///< original CLI tokens for import precedence.

// Without SFML (SFML_RENDER undefined) Gui::GuiApp is never defined, so a
// pimpl unique_ptr to it cannot be destroyed. Drop the member entirely; the
// headless PhoenixGUI is then just the session reference + no-op update().
#ifdef SFML_RENDER
    std::unique_ptr<Gui::GuiApp> impl_; ///< pimpl; only exists in a GUI build.
#endif
};

} // namespace PHOENIX
