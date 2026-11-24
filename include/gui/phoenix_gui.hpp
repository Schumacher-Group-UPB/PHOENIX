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
 * The implementation sits behind a pimpl so main.cpp pulls in no SFML or ImGui
 * headers. Without SFML_RENDER or with `--disableRender` no implementation is
 * created and update() returns true immediately, so the solver runs headless.
 */
/**
 * @brief Facade that owns the GUI application behind a pimpl and drives it from the solver loop.
 */
class PhoenixGUI {
   public:
    /**
     * @brief Constructs the facade over a session.
     *
     * Takes the session rather than the solver: the session always exists, while
     * its solver is optional. Everything the GUI needs unconditionally — the
     * parameter set — comes off the session.
     * @param[in,out] session [SimulationSession&] Simulation session the GUI observes and controls; must outlive the facade.
     * @param[in] project [const ProjectDirective&] The parsed `--project` directive, so the GUI can seed the
     *        Setup "Export at end" option.
     * @param[in] boot_tokens [const std::vector<std::string>&] The original CLI tokens, used to replay CLI over project
     *        precedence on a later import.
     */
    explicit PhoenixGUI( SimulationSession& session,
                         const ProjectDirective& project = {},
                         const std::vector<std::string>& boot_tokens = {} );
    /**
     * @brief Destructor; tears down the GUI implementation.
     */
    ~PhoenixGUI();

    /**
     * @brief Non-copyable and non-movable: holds a session reference plus a pimpl.
     */
    PhoenixGUI( const PhoenixGUI& ) = delete;
    /**
     * @brief Non-copyable and non-movable: holds a session reference plus a pimpl.
     */
    PhoenixGUI& operator=( const PhoenixGUI& ) = delete;
    /**
     * @brief Non-copyable and non-movable: holds a session reference plus a pimpl.
     */
    PhoenixGUI( PhoenixGUI&& ) = delete;
    /**
     * @brief Non-copyable and non-movable: holds a session reference plus a pimpl.
     */
    PhoenixGUI& operator=( PhoenixGUI&& ) = delete;

    /**
     * @brief Per-frame entry point driven by the main loop.
     * The GUI owns the run lifecycle — it can Launch and Stop a session — so it,
     * not the caller, knows which SolverThreadState is current and which display
     * values to read; an externally supplied one would dangle after a Launch.
     * [[nodiscard]] because ignoring the result keeps the solver running with a
     * closed GUI.
     * @return [bool] false when the window was closed and the application should shut
     *         down.
     */
    [[nodiscard]] bool update();

    /**
     * @brief The session currently displayed.
     *
     * Not necessarily the one this facade was constructed with: a Launch builds a
     * new one, owned by the GUI.
     * @return [SimulationSession&] The session the run mode uses for its end-of-application teardown.
     */
    SimulationSession& activeSession();

    /**
     * @brief Always false: there is no GUI-owned run to pause.
     * @return [bool] Always false.
     */
    bool is_paused() const;

    /**
     * @brief Process exit code the run should report.
     * @return [int] 0 normally; 1 when a `--screenshot ... exit` capture wrote nothing or failed to write a file. Always 0 without a GUI.
     */
    int exitCode() const;

   private:
    /**
     * @brief Creates the GuiApp; private so a public re-init cannot destroy the live
     * ImGui/SFML contexts and rebuild them behind the solver's back.
     */
    void init();

    SimulationSession& session_;            ///< the session displayed at construction.
    ProjectDirective   project_;            ///< parsed --project directive.
    std::vector<std::string> boot_tokens_;  ///< original CLI tokens for import precedence.

#ifdef SFML_RENDER
    std::unique_ptr<Gui::GuiApp> impl_; ///< pimpl; only exists in a GUI build: otherwise Gui::GuiApp is an incomplete type with no destructor, so a unique_ptr to it cannot be destroyed.
#endif
};

}
