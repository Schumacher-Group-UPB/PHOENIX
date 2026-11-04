#pragma once

#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"

/**
 * @file gui_mode.hpp
 * @brief GUI run mode: the interactive run (solver setup, GUI window, frame
 *        loop, benchmark auto-export, final summaries).
 *
 * main() only parses the command line and dispatches between this, the headless
 * harness and the benchmark modes.
 *
 * The implementation lives in source/gui_mode.cpp; it drives Solver through
 * SimulationSession (solver.hpp is host-compiler safe).
 */

namespace PHOENIX {
class SystemParameters;

/**
 * @brief Interactive run mode.
 */
namespace GuiMode {

/**
 * @brief Runs the simulation with the GUI attached, until the run reaches t_max
 *        or the window is closed, then performs the end-of-run
 *        exports/summaries.
 *
 * In a build without SFML this forwards to Harness::runSimulation so the binary
 * still links and still runs.
 *
 * @param system       the parsed run configuration.
 * @param project      the parsed `--project` directive (a GUI boot
 *                     `--project export` seeds the Setup's "Export at end").
 * @param boot_tokens  the original CLI tokens, used by the GUI to overlay
 *                     CLI>project precedence on a later Setup import.
 * @param auto_suffix  true (interactive default): give this GUI run its own
 *                     `<path>/run_NNN/` output folder. false (`--runs ... gui`):
 *                     write straight into `--path`, which the batch has already
 *                     made unique per spec line.
 * @return a process exit code.
 */
int run( SystemParameters& system, const ProjectDirective& project = {},
         const std::vector<std::string>& boot_tokens = {}, bool auto_suffix = true );

} // namespace GuiMode
} // namespace PHOENIX
