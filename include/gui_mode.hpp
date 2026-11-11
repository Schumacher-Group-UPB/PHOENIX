#pragma once

#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"

/**
 * @file gui_mode.hpp
 * @brief GUI run mode: the interactive run (solver setup, GUI window, frame loop,
 * benchmark auto-export, final summaries).
 */

namespace PHOENIX {
class SystemParameters;

/**
 * @brief Interactive run mode.
 */
namespace GuiMode {

/**
 * @brief Runs the simulation with the GUI attached, until t_max or the window is
 * closed, then performs the end-of-run exports and summaries.
 * @param[in,out] system [SystemParameters&] the parsed run configuration.
 * @param[in] project [const ProjectDirective&] the parsed `--project` directive (a GUI boot `--project export` seeds
 * the Setup's "Export at end").
 * @param[in] boot_tokens [const std::vector<std::string>&] the original CLI tokens, used to overlay CLI>project precedence on
 * a later Setup import.
 * @param[in] auto_suffix [bool] true (interactive default): give this GUI run its own
 * `<path>/run_NNN/` output folder. false (`--runs ... gui`): write straight into
 * `--path`, already made unique per spec line by the batch.
 * @return [int] a process exit code.
 * @note In a build without SFML this forwards to Harness::runSimulation so the binary
 * still links and still runs.
 * @note The frame loop binds the device to itself before every frame
 * (Compute::Device::bindCurrentThread): the envelope/matrix reconcile paths compile and launch
 * kernels from here, and CUDA's driver API only finds the context that is current on the
 * calling thread. It is one cuCtxGetCurrent once the thread is bound.
 * @note A frame that throws is reported and the loop stops, so the normal teardown below still
 * halts and finishes the run. Letting the exception escape would unwind out of main and leave
 * the run's output half written.
 * @note The symbol stays defined in every build so no dispatch site needs an #ifdef.
 */
int run( SystemParameters& system, const ProjectDirective& project = {},
         const std::vector<std::string>& boot_tokens = {}, bool auto_suffix = true );

}
}
