#pragma once

/**
 * @file run_manifest.hpp
 * @brief The per-run `manifest.json` sidecar.
 *
 * Written into the run's output directory, distinct from the `.phoenix` archive's own
 * `manifest.json` member. Refreshed once at solver init and once at finish.
 */

#include <string>

namespace PHOENIX {

class SystemParameters;
class Solver;
struct RunSummary;

namespace RunManifest {

/**
 * @brief Builds the sidecar document and writes it into `dir`.
 * @param[in] system [const SystemParameters&] System whose configuration, grid and output plan are recorded.
 * @param[in] solver [const Solver*] The live solver, or null at init-identity time, which leaves the
 * scalar and output lists empty.
 * @param[in] dir [const std::string&] Output directory that receives the manifest file.
 * @param[in] final [bool] false writes the init identity; true writes the finish state after the
 * outputs exist. A run with refinement zones also records the zone list (`zones`) and, in the final manifest, the
 * patch files found in the output directory (`outputs.patches`).
 * @param[in] summary [const RunSummary*] End-of-run figures written as the `summary` object of the final manifest; ignored for the init identity and when null.
 * @return [bool] false on an unwritable path; the write is best-effort and non-fatal.
 */
bool writeRunManifest( const SystemParameters& system, const Solver* solver,
                       const std::string& dir, bool final, const RunSummary* summary = nullptr );

}

}

