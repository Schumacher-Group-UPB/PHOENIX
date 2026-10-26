#pragma once

/**
 * @file run_manifest.hpp
 * @brief The per-run `manifest.json` sidecar (M6.6).
 *
 * A small, additive provenance file written into the RUN's output directory
 * (`<--path>/manifest.json`, or `run_NNN/manifest.json` when the run mode
 * suffixes per launch). It is deliberately distinct from the `.phoenix`
 * archive's internal `manifest.json` member (A2-owned): this is a plain sidecar
 * so a Python/HPC consumer (pyphoenix `RunResult`) can read the resolved
 * backend/device/precision/grid/iterator/system and the outputs actually written
 * WITHOUT opening the archive or reverse-parsing the runstring.
 *
 * Written once at solver init (identity: backend/device/precision/grid/system,
 * plus the canonical `runstring`) and refreshed once at finish (outputs:
 * matrices/scalars/analysis/history).
 *
 * Host-only and backend-neutral. `nlohmann::json` is kept out of this header so
 * that includers (the session) do not pull it in.
 */

#include <string>

namespace PHOENIX {

class SystemParameters;
class Solver;

namespace RunManifest {

/**
 * @brief Write (or refresh) `<dir>/manifest.json`.
 *
 * @param system   the resolved run configuration.
 * @param solver   the live solver, or nullptr at init-identity time (the solver
 *                 exists by the time the init write runs, but null is tolerated
 *                 and simply leaves the scalar/output lists empty).
 * @param dir      the run's output directory (trailing separator optional).
 * @param final    false = init identity; true = finish, after the outputs were
 *                 written (populates outputs.*).
 * @return true on success; false (best-effort, non-fatal) on an unwritable path.
 */
bool writeRunManifest( const SystemParameters& system, const Solver* solver,
                       const std::string& dir, bool final );

} // namespace RunManifest

} // namespace PHOENIX
