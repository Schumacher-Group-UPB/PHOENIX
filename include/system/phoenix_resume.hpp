#pragma once

/**
 * @file phoenix_resume.hpp
 * @brief Applying a loaded `.phoenix` project onto a live session, and gathering
 *        save data from one.
 */

#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX {

class SimulationSession;

/**
 * @brief Apply a loaded .phoenix project onto a live (already-initialized)
 *        session.
 *
 * Modes:
 *   - resume (default): restore the clock, the RNG stream position and the
 *     wavefunction/reservoir matrices so the run continues;
 *   - replay: recompute from t=0 (the config was already applied via the CLI
 *     precedence path); load the embedded timeline if present.
 *
 * Respects `directive.exclude` ("matrices" / "state" / "params"). Returns false
 * + sets `err` on any failure (a resume must never half-apply).
 *
 * @param log  when non-null, receives human-readable status lines (e.g. a
 *             grid-mismatch conversion notice) instead of std::cout — so the GUI
 *             can surface them as notifications while the headless path keeps
 *             printing to the console.
 */
bool applyLoadedProject( SimulationSession& session, const ProjectDirective& directive, std::string& err,
                         std::vector<std::string>* log = nullptr );

/**
 * @brief Same as applyLoadedProject, but the project is ALREADY loaded.
 *
 * The GUI reads the file once so it can also restore layout/snapshots/timeline,
 * then reuses this for the state/matrix restore — the same session restore path
 * the GUI shares with the CLI. `directive.exclude` continues to gate each member.
 * `project` is mutable: a grid mismatch triggers convert-on-mismatch, which
 * resizes the matrix payload in place (physical equivalence).
 */
bool applyLoadedProjectData( SimulationSession& session, PhoenixLoadData& project,
                             const ProjectDirective& directive, std::string& err,
                             std::vector<std::string>* log = nullptr );

/**
 * @brief Gather run configuration + (per profile) the live clock/RNG position
 *        and the physical wavefunction/reservoir matrices into a PhoenixSaveData.
 *
 * ConfigOnly yields no state/matrices; ConfigState/Full gather them (matrices
 * only when a solver exists). GUI-only members (layout/snapshots/timeline) are
 * attached by the caller when the profile is Full.
 */
bool buildProjectSaveData( SimulationSession& session, PhoenixProfile profile, PhoenixSaveData& data,
                           std::string& err );

/**
 * @brief Human-readable line diff between an imported project's config and the
 *        current configuration, for the Setup screen's "what is imported / what
 *        changed" panel.
 *
 * Returns one `"key: current  (was project)"` line per parameter that differs
 * (or is only in one of the two). Used purely for display; the actual precedence
 * is applied by applyLoadedProjectData + the caller's runstring composition.
 */
std::vector<std::string> buildProjectDiff( const std::string& project_runstring,
                                           const std::string& current_runstring );

} // namespace PHOENIX
