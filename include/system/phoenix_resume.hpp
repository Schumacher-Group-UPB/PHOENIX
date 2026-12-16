#pragma once

/**
 * @file phoenix_resume.hpp
 * @brief Applying a loaded `.phoenix` project onto a live session, and gathering save data
 * from one.
 */

#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX {

class SimulationSession;

/**
 * @brief Loads @p directive's project file and applies it to @p session.
 * @param[in,out] session [SimulationSession&] Session that receives the restored configuration, clock, RNG position and matrices.
 * @param[in] directive [const ProjectDirective&] Import directive naming the file, replay flag and excluded members.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @param[in,out] log [std::vector<std::string>*] When non-null, receives human-readable status lines instead of writing to
 * std::cout.
 * @return [bool] false, with @p err set, on any failure; a resume never half-applies.
 * @note Resume restores the clock, RNG position and matrices; replay recomputes from t=0.
 * `directive.exclude` gates each member.
 */
bool applyLoadedProject( SimulationSession& session, const ProjectDirective& directive, std::string& err,
                         std::vector<std::string>* log = nullptr );

/**
 * @brief Same as applyLoadedProject, but the project is already loaded.
 * The embedded system text is validated before anything is applied. A saved grid
 * that differs from this run's is interpolated into the current grid, which is a
 * physical-equivalence restore, not a bit-exact one. A saved RNG engine that
 * differs from the run's is reported and the stream left alone. After the matrices, the refinement-zone
 * level cores of the project are written into the levels of a zoned run (Solver::applyLevelCores()); cores
 * written for other zones than the run's, or for a run without zones, are refused with @p err set (the clock
 * and RNG are already restored then, so the caller abandons the run), a project without cores re-interpolates
 * the levels from the restored base with a warning, and a grid conversion drops the cores the same way.
 * @param[in,out] session [SimulationSession&] Session that receives the restored state.
 * @param[in,out] project [PhoenixLoadData&] Loaded project; its payload is converted in place on a grid mismatch.
 * @param[in] directive [const ProjectDirective&] Import directive carrying the replay flag and excluded members.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @param[in,out] log [std::vector<std::string>*] Optional sink for status lines.
 * @return [bool] false with @p err set on any failure; the session is then untouched.
 * @note Lets a caller restore layout, snapshots and timeline from one read and then reuse
 * the same state/matrix path the CLI takes. A grid mismatch converts the payload in place.
 */
bool applyLoadedProjectData( SimulationSession& session, PhoenixLoadData& project,
                             const ProjectDirective& directive, std::string& err,
                             std::vector<std::string>* log = nullptr );

/**
 * @brief Gather the run configuration and, per profile, the live clock/RNG position and
 * matrices into a PhoenixSaveData.
 * The gathered matrix set mirrors `Solver::outputMatrices()` so the archive
 * reproduces the on-disk output set: every active, guard-allowed slot selected
 * by `--output`, plus FFT scratch when its filter is scheduled, skipping a
 * scratch that was never allocated. A run with refinement zones also gets the owner cores of every refined
 * level (Solver::captureLevelCores()), except for the config-only profile. `err` is currently unused.
 * @param[in,out] session [SimulationSession&] Session whose configuration, clock, RNG and matrices are captured.
 * @param[in] profile [PhoenixProfile] Profile selecting which parts are gathered.
 * @param[in,out] data [PhoenixSaveData&] Receives the gathered save data.
 * @param[in,out] err [std::string&] Reserved for failure messages; currently unused.
 * @return [bool] true when the data was gathered.
 * @note `ConfigOnly` yields no state or matrices; GUI-only members are attached by the
 * caller when the profile is `Full`.
 */
bool buildProjectSaveData( SimulationSession& session, PhoenixProfile profile, PhoenixSaveData& data,
                           std::string& err );

/**
 * @brief Human-readable line diff between an imported project's config and the current one.
 * @param[in] project_runstring [const std::string&] Runstring stored in the imported project.
 * @param[in] current_runstring [const std::string&] Runstring of the current session.
 * @return [std::vector<std::string>] One `"key: current  (was project)"` line per differing parameter.
 */
std::vector<std::string> buildProjectDiff( const std::string& project_runstring,
                                           const std::string& current_runstring );

}

