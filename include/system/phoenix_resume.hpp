#pragma once

#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX {

class SimulationSession;

// Apply a loaded .phoenix project onto a live (already-initialized) session.
//   resume (default): restore the clock, the RNG stream position and the
//                     wavefunction/reservoir matrices so the run continues.
//   replay:           recompute from t=0 (the config was already applied via the
//                     CLI precedence path); load the embedded timeline if present.
// Respects directive.exclude ("matrices" / "params"). Returns false + sets `err`
// on any failure (a resume must never half-apply).
bool applyLoadedProject( SimulationSession& session, const LoadDirective& directive, std::string& err );

// Gather the end-run state (config + clock + RNG position + live matrices) into
// a PhoenixSaveData for the default end-of-run `.phoenix` write (D-A2-9).
bool buildEndRunSaveData( SimulationSession& session, PhoenixSaveData& data, std::string& err );

} // namespace PHOENIX
