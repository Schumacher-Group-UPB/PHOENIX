#pragma once

// Standard simulation harness: the regular HEADLESS run (solver setup, worker
// thread, benchmark auto-export, final summaries). The interactive counterpart
// is PHOENIX::GuiMode::run (include/gui_mode.hpp). main() only parses the
// command line and dispatches between these and the benchmark harnesses.
//
// The implementation lives in source/harness.cpp; it drives Solver
// (solver.hpp is host-compiler safe).

namespace PHOENIX {
class SystemParameters;
struct ProjectDirective;

namespace Harness {

// Runs the simulation to completion and performs the end-of-run
// exports/summaries. Returns a process exit code. `project` is the parsed
// `--project import|export` directive (a default-constructed ProjectDirective
// when there is none): an IMPORT restores a .phoenix after the solver is
// initialized; an EXPORT (or the default) writes one at end-of-run (D-A2-7/D-A2-9).
int runSimulation( SystemParameters& system, const ProjectDirective& project );

} // namespace Harness
} // namespace PHOENIX
