#ifdef SFML_RENDER

#include "gui/core/gui_context.hpp"

#include "session/simulation_session.hpp"
#include "solver/solver.hpp"

namespace PHOENIX::Gui {

// Out-of-line so gui_context.hpp only has to forward-declare SimulationSession,
// Solver and SystemParameters — the header is included by every window and must
// stay free of solver/session definitions.
SystemParameters& GuiContext::system() { return session->system(); }
const SystemParameters& GuiContext::system() const { return session->system(); }

bool GuiContext::hasSolver() const { return session->hasSolver(); }
Solver& GuiContext::solver() { return *session->solver(); }
Solver* GuiContext::solverOrNull() { return session->solver(); }

PHOENIX::Analysis::AnalysisEngine* GuiContext::analysisEngine() {
    return session ? session->analysisEngine() : nullptr;
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
