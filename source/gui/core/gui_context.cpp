/**
 * @file gui_context.cpp
 * @brief Out-of-line accessors that keep gui_context.hpp free of solver and session definitions.
 */

#ifdef SFML_RENDER

#include "gui/core/gui_context.hpp"

#include "session/simulation_session.hpp"
#include "solver/solver.hpp"

namespace PHOENIX::Gui {

SystemParameters& GuiContext::system() { return session->system(); }
const SystemParameters& GuiContext::system() const { return session->system(); }

bool GuiContext::hasSolver() const { return session->hasSolver(); }
Solver& GuiContext::solver() { return *session->solver(); }
Solver* GuiContext::solverOrNull() { return session->solver(); }

PHOENIX::Analysis::AnalysisEngine* GuiContext::analysisEngine() {
    return session ? session->analysisEngine() : nullptr;
}

void GuiContext::syncAnalysisSpecs() {
    if ( session ) session->syncAnalysisSpecs();
}

}

#endif
