#pragma once

#ifdef SFML_RENDER

#include <deque>
#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
class Envelope;
}

namespace PHOENIX::Gui {

struct GuiContext;
class SolverControl;

// Temporal envelope amplitude history (|env|, Re, Im summed over groups),
// one entry per active envelope type (pump / pulse / potential).
struct EnvelopeHistory {
    std::string       label;
    std::deque<float> times;
    std::deque<float> values;    // |temporal_envelope| (abs) summed over groups
    std::deque<float> values_re; // Re(temporal_envelope) summed over groups
    std::deque<float> values_im; // Im(temporal_envelope) summed over groups
    static constexpr int kMaxHist = 1024;
    int hist_window = kMaxHist; // how many samples to show (slider-controlled)
};

class EnvelopeHistorySet {
   public:
    std::vector<EnvelopeHistory> histories;

    // Create one history per envelope type active in this simulation.
    void build( SystemParameters& sys );

    // Record the current temporal envelope amplitudes. Reads the solver-thread
    // written temporal_envelope under the display lock (see sample()).
    void sample( SystemParameters& sys, SolverControl& ctl );
};

// "Envelope Temporal" window: per-envelope amplitude plots with now-cursor.
class EnvelopePlotWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
