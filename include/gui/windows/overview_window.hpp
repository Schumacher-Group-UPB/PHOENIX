#pragma once

#ifdef SFML_RENDER

#include <deque>
#include <string>
#include <vector>

#include "gui/panels/matrix_panel_state.hpp"

namespace PHOENIX {
class SystemParameters;
class Envelope;
}

namespace PHOENIX::Gui {

struct GuiContext;
class SolverControl;

// Temporal envelope amplitude history (|env|, Re, Im summed over groups),
// one entry per active envelope type (pump / pulse / potential). Formerly the
// model behind the "Envelope Temporal" window; now feeds the Overview window.
struct EnvelopeHistory {
    std::string       label;
    std::deque<float> times;
    std::deque<float> values;    // |temporal_envelope| (abs) summed over groups
    std::deque<float> values_re; // Re(temporal_envelope) summed over groups
    std::deque<float> values_im; // Im(temporal_envelope) summed over groups
    int hist_window = 1024; // how many samples to show (slider-controlled; cap is on the set)
};

class EnvelopeHistorySet {
   public:
    std::vector<EnvelopeHistory> histories;

    // Shared ring-buffer capacity for every envelope history (D-A2-17). The
    // per-history `hist_window` is the display window only — a distinct feature
    // — so the user can raise the retained depth without changing what is shown.
    // No hard ceiling: bounded only by memory / the int range.
    int max_hist = 1024;

    // Create one history per envelope type active in this simulation.
    void build( SystemParameters& sys );

    // Record the current temporal envelope amplitudes. Reads the solver-thread
    // written temporal_envelope under the display lock (see sample()).
    void sample( SystemParameters& sys, SolverControl& ctl );

    // Trim every history's deques to `cap` (immediate buffer shrink — a paused
    // solver would otherwise keep the oversized deques until the next push).
    void trimTo( int cap );
};

// Per-matrix min/max/mean stats, sampled from the synced host mirrors. One
// entry per MatrixRegistry row (labels kept in step with the registry), values
// FIFO-ringed so the Overview window can show both the current value and a
// short history.
struct MatrixStatsEntry {
    std::string       label;
    std::deque<float> times;
    std::deque<float> max_abs;   // max |z|
    std::deque<float> max_abs2;  // max |z|^2
    std::deque<float> min_re, max_re;
    std::deque<float> min_im, max_im;
    std::deque<float> mean_abs;  // mean |z|
    static constexpr int kMaxHist = 512;
};

class MatrixStatsSeries {
   public:
    // (Re)create one entry per registry row. Called on session launch, after
    // MatrixRegistry::build().
    void rebuild( GuiContext& ctx );

    // Record the current min/max/mean for every available matrix under the
    // display lock, at a bounded cadence and a bounded (strided) scan.
    void sample( GuiContext& ctx );

    std::vector<MatrixStatsEntry> entries;

   private:
    static constexpr int kSampleEvery = 2; // frames between scans
    int                  counter_ = 0;
};

// "Overview" window: the merged Plots + Envelope Temporal windows, plus a
// max/min/mean readout for every available matrix.
class OverviewWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    void renderEnvelopes( GuiContext& ctx );
    void renderPanels( GuiContext& ctx );
    void renderMatrices( GuiContext& ctx );

    int   hist_window_ = MatrixPanel::kMaxHist; // panel-history window slider
    bool  show_matrix_history_ = false;         // per-matrix history mini-plots
    float matrix_hist_window_ = 128.f;          // samples per matrix mini-plot
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
