#pragma once

// Per-matrix summary statistics and envelope temporal sums for PHOENIX::Analysis.
//
// Extracted from the GUI's "Overview" window (overview_window.cpp):
// MatrixStatsSeries::sample and EnvelopeHistorySet::sample. GUI-independent: no
// ImGui, no registry, no display lock — the caller supplies host data pointers
// and the resulting stat frame is plain POD.

#include <deque>
#include <string>
#include <vector>
#include "core/types.hpp"

namespace PHOENIX::Analysis {

// One sampled statistics frame for a single matrix.
struct MatrixStatsFrame {
    bool  valid   = false; // no data visited
    double max_abs  = 0.0; // max |z|
    double max_abs2 = 0.0; // max |z|²
    double min_re = 0.0, max_re = 0.0; // Re range
    double min_im = 0.0, max_im = 0.0; // Im range
    double mean_abs = 0.0;             // mean |z|
};

// Strided scan of a host matrix (so big grids stay cheap, ~128² samples per
// matrix). `complex_data` XOR `real_data` must be non-null. Fills `out`; returns
// false when nothing was visited (empty / all-skipped).
bool scanMatrixStats( const Type::complex* complex_data, const Type::real* real_data,
                      size_t n, MatrixStatsFrame& out );

// Sum of a temporal envelope's |v|, Re(v) and Im(v) over all groups (abs is the
// vector magnitude; re/im are the summed components). Used for the envelope
// history readout.
void envelopeSums( const Type::complex* temporal, size_t n,
                   float* out_abs, float* out_re, float* out_im );

// FIFO ring of the sampled stats for one matrix (the headless/analysis snapshot
// of Gui::MatrixStatsEntry, minus the display-only label).
struct MatrixStatsSeries {
    std::string matrix;
    static constexpr int kMaxHist = 512;
    std::deque<float> times, max_abs, max_abs2, min_re, max_re, min_im, max_im, mean_abs;

    void push( float t, const MatrixStatsFrame& f );
    bool hasData() const { return !times.empty(); }
    void trimTo( int cap );
    void clear();
};

} // namespace PHOENIX::Analysis
