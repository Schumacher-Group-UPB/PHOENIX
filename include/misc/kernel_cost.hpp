#pragma once

// Per-kernel cost model: how many bytes a launch must move and how many
// operations its compiled code contains.
//
// The peer of TimeIt (include/misc/timeit.hpp): TimeIt stores how LONG each
// kernel took, this stores what each kernel had to DO. Together they give an
// achieved bandwidth per kernel and a roofline for the whole step, which is the
// only way to tell "this kernel is slow" apart from "this kernel moves a lot of
// data and is already at the memory limit".
//
// Same threading contract as TimeIt: written by the solver thread during a
// launch, read by the GUI and the exporter through snapshot().

#include <cstdint>
#include <map>
#include <string>

namespace PHOENIX::KernelCostStore {

// Everything is PER LAUNCH of one kernel.
struct Cost {
    // ---- memory traffic (the number that predicts it/s) ----
    //
    // COMPULSORY traffic: the bytes the algorithm must move, derived from the
    // kernel's bound buffers and their resolved element types. Real DRAM traffic
    // can exceed this (a stencil re-reading halo cells that missed in L2) or
    // undercut it (L2 reuse across subgrids), so a bandwidth derived from it is
    // a LOWER bound on traffic and hence an UPPER bound on achievable speed.
    std::uint64_t read_bytes = 0;
    std::uint64_t write_bytes = 0;

    // ---- static instruction mix, counted from PTX / SPIR-V ----
    //
    // PER THREAD and PRE-OPTIMIZER: ptxas and the SPIR-V driver compiler both
    // re-optimize heavily, so these are for arithmetic intensity and relative
    // comparison between kernels, never absolute FLOP counts.
    std::uint64_t loads = 0;
    std::uint64_t stores = 0;
    std::uint64_t fp_ops = 0;
    std::uint64_t transcendentals = 0;

    // Threads the launch dispatched. The op counts above are PER THREAD, so
    // this is what turns them into a total: without it "ops per byte" would
    // divide a per-thread numerator by a whole-grid denominator and come out
    // meaningless.
    std::uint64_t elements = 0;

    // How many times this kernel runs in one solver step (once per subgrid, say).
    // Recorded by the timing drain, not by the launch: only the drain sees a
    // whole step. The roofline needs it to turn per-call bytes into per-step
    // bytes -- sample counts cannot stand in, because the plan and the eager
    // kernels are read back at different cadences.
    std::uint32_t launches_per_step = 0;

    std::uint64_t bytes() const {
        return read_bytes + write_bytes;
    }
};

// Records the cost of `name`. OVERWRITES rather than accumulates: the cost of a
// kernel is a property of its bindings and its compiled code, both fixed for a
// given configuration, so every launch reports the same value and the last one
// is as good as the first. (A re-record after a parameter change is exactly
// what should replace the old figure.)
void record( const std::string& name, const Cost& cost );

// Merges just the launches-per-step field, leaving the rest of the entry alone
// (it is measured by a different part of the system, at a different time).
void recordLaunchesPerStep( const std::string& name, std::uint32_t launches );

// Thread-safe copy, for the GUI and the exporter.
std::map<std::string, Cost> snapshot();

void clear();

// Achievable device bandwidth in GB/s, measured once by the bandwidth probe.
// 0 = not measured, which every consumer must treat as "report bytes, omit the
// percentages" rather than dividing by zero.
void setPeakBandwidthGBs( double gbs );
double peakBandwidthGBs();

} // namespace PHOENIX::KernelCostStore
