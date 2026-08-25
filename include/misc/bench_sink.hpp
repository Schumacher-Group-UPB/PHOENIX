#pragma once

#include <string>

namespace PHOENIX::Bench {

// Per-thread routing for the kernel-launch benchmarking macros.
//
// The Solver installs itself as the current sink for the duration of one
// iteration (solver thread). The CALL_SUBGRID_KERNEL / CALL_FULL_KERNEL macros
// query this sink so they work in ANY class (Solver AND DeviceMatrix methods),
// and any other thread (e.g. the GUI) sees no sink -> zero benchmarking
// overhead outside the solver step.
struct Sink {
    virtual ~Sink() = default;
    virtual void begin( const std::string& name ) = 0;
    virtual void end() = 0;
};

// Returns a reference to the current thread's sink (nullptr when idle).
Sink*& current();

inline bool active() {
    return current() != nullptr;
}

} // namespace PHOENIX::Bench
