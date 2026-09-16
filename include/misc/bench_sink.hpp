#pragma once

#include <string>

namespace PHOENIX::Bench {

// Per-thread routing for kernel-launch benchmarking.
//
// The Solver installs itself as the current sink for the duration of one
// iteration (solver thread). launch() below queries this sink so it works in ANY
// class (Solver AND DeviceMatrix methods), and any other thread (e.g. the GUI)
// sees no sink -> zero benchmarking overhead outside the solver step.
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

// Benchmarks one kernel launch: runs `fn` with the sink's begin/end around it
// when benchmarking is active, and directly otherwise.
//
// This is the single wrapper that replaced the byte-identical
// CALL_SUBGRID_KERNEL / CALL_FULL_KERNEL macros. Those wrapped a `<<<>>>`
// launch, which is why they were macros; a lambda carrying the launch works
// just as well and lives here, in the general benchmarking header, instead of
// in a CUDA-only macro file.
template <class F>
inline void launch( const char* name, F&& fn ) {
    if ( active() ) {
        current()->begin( name );
        fn();
        current()->end();
    } else {
        fn();
    }
}

} // namespace PHOENIX::Bench
