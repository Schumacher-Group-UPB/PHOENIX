#pragma once

#include <string>

/**
 * @file bench_sink.hpp
 * @brief Per-thread routing seam for kernel-launch benchmarking.
 */

namespace PHOENIX::Bench {

/**
 * @brief Receives begin/end notifications for each benchmarked kernel launch.
 *
 * The Solver installs itself as the current sink for the duration of one
 * iteration (on the solver thread). launch() below queries this sink so it works
 * in any class (Solver and DeviceMatrix methods), and any other thread (e.g. the
 * GUI) sees no sink — hence zero benchmarking overhead outside the solver step.
 */
struct Sink {
    /** @brief Virtual destructor. */
    virtual ~Sink() = default;

    /** @brief Called immediately before a kernel launch; @p name identifies the kernel. */
    virtual void begin( const std::string& name ) = 0;

    /** @brief Called immediately after the matching launch returns. */
    virtual void end() = 0;
};

/** @brief Returns a reference to the current thread's sink (nullptr when idle). */
Sink*& current();

/** @brief Whether a sink is installed on the calling thread. */
inline bool active() {
    return current() != nullptr;
}

/**
 * @brief Benchmarks one kernel launch.
 *
 * Runs @p fn with the sink's begin/end around it when benchmarking is active on
 * this thread, and calls it directly otherwise.
 *
 * @param name  kernel name handed to Sink::begin.
 * @param fn    the launch to time.
 */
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
