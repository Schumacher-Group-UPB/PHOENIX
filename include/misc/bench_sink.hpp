#pragma once

#include <string>

/**
 * @file bench_sink.hpp
 * @brief Per-thread routing seam for kernel-launch benchmarking.
 */

namespace PHOENIX::Bench {

/**
 * @brief Receives begin/end notifications for each benchmarked kernel launch.
 * @note The Solver installs itself as the sink for the duration of one iteration on the solver
 * thread, so any other thread sees no sink and pays no benchmarking overhead.
 */
struct Sink {
    /**
     * @brief Virtual destructor.
     */
    virtual ~Sink() = default;

    /**
     * @brief Called immediately before a kernel launch; @p name identifies the kernel.
     * @param[in] name [const std::string&] Kernel label, the same string later used as the timing key.
     */
    virtual void begin( const std::string& name ) = 0;

    /**
     * @brief Called immediately after the matching launch returns.
     */
    virtual void end() = 0;
};

/**
 * @brief Returns a reference to the current thread's sink (nullptr when idle).
 * Thread-local storage keeps benchmarking invisible to and free for other threads.
 * @return [Sink*&] Reference to the thread-local sink pointer; assigning through it installs or removes the sink.
 */
Sink*& current();

/**
 * @brief Whether a sink is installed on the calling thread.
 * @return [bool] True when current() is not nullptr.
 */
inline bool active() {
    return current() != nullptr;
}

template <class F>
/**
 * @brief Benchmarks one kernel launch.
 * @tparam F Callable type of the launch; invoked exactly once with no arguments.
 * @param[in] name [const char*] Kernel name handed to Sink::begin.
 * @param[in] fn [F&&] The launch to time; called directly when benchmarking is inactive.
 */
inline void launch( const char* name, F&& fn ) {
    if ( active() ) {
        current()->begin( name );
        fn();
        current()->end();
    } else {
        fn();
    }
}

}
