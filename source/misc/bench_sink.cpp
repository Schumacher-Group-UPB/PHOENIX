/**
 * @file bench_sink.cpp
 * @brief Storage for the per-thread benchmark sink pointer.
 */

#include "misc/bench_sink.hpp"

namespace PHOENIX::Bench {

namespace {
thread_local Sink* t_sink = nullptr; ///< Sink installed on the calling thread; nullptr when none.
}

Sink*& current() {
    return t_sink;
}

}
