#include "misc/bench_sink.hpp"

namespace PHOENIX::Bench {

namespace {
thread_local Sink* t_sink = nullptr;
}

Sink*& current() {
    return t_sink;
}

} // namespace PHOENIX::Bench
