#pragma once

#include <functional>

namespace PHOENIX {

// Backend abstraction for the execution-plan submission primitive (I-6 / A3).
// The coarse verbs here are plan-level: record once, replay per iteration,
// re-record on invalidation. The per-kernel RK step verbs are templated (the
// Butcher weights are compile-time template arguments) and therefore live on
// the concrete per-backend dispatcher (see backend/cuda/dispatcher_cuda.hpp).
class Dispatcher {
   public:
    // Submits the per-iteration kernel sequence (the RK step content). Executed
    // once per subgrid during recording; on replay the recorded plan runs.
    using SequenceContent = std::function<void()>;

    virtual ~Dispatcher() = default;

    // Record `content` as an execution plan and submit it. Re-records when the
    // plan is invalidated (parameters_are_dirty) or must be bypassed
    // (benchmarking active). O(1) virtual dispatch per iteration; no per-kernel
    // virtual dispatch.
    virtual void solverSequence( bool with_graph, const SequenceContent& content ) = 0;

    // Invalidate the recorded plan; the next solverSequence re-records.
    virtual void invalidate() = 0;
};

} // namespace PHOENIX
