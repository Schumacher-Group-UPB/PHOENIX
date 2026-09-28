#pragma once

/**
 * @file output_worker.hpp
 * @brief Off-thread analysis worker (E1 subplan 05).
 *
 * The solver thread builds an AnalysisBatch (owned host snapshot + due entity
 * lists) under the display lock and submits it here. The worker runs the
 * O(N²) observable/topology/mode CPU passes without holding any lock, then
 * appends the results under the display lock via its handler. This keeps the
 * heavy host work off the solver's per-tick critical path while the device read
 * stays on the solver thread (the worker never touches the device).
 */

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

#include "analysis/analysis_engine.hpp"

namespace PHOENIX {

/**
 * @brief One background thread draining AnalysisBatch jobs.
 *
 * Lifecycle: setHandler() (before start) -> start() -> submit()... -> drain()
 * (finish pending work) -> stop() (join). Every method is safe to call without a
 * running worker; submit() returns false when there is none.
 */
class OutputAnalysisWorker {
   public:
    /** @brief Callback that computes and commits one batch (runs on the worker). */
    using Handler = std::function<void( Analysis::AnalysisBatch& )>;

    OutputAnalysisWorker() = default;
    ~OutputAnalysisWorker();

    OutputAnalysisWorker( const OutputAnalysisWorker& ) = delete;
    OutputAnalysisWorker& operator=( const OutputAnalysisWorker& ) = delete;

    /** @brief Install the compute+commit callback. Must be set before start(). */
    void setHandler( Handler handler );

    /** @brief Spawn the worker (idempotent). @p capacity bounds the pending queue count. */
    void start( std::size_t capacity = 64 );

    /**
     * @brief Queue one batch. When the queue is full the oldest pending batch is
     * coalesced (dropped) so the solver thread never blocks; an empty batch is
     * accepted and ignored. Returns false when no worker is running/stopping.
     */
    bool submit( Analysis::AnalysisBatch&& batch );

    /** @brief Block until every queued and in-flight batch has been handled. */
    void drain();

    /** @brief Drain remaining work, then join. Idempotent. */
    void stop();

    /** @brief Whether the worker thread is running. */
    bool running() const {
        return running_;
    }
    /** @brief Batches submitted (empty ones excluded). */
    std::uint64_t submitted() const {
        return submitted_.load( std::memory_order_relaxed );
    }
    /** @brief Batches handled (includes batches dropped at commit). */
    std::uint64_t completed() const {
        return completed_.load( std::memory_order_relaxed );
    }
    /** @brief Batches coalesced because the queue was full. */
    std::uint64_t dropped() const {
        return dropped_.load( std::memory_order_relaxed );
    }

   private:
    void run();

    Handler             handler_;                 ///< compute+commit callback
    std::thread         thread_;                  ///< the worker thread
    mutable std::mutex  mtx_;                     ///< guards the queue + flags
    std::condition_variable cv_;                  ///< work available / stop
    std::condition_variable idle_cv_;             ///< drain() completion
    std::deque<Analysis::AnalysisBatch> queue_;   ///< pending batches
    std::size_t         capacity_     = 64;       ///< queue count bound
    std::size_t         budget_       = 256u * 1024u * 1024u; ///< queue byte bound
    std::size_t         pending_bytes_ = 0;       ///< snapshot bytes currently queued
    bool                stopping_   = false;      ///< stop requested (drain then exit)
    std::atomic<bool>   running_{ false };        ///< thread alive
    bool                processing_ = false;      ///< handler currently executing
    bool                drop_logged_ = false;     ///< the one-time coalesce note was emitted

    std::atomic<std::uint64_t> submitted_{ 0 }; ///< see submitted()
    std::atomic<std::uint64_t> completed_{ 0 }; ///< see completed()
    std::atomic<std::uint64_t> dropped_{ 0 };   ///< see dropped()
};

} // namespace PHOENIX
