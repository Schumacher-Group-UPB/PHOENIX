#pragma once

/**
 * @file output_worker.hpp
 * @brief Off-thread worker for the analysis CPU passes.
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
 * @note Lifecycle: setHandler() before start(), then submit(), drain(), stop(). Every method is
 * safe without a running worker, and submit() returns false when there is none. The worker never
 * touches the device; only the host-side CPU passes run here.
 */
class OutputAnalysisWorker {
   public:
    /**
     * @brief Callback that computes and commits one batch (runs on the worker).
     */
    using Handler = std::function<void( Analysis::AnalysisBatch& )>;

    /**
     * @brief Creates a stopped worker; call start().
     */
    OutputAnalysisWorker() = default;
    /**
     * @brief Stops the worker and joins its thread.
     */
    ~OutputAnalysisWorker();

    /**
     * @brief Non-copyable: owns a thread and its queue.
     */
    OutputAnalysisWorker( const OutputAnalysisWorker& ) = delete;
    /**
     * @brief Non-copyable: owns a thread and its queue.
     * @return [OutputAnalysisWorker&] Reference to this worker (deleted).
     */
    OutputAnalysisWorker& operator=( const OutputAnalysisWorker& ) = delete;

    /**
     * @brief Installs the compute-and-commit callback; must be set before start().
     * @param[in] handler [Handler] Function invoked on the worker thread for each batch.
     */
    void setHandler( Handler handler );

    /**
     * @brief Spawns the worker thread, clamping the queue capacity to at least two.
     * @param[in] capacity [std::size_t] Maximum number of queued batches; values below two are raised to two.
     */
    void start( std::size_t capacity = 64 );

    /**
     * @brief Queues one batch, coalescing older ones to stay within the bounds.
     * The solver thread must never block on the worker, so an over-capacity or
     * over-budget submission drops the OLDEST pending sample, never the newest, until
     * both the count and the byte budgets admit the batch. That only happens when the
     * analysis cadence outruns the worker (an O(N^2) track on every iteration); the
     * note is logged once and `dropped()` carries the total.
     * @param[in] batch [Analysis::AnalysisBatch&&] Batch moved into the queue.
     * @return [bool] false when no worker is running or stopping. On a full queue the oldest pending
     * batch is coalesced so the solver thread never blocks; an empty batch is accepted and
     * ignored.
     */
    bool submit( Analysis::AnalysisBatch&& batch );

    /**
     * @brief Blocks until the queue is empty and no handler is executing.
     */
    void drain();

    /**
     * @brief Requests a stop and joins the thread.
     * The stop flag is set under the lock and then broadcast, so a worker already
     * waiting on `cv_` leaves the loop; a worker mid-handler exits only after it
     * finishes that batch, which is what makes stop() a drain-then-join.
     */
    void stop();

    /**
     * @brief Whether the worker thread is running.
     * @return [bool] true while the worker thread is alive.
     */
    bool running() const {
        return running_;
    }
    /**
     * @brief Batches submitted (empty ones excluded).
     * @return [std::uint64_t] Total number of batches accepted by submit().
     */
    std::uint64_t submitted() const {
        return submitted_.load( std::memory_order_relaxed );
    }
    /**
     * @brief Batches handled (includes batches dropped at commit).
     * @return [std::uint64_t] Total number of batches the handler has finished.
     */
    std::uint64_t completed() const {
        return completed_.load( std::memory_order_relaxed );
    }
    /**
     * @brief Batches coalesced because the queue was full.
     * @return [std::uint64_t] Total number of batches dropped to keep the queue within its bounds.
     */
    std::uint64_t dropped() const {
        return dropped_.load( std::memory_order_relaxed );
    }

   private:
    /**
     * @brief Worker loop: pops one batch, runs the handler, reports idle.
     */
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

}
