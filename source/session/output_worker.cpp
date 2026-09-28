#include "session/output_worker.hpp"

#include <exception>
#include <string>
#include <utility>

#include "misc/print.hpp"

namespace PHOENIX {

OutputAnalysisWorker::~OutputAnalysisWorker() {
    stop();
}

void OutputAnalysisWorker::setHandler( Handler handler ) {
    std::lock_guard<std::mutex> lk( mtx_ );
    handler_ = std::move( handler );
}

void OutputAnalysisWorker::start( std::size_t capacity ) {
    std::lock_guard<std::mutex> lk( mtx_ );
    if ( running_.load() ) return;
    capacity_ = capacity < 2 ? 2 : capacity;
    stopping_ = false;
    running_.store( true );
    thread_   = std::thread( &OutputAnalysisWorker::run, this );
}

bool OutputAnalysisWorker::submit( Analysis::AnalysisBatch&& batch ) {
    if ( batch.empty() ) return true;
    const std::size_t bytes = batch.snapshotBytes();
    std::lock_guard<std::mutex> lk( mtx_ );
    if ( !running_.load() || stopping_ ) return false;
    // The solver thread must never block on the worker: coalesce the oldest
    // pending samples (never the newest) until both the count and the byte
    // budgets admit this batch. Only happens when the analysis cadence outruns
    // the worker (e.g. an O(N²) track on every iteration); log it once and
    // report the total.
    while ( !queue_.empty() && ( queue_.size() >= capacity_ || pending_bytes_ + bytes > budget_ ) ) {
        pending_bytes_ -= queue_.front().snapshotBytes();
        queue_.pop_front();
        dropped_.fetch_add( 1, std::memory_order_relaxed );
        if ( !drop_logged_ ) {
            drop_logged_ = true;
            PHOENIX::print::info( "Output/analysis worker: analysis cadence outruns the worker; coalescing pending samples" );
        }
    }
    pending_bytes_ += bytes;
    submitted_.fetch_add( 1, std::memory_order_relaxed );
    queue_.push_back( std::move( batch ) );
    cv_.notify_one();
    return true;
}

void OutputAnalysisWorker::drain() {
    std::unique_lock<std::mutex> lk( mtx_ );
    idle_cv_.wait( lk, [&] { return queue_.empty() && !processing_; } );
}

void OutputAnalysisWorker::stop() {
    {
        std::lock_guard<std::mutex> lk( mtx_ );
        if ( !running_.load() ) return;
        stopping_ = true;
    }
    cv_.notify_all();
    if ( thread_.joinable() ) thread_.join();
    running_.store( false );
    stopping_ = false;
    pending_bytes_ = 0;
}

void OutputAnalysisWorker::run() {
    for ( ;; ) {
        Analysis::AnalysisBatch batch;
        {
            std::unique_lock<std::mutex> lk( mtx_ );
            cv_.wait( lk, [&] { return stopping_ || !queue_.empty(); } );
            if ( queue_.empty() ) break; // stopping_ requested with nothing left
            batch = std::move( queue_.front() );
            queue_.pop_front();
            pending_bytes_ -= batch.snapshotBytes();
            processing_ = true;
        }
        try {
            if ( handler_ ) handler_( batch );
        } catch ( const std::exception& e ) {
            PHOENIX::print::error( std::string( "Output/analysis worker exception: " ) + e.what() );
        } catch ( ... ) {
            PHOENIX::print::error( "Output/analysis worker exception: unknown" );
        }
        {
            std::lock_guard<std::mutex> lk( mtx_ );
            processing_ = false;
        }
        completed_.fetch_add( 1, std::memory_order_relaxed );
        idle_cv_.notify_all();
    }
    idle_cv_.notify_all();
}

} // namespace PHOENIX
