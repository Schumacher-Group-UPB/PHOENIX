/**
 * @file kernel_compile_workers.cpp
 * @brief The asynchronous compile path of KernelRuntime: worker pool, queue, install and stall policy.
 *
 * Backend-neutral: the compile itself, the worker thread binding and the toolchain probe are the
 * backend's virtuals. Everything here except the compile call is guarded by async_mutex_.
 */

#include "backend/kernel_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "dsl/jit_cache.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Milliseconds elapsed since @p start.
 * @param[in] start [std::chrono::steady_clock::time_point] The reference instant.
 * @return [long long] Whole milliseconds between @p start and now.
 */
long long msSince( std::chrono::steady_clock::time_point start ) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start ).count();
}

/**
 * @brief Prints an informational note in the secondary style.
 * @param[in] msg [const std::string&] The note text.
 */
void printNote( const std::string& msg ) {
    PHOENIX::print::info( msg, PHOENIX::print::Style::Secondary );
}

/**
 * @brief Builds the queue entry for one emitted kernel from the run's current JIT settings.
 * @param[in] system [const SystemParameters&] The run's parameters: bake mode, debug dumps and verbosity.
 * @param[in] key [const KernelKey&] The codegen key of the kernel.
 * @param[in,out] em [EmittedKernel&] The emission; its kernel is moved into the request.
 * @return [AsyncRequest] The request, ready to push on the queue.
 */
AsyncRequest makeRequest( const SystemParameters& system, const KernelKey& key, EmittedKernel& em ) {
    return AsyncRequest{ em.full_key, em.family_geo,
                         system.bake_parameters,
                         system.jit.debug.dump_kernels && system.jit.debug.dump_cuda,
                         system.jit.debug.dump_kernels && system.jit.debug.dump_asm,
                         system.jit.verbose,
                         key, std::move( em.meta ) };
}

}

void KernelRuntime::startWorkers() {
    probeToolchain( toolchain_ );

    const auto& jit_cfg = solverSystem( solver_ ).jit;
    if ( !jit_cfg.no_cache ) {
        cache_ = jit_cfg.cache_dir.empty() ? std::make_unique<DSL::JitCache>()
                                           : std::make_unique<DSL::JitCache>( jit_cfg.cache_dir );
        cache_->setBypassLoad( jit_cfg.always_recompile );
    }

    const int worker_count = std::max(
        1, jit_cfg.workers > 0 ? jit_cfg.workers : int( solverSystem( solver_ ).omp_max_threads ) );
    for ( int i = 0; i < worker_count; ++i ) {
        DSL::JitToolchain tool = toolchain_;
        tool.work_dir = ( std::filesystem::path( work_base_ ) / ( "w" + std::to_string( i ) ) ).string();
        std::filesystem::create_directories( tool.work_dir );
        workers_.emplace_back( [this, tool] { workerMain( tool ); } );
    }
}

void KernelRuntime::stopWorkers() {
    {
        std::lock_guard<std::mutex> lk( async_mutex_ );
        async_stop_ = true;
    }
    async_cv_.notify_all();
    for ( auto& w : workers_ )
        if ( w.joinable() ) w.join();
    workers_.clear();
}

void KernelRuntime::waitAllCompiles() {
    std::unique_lock<std::mutex> lk( async_mutex_ );
    async_cv_.wait( lk, [&] {
        return async_stop_ || ( async_queue_.empty() && async_inflight_.empty() );
    } );
}

bool KernelRuntime::compileQueueIdle() const {
    std::lock_guard<std::mutex> lk( async_mutex_ );
    return async_queue_.empty() && async_inflight_.empty();
}

void KernelRuntime::workerMain( DSL::JitToolchain tool ) {
    bindWorkerThread();

    for ( ;; ) {
        AsyncRequest req;
        {
            std::unique_lock<std::mutex> lk( async_mutex_ );
            async_cv_.wait( lk, [&] { return async_stop_ || !async_queue_.empty(); } );
            if ( async_stop_ && async_queue_.empty() ) return;
            req = std::move( async_queue_.front() );
            async_queue_.pop_front();
        }
        try {
            const auto started = std::chrono::steady_clock::now();
            CompileOutcome res = compileProgram( req.meta, tool, req.dump_asm );
            const auto elapsed_ms = msSince( started );
            if ( req.dump_cuda && !res.from_cache ) debug_dump_.dumpCuda( req.key, req.meta, res.aux_source );
            else if ( req.dump_cuda && res.from_cache ) debug_dump_.warnWarmCacheOnce();
            if ( req.dump_asm && !res.from_cache ) debug_dump_.dumpAsm( req.key, req.meta, res.asm_artifacts );
            else if ( req.dump_asm && res.from_cache ) debug_dump_.warnWarmCacheOnce();
            auto ck = makeCompiledKernel( req.full_key, std::move( req.meta ), std::move( res.program ), req.key.level, res.cost );
            std::string note = compileNote( req.key, req.baked )
                               + ( res.from_cache ? " [loaded from cache]" : "" )
                               + ( req.verbose ? " " + std::to_string( elapsed_ms ) + " ms on thread "
                                                     + compileThreadLabel()
                                               : "" );
            {
                std::lock_guard<std::mutex> lk( async_mutex_ );
                async_inflight_.erase( req.full_key );
                async_results_[req.full_key] = AsyncResult{ req.full_key, req.family_geo,
                                                            std::move( ck ), std::move( note ) };
            }
            async_cv_.notify_all();
        } catch ( const std::exception& e ) {
            std::lock_guard<std::mutex> lk( async_mutex_ );
            async_inflight_.erase( req.full_key );
            async_errors_[req.full_key] = e.what();
            async_cv_.notify_all();
        }
    }
}

void KernelRuntime::prefetchKernel( const Key& key ) {
    const std::string key_str = key.cacheKey();
    Emitted em = emitKernel( key, key_str );
    if ( kernels_.count( em.full_key ) ) return;

    debug_dump_.dumpSource( key, em.full_key, em.meta );

    auto& system = solverSystem( solver_ );
    std::unique_lock<std::mutex> lk( async_mutex_ );
    if ( async_errors_.count( em.full_key ) || async_results_.count( em.full_key )
         || async_inflight_.count( em.full_key ) )
        return;
    async_queue_.push_back( makeRequest( system, key, em ) );
    async_inflight_[em.full_key] = system.p.t;
    async_cv_.notify_one();
}

void KernelRuntime::prewarm() {
    const auto& sys = solverSystem( solver_ );

    if ( sys.p.halo_size == 0 ) return;

    Key key;
    key.family = Family::Physics;
    key.stage = 1;
    key.ch = int( sys.p.halo_size ) - int( sys.stencil_radius );

    Emitted em = emitKernel( key, key.cacheKey() );
    {
        std::unique_lock<std::mutex> lk( async_mutex_ );
        if ( kernels_.count( em.full_key ) || async_inflight_.count( em.full_key ) ) return;
        async_queue_.push_back( makeRequest( sys, key, em ) );
        async_inflight_[em.full_key] = sys.p.t;
    }
    async_cv_.notify_one();
}

CompiledKernel& KernelRuntime::compileKernel( const Key& key, Emitted em ) {
    auto& system = solverSystem( solver_ );
    const bool may_use_fallback = system.jit.stall != SystemParameters::JitConfig::Stall::Always;
    std::unique_lock<std::mutex> lk( async_mutex_ );

    if ( auto eit = async_errors_.find( em.full_key ); eit != async_errors_.end() )
        throw std::runtime_error( "KernelRuntime: compile failed for '" + em.full_key + "': " + eit->second );
    if ( auto it = async_results_.find( em.full_key ); it != async_results_.end() )
        return takeReadyResult( lk, em.full_key, em.family_geo );
    if ( async_inflight_.count( em.full_key ) ) {
        if ( may_use_fallback )
            if ( CompiledKernel* fb = currentVariant( em.family_geo ) ) return *fb;
        const auto wait_start = std::chrono::steady_clock::now();
        async_cv_.wait( lk, [&] {
            return async_results_.count( em.full_key ) || async_errors_.count( em.full_key ) || async_stop_;
        } );
        if ( async_stop_ ) throw std::runtime_error( "KernelRuntime: compile interrupted (worker stopped)" );
        if ( auto eit = async_errors_.find( em.full_key ); eit != async_errors_.end() )
            throw std::runtime_error( "KernelRuntime: compile failed for '" + em.full_key + "': " + eit->second );
        if ( system.jit.verbose )
            printNote( "JIT stall: waited " + std::to_string( msSince( wait_start ) ) + " ms for "
                       + kernelFamilyName( key.family ) );
        return takeReadyResult( lk, em.full_key, em.family_geo );
    }
    if ( may_use_fallback ) {
        if ( CompiledKernel* fb = currentVariant( em.family_geo ) ) {
            async_queue_.push_back( makeRequest( system, key, em ) );
            async_inflight_[em.full_key] = system.p.t;
            async_cv_.notify_one();
            return *fb;
        }
    }
    lk.unlock();
    return compileInline( key, std::move( em ) );
}

CompiledKernel& KernelRuntime::compileInline( const Key& key, Emitted em ) {
    auto& system = solverSystem( solver_ );
    const bool want_cuda = system.jit.debug.dump_kernels && system.jit.debug.dump_cuda;
    const bool want_asm = system.jit.debug.dump_kernels && system.jit.debug.dump_asm;
    const auto started = std::chrono::steady_clock::now();
    CompileOutcome res = compileProgram( em.meta, toolchain_, want_asm );
    printNote( compileNote( key, system.bake_parameters )
               + ( res.from_cache ? " [loaded from cache]" : "" )
               + ( system.jit.verbose ? " " + std::to_string( msSince( started ) ) + " ms on thread "
                                            + compileThreadLabel()
                                      : "" ) );
    if ( want_cuda && !res.from_cache )
        debug_dump_.dumpCuda( key, em.meta, res.aux_source );
    else if ( want_cuda && res.from_cache )
        debug_dump_.warnWarmCacheOnce();
    if ( want_asm && !res.from_cache )
        debug_dump_.dumpAsm( key, em.meta, res.asm_artifacts );
    else if ( want_asm && res.from_cache )
        debug_dump_.warnWarmCacheOnce();
    auto ck = makeCompiledKernel( em.full_key, std::move( em.meta ), std::move( res.program ), key.level, res.cost );
    install( em.full_key, em.family_geo, std::move( ck ) );
    return *kernels_[em.full_key];
}

CompiledKernel& KernelRuntime::takeReadyResult( std::unique_lock<std::mutex>& lk,
                                                const std::string& full_key,
                                                const std::string& family_geo ) {
    auto ck = std::move( async_results_[full_key].kernel );
    std::string note = std::move( async_results_[full_key].note );
    async_results_.erase( full_key );
    lk.unlock();
    install( full_key, family_geo, std::move( ck ) );
    if ( !note.empty() ) printNote( note );
    return *kernels_[full_key];
}

std::unique_ptr<CompiledKernel> KernelRuntime::makeCompiledKernel(
    const std::string& full_key, DSL::DslKernel meta, std::unique_ptr<KernelProgram> program,
    int level, const KernelCostStore::Cost& cost ) {
    auto ck = std::make_unique<CompiledKernel>( std::move( meta ), std::move( program ) );
    ck->identity = full_key;
    ck->level = level;
    ck->cost = cost;

    for ( const DSL::Binding& b : ck->meta.bindings ) {
        if ( b.is_matrix || b.is_shared || !b.baked_value.empty() ) continue;
        ck->scalar_slots[b.selected].push_back( b.name );
    }
    return ck;
}

void KernelRuntime::installReadyKernels() {
    retired_.clear();

    stallForOverdueCompiles();

    std::vector<AsyncResult> ready;
    {
        std::lock_guard<std::mutex> lk( async_mutex_ );
        if ( async_results_.empty() ) return;
        for ( auto& [key, res] : async_results_ ) ready.push_back( std::move( res ) );
        async_results_.clear();
    }
    for ( auto& res : ready ) {
        install( res.full_key, res.family_geo, std::move( res.kernel ) );
        if ( !res.note.empty() ) printNote( res.note );
    }
    purgeArgLists();
    solverMarkParametersDirty( solver_ );
    printNote( "JIT kernel ready — re-recording execution plan" );
}

void KernelRuntime::stallForOverdueCompiles() {
    auto& system = solverSystem( solver_ );
    const auto& cfg = system.jit;
    if ( cfg.stall != SystemParameters::JitConfig::Stall::After ) return;

    std::unique_lock<std::mutex> lk( async_mutex_ );
    if ( async_inflight_.empty() ) return;

    const Type::real now = system.p.t;
    std::vector<std::string> overdue;
    for ( const auto& [full_key, queued_t] : async_inflight_ )
        if ( now - queued_t >= cfg.stall_for ) overdue.push_back( full_key );
    if ( overdue.empty() ) return;

    const auto wait_start = std::chrono::steady_clock::now();
    async_cv_.wait( lk, [&] {
        if ( async_stop_ ) return true;
        for ( const auto& k : overdue )
            if ( async_inflight_.count( k ) ) return false;
        return true;
    } );
    if ( cfg.verbose )
        printNote( "JIT stall: waited " + std::to_string( msSince( wait_start ) ) + " ms for "
                   + std::to_string( overdue.size() ) + " kernel(s) at t = "
                   + PHOENIX::CLIO::to_str( now ) + " ps" );
}

std::string KernelRuntime::compileNote( const Key& key, bool baked ) const {
    std::ostringstream note;
    note << "JIT compiled " << kernelFamilyName( key.family ) << " (stage " << key.stage
         << ", baked=" << ( baked ? "yes" : "no" ) << ")";
    return note.str();
}

std::string KernelRuntime::compileThreadLabel() {
    std::ostringstream os;
    os << std::this_thread::get_id();
    return os.str();
}

}
