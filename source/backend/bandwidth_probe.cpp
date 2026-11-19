/**
 * @file bandwidth_probe.cpp
 * @brief Measures achievable device bandwidth with a STREAM-style DSL copy kernel.
 */

#include "backend/bandwidth_probe.hpp"

#include <memory>

#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/kernel_timing.hpp"
#include "backend/launch_types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

namespace {

constexpr std::size_t kBufferBytes = 128ull * 1024 * 1024; ///< Working set must exceed the last-level cache, or this measures cache bandwidth instead.

constexpr int kWarmupReps = 5; ///< Untimed replays before measuring.
constexpr int kTimedReps = 50; ///< Timed replays of the recorded plan.
constexpr int kBatch = 4; ///< Small: one copy rep already dominates the submit cost, so batching only lengthens the replay.

}

double measureBandwidthGBs( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, std::uint32_t block_size ) {
    try {
        const DSL::VectorType elem = precision == DSL::PrecisionCeiling::FP64 ? DSL::VectorType::Complex64
                                                                             : DSL::VectorType::Complex32;
        const std::size_t elem_bytes = DSL::vectorTypeSize( elem );
        const std::size_t count = kBufferBytes / elem_bytes;

        auto in = dispatcher.getBuffer( count * elem_bytes, BufferPersistence::PersistentDevice, "bandwidth_probe_in" );
        auto out = dispatcher.getBuffer( count * elem_bytes, BufferPersistence::PersistentDevice, "bandwidth_probe_out" );
        const auto in_addr = reinterpret_cast<void*>( in->deviceAddress() );
        const auto out_addr = reinterpret_cast<void*>( out->deviceAddress() );
        if ( !in_addr || !out_addr ) return 0.0;

        in->zeroDevice();

        KernelRuntime& jit = dispatcher.jit();
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::BandwidthProbe;
        key.elem = KernelRuntime::Elem::Complex;
        key.n = int( count );
        jit.kernelSync( key );

        KernelRuntime::MatrixBindings m;
        m.emplace( "in", DSL::SlangBuffer{ in_addr, count, elem_bytes } );
        m.emplace( "out", DSL::SlangBuffer{ out_addr, count, elem_bytes } );

        const LaunchShape shape = defaultLaunchShape( block_size, std::uint32_t( count ) );

        KernelTiming::Options opts;
        opts.warmup = kWarmupReps;
        opts.reps = kTimedReps;
        opts.batch = kBatch;
        const KernelTiming::Sample sample = dispatcher.timeBatched(
            [&]( StreamHandle stream ) { jit.launch( key, m, 0, shape, "bandwidth_probe", 0, stream ); }, opts );
        if ( !sample.valid() ) return 0.0;

        const double bytes = 2.0 * double( count ) * double( elem_bytes );
        return bytes / ( sample.median_us * 1.0e-6 ) / 1.0e9;
    } catch ( const std::exception& e ) {
        PHOENIX::print::warn( std::string( "Bandwidth probe skipped: " ) + e.what() );
        return 0.0;
    }
}

}
