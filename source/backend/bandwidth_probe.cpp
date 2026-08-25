#include "backend/bandwidth_probe.hpp"

#include <chrono>
#include <memory>

#include "backend/buffer.hpp"
#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "backend/launch_types.hpp"
#include "misc/commandline_io.hpp"

namespace PHOENIX {

namespace {

// Big enough that the working set cannot live in cache — an L2 of a few MB
// would otherwise turn this into a cache-bandwidth measurement and report a
// number several times too high.
constexpr std::size_t kBufferBytes = 128ull * 1024 * 1024;

// Enough launches that the per-launch submit cost is noise. This is the same
// reasoning as the Vulkan autotuner's submit baseline, solved by amortisation
// instead of subtraction: it needs no GPU timer and behaves identically on
// every backend.
constexpr int kWarmupReps = 5;
constexpr int kTimedReps = 50;

} // namespace

double measureBandwidthGBs( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, std::uint32_t block_size ) {
    try {
        // The probe's element type follows the run's ceiling so it measures the
        // same traffic shape the solver's matrices will use.
        const DSL::VectorType elem = precision == DSL::PrecisionCeiling::FP64 ? DSL::VectorType::Complex64
                                                                             : DSL::VectorType::Complex32;
        const std::size_t elem_bytes = DSL::vectorTypeSize( elem );
        const std::size_t count = kBufferBytes / elem_bytes;

        auto in = dispatcher.getBuffer( count * elem_bytes, BufferPersistence::PersistentDevice, "bandwidth_probe_in" );
        auto out = dispatcher.getBuffer( count * elem_bytes, BufferPersistence::PersistentDevice, "bandwidth_probe_out" );
        // Force the allocations so the addresses are live before they are bound.
        const auto in_addr = reinterpret_cast<void*>( in->deviceAddress() );
        const auto out_addr = reinterpret_cast<void*>( out->deviceAddress() );
        if ( !in_addr || !out_addr ) return 0.0;

        // Zero the source: reading uninitialised device memory is legal here
        // (the values are never inspected) but leaving it untouched risks a
        // driver mapping unwritten pages lazily and skewing the first reps.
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

        for ( int i = 0; i < kWarmupReps; ++i )
            jit.launch( key, m, 0, shape, "bandwidth_probe", 0, 0 );
        dispatcher.synchronizeDevice();

        const auto t0 = std::chrono::steady_clock::now();
        for ( int i = 0; i < kTimedReps; ++i )
            jit.launch( key, m, 0, shape, "bandwidth_probe", 0, 0 );
        dispatcher.synchronizeDevice();
        const auto t1 = std::chrono::steady_clock::now();

        const double seconds = std::chrono::duration<double>( t1 - t0 ).count();
        if ( seconds <= 0.0 ) return 0.0;

        // Each rep reads the whole source and writes the whole destination.
        const double bytes = double( kTimedReps ) * 2.0 * double( count ) * double( elem_bytes );
        return bytes / seconds / 1.0e9;
    } catch ( const std::exception& e ) {
        // Best-effort: without a bandwidth figure the benchmark simply omits the
        // percentages. Losing the run over a diagnostic would be absurd.
        std::cout << CLIO::prettyPrint( std::string( "Bandwidth probe skipped: " ) + e.what(),
                                        CLIO::Control::Warning )
                  << std::endl;
        return 0.0;
    }
}

} // namespace PHOENIX
