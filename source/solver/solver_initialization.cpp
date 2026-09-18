#include <memory>
#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "backend/dispatcher_steps.hpp"
#include "solver/subgrid_geometry.hpp"
#include "backend/autotuner.hpp"
#include "backend/bandwidth_probe.hpp"
#include "misc/kernel_cost.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "compute/host/rng.hpp"

namespace PHOENIX {

void Solver::initialize() {
    PHOENIX::print::info( "Creating Solver..." );

    // C1 subplan 08: one amplitude buffer pair per declared temporal envelope
    // slot. Built here so the binding layer and the count scalars see them
    // before the first step.
    initializeTemporalAmplitudes();

    // Number of subgrid points
    // TODO: make this better, double definition
    system.p.halo_size = halo_size_;

    // The iterator declares k_max stages and each stage reads one ring further
    // out, so the halo must cover all of them (currentHaloFor() also enforces
    // this at dispatch time, but a clear up-front error beats a mid-plan throw).
    if ( halo_size_ < k_max_ )
        throw std::runtime_error( "Solver: halo_size (" + std::to_string( halo_size_ ) +
                                  ") must be >= k_max (" + std::to_string( k_max_ ) + ")." );

    // Launch-shape autotuning (subplan 19): sweep block size + subgrid layout
    // once per {device, driver, precision, grid, feature flags}, cache the
    // winner. Runs BEFORE the geometry derivation below so the tuned layout
    // flows into the matrix construction and halo map. Manual overrides
    // (--blocksize / --sg) always win; the tuner is best-effort and never
    // breaks a run on failure.
    {
        std::unique_ptr<Autotuner> autotuner = dispatcher_->makeAutotuner();
        const Type::uint32 block_before = system.block_size;
        // Null when the active backend has no autotuner yet — tuning is
        // best-effort, so that is a skip, not an error.
        if ( autotuner ) autotuner->apply();
        // The CUDA RNG captures the block size at construction (Solver ctor).
        // If tuning changed it, rebuild the RNG so its launch shape matches.
        if ( system.block_size != block_before ) {
            rng_ = dispatcher_->getRNG();
            rng_->reseed( system.random_seed );
        }
    }

    PHOENIX::print::debug( "Launch shape: block_size=" + std::to_string( system.block_size )
                         + "  subgrids=" + std::to_string( system.p.subgrids_columns ) + "x" + std::to_string( system.p.subgrids_rows )
                         + "  halo=" + std::to_string( halo_size_ ) );

    // Achievable memory bandwidth, for the benchmark roofline. Only when
    // benchmarking is on: it costs a few tens of ms and is useless otherwise.
    // After tuning, so it runs at the block size the solver will actually use.
    // The isolated kernel benchmark needs it too, and deliberately does NOT set
    // benchmark.enabled (that would put the in-situ timing events back into the
    // plans it batches), so it has to be named here explicitly.
    if ( system.benchmark.enabled || system.benchmark.kernels.enabled ) {
        // An explicit --benchmark peak wins: it is there precisely so a run can
        // be scored against a datasheet number instead of this machine's.
        const bool explicit_peak = system.benchmark.peak_gbs > 0.0;
        const double gbs = explicit_peak ? system.benchmark.peak_gbs
                                         : measureBandwidthGBs( *dispatcher_, system.precision, system.block_size );
        KernelCostStore::setPeakBandwidthGBs( gbs );
        if ( gbs > 0.0 )
            PHOENIX::print::info( std::string( explicit_peak ? "Device bandwidth (given): "
                                                                      : "Measured device bandwidth: " )
                                                + CLIO::to_str( gbs ) + " GB/s" );
    }

    deriveSubgridGeometry( system.p );

    PHOENIX::print::info( "Building Solver '" + name_ + ": " + description_ + "'" );
    PHOENIX::print::print( "Butcher Tableau:\n" + butcher_tableau_ );

    // Initialize all matrices
    initializeMatricesFromSystem();
    // Then output all matrices to file. If --output was not passed in argv, this method outputs everything.
    outputInitialMatrices();

    // Eagerly compile the standard GPE variant on the JIT worker. The geometry
    // is only defined once the lines above ran, so prewarm has to live here
    // (not in the dispatcher constructor) to match the first kernel.
    // Disabled by --jit noprewarm.
    if ( system.jit.prewarm )
        dispatcher().jit().prewarm();
}

void Solver::initializeMatricesFromSystem() {
    PHOENIX::print::info( "-------------------- Initializing Host and Device Matrices ------------------------", PHOENIX::print::Style::Bold );

    // First, construct all required host matrices
    // The FFT working buffers (fft_plus/fft_minus) are needed by the SSFM
    // iterator on every step and by the FFT-filter path (applyFFTFilter) whenever
    // it can trigger (fft_every <= t_max). use_fft gates their allocation.
    const bool is_ssfm = system.iterator == "SSFM";
    bool use_fft = system.fft_every <= system.t_max or is_ssfm;
    if ( system.use_dense ) use_fft = true; // Dense mode: always allocate FFT matrices
    // For now, both the plus and the minus components are the same. TODO: Change
    const Type::uint32 min_slots = system.use_dense ? 1u : 0u;
    Type::uint32 pulse_size     = std::max( min_slots, (Type::uint32)system.pulse.groupSize() );
    Type::uint32 pump_size      = std::max( min_slots, (Type::uint32)system.pump.groupSize() );
    Type::uint32 potential_size = std::max( min_slots, (Type::uint32)system.potential.groupSize() );
    matrix.constructAll( dispatcher(), system.precision, system.p.N_c, system.p.N_r, system.use_twin_mode, use_fft, system.use_stochastic, system.use_reservoir, k_max_, pulse_size, pump_size, potential_size, pulse_size, pump_size, potential_size, system.p.subgrids_columns, system.p.subgrids_rows, system.p.halo_size, not system.disableRender, system.guard_defines );

    // C1 subplan 10: report the resolved declared state component list. This is
    // what swap/drain/restore/normalize/FFT-filter iterate; the diagnostics make
    // the mapping visible under --cli verbose (no per-step cost).
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        PHOENIX::print::debug( "State component '" + c.name + "'" + ( c.normalize ? " [normalize]" : "" ) +
                               ( c.has_fft ? " [fft]" : "" ) );
    }

    // Halo Map
    initializeHaloMap();

    // Initial States
    PHOENIX::print::info( "Initializing Host Matrices..." );

    // Evaluate every envelope (initial state, initial reservoir, pump, pulse,
    // potential, FFT mask) from the current SystemParameters into its device
    // matrix. Shared with the GUI's "Reset to Initial" (under ResetEnvelopes)
    // so the two paths can never diverge.
    reinitializeEnvelopeMatrices( *this );

    // Then, check whether we should initialize the system randomly. Add that random value to the initial state.
    if ( system.randomly_initialize_system ) {
        host_rng_.fillUniform( matrix.initial_state_plus.data(), matrix.initial_state_plus.size(), system.random_system_amplitude, system.random_seed );
        if ( system.use_twin_mode )
            host_rng_.fillUniform( matrix.initial_state_minus.data(), matrix.initial_state_minus.size(), system.random_system_amplitude, system.random_seed + 1 );
    }
    // Copy the initial state to the device wavefunction, synchronize it to the device and synchronize the halos
    matrix.wavefunction_plus.setTo( matrix.initial_state_plus );
    matrix.wavefunction_plus.hostToDeviceSync();
    dispatcher().synchronizeHalos( 0, matrix.wavefunction_plus.getSubgridDevicePtrs(), matrix.wavefunction_plus.deviceElemType() );
    if ( system.use_reservoir ) {
        matrix.reservoir_plus.setTo( matrix.initial_reservoir_plus );
        matrix.reservoir_plus.hostToDeviceSync();
        dispatcher().synchronizeHalos( 0, matrix.reservoir_plus.getSubgridDevicePtrs(), matrix.reservoir_plus.deviceElemType() );
    }

    if ( system.use_twin_mode ) {
        matrix.wavefunction_minus.setTo( matrix.initial_state_minus );
        matrix.wavefunction_minus.hostToDeviceSync();
        dispatcher().synchronizeHalos( 0, matrix.wavefunction_minus.getSubgridDevicePtrs(), matrix.wavefunction_minus.deviceElemType() );
        if ( system.use_reservoir ) {
            matrix.reservoir_minus.setTo( matrix.initial_reservoir_minus );
            matrix.reservoir_minus.hostToDeviceSync();
            dispatcher().synchronizeHalos( 0, matrix.reservoir_minus.getSubgridDevicePtrs(), matrix.reservoir_minus.deviceElemType() );
        }
    }

    //////////////////////////////////////////////////
    // Custom Envelope Initializations go here      //
    // Just copy the one above and change the names //
    //////////////////////////////////////////////////
}

namespace {

// Upload one declared envelope slot into every matrix in its resolved target
// set (C1 subplan 08). The target set and per-target polarization come from the
// registry; `cleared` tracks which matrices already received a slot, so the
// first slot that writes a matrix clears it and later slots stack onto it in
// declaration order.
void uploadEnvelopeSlot( Solver& solver, const System::EnvelopeSlot& slot,
                         std::set<std::string>& cleared ) {
    auto& system = solver.system;
    auto& matrix = solver.matrix;
    Envelope* env = slot.envelope;
    if ( !env || env->size() == 0 ) return;

    const System::SystemDocument& doc = System::activeDocument();
    const Envelope::Dimensions dim{ system.p.N_c, system.p.N_r, system.p.L_x, system.p.L_y, system.p.dx, system.p.dy };

    // Shift a freshly uploaded FFT filter into place (DSL fft_shift kernel).
    const LaunchShape shift_shape = solver.getLaunchParameters( system.p.N_c, system.p.N_r );
    auto shift = [&]( const char* name, void* data ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::FftShift;
        KernelRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, size_t( system.p.N_c ) * system.p.N_r } );
        solver.dispatcher().jit().launch( key, m, 0, shift_shape, name, 0, 0 );
    };

    for ( const System::EnvelopeTarget& t : system.envelope_registry.targets( doc, slot ) ) {
        const std::string& n = t.matrix;
        const Envelope::Polarization pol = t.polarization;

        const System::MatrixSlot* ms = matrix.registry().slot( n );
        if ( ms && !ms->active ) continue; // guard-gated matrix not allocated

        const bool clear = cleared.insert( n ).second;

        // State-initial host vectors: initialState / initialReservoir.
        if ( n == "psi" || n == "psi_plus" || n == "psi_minus" ) {
            Type::complex* dst = ( pol == Envelope::Polarization::Minus ) ? matrix.initial_state_minus.data()
                                                                          : matrix.initial_state_plus.data();
            if ( dst ) env->calculate( system.filehandler, dst, Envelope::AllGroups, pol, dim, 0.0, clear );
            continue;
        }
        if ( n == "n" || n == "n_plus" || n == "n_minus" ) {
            Type::complex* dst = ( pol == Envelope::Polarization::Minus ) ? matrix.initial_reservoir_minus.data()
                                                                          : matrix.initial_reservoir_plus.data();
            if ( dst ) env->calculate( system.filehandler, dst, Envelope::AllGroups, pol, dim, 0.0, clear );
            continue;
        }

        // Per-group input matrices. The slot's own temporal groups drive the
        // layers, bounded by what the matrix was allocated with.
        const int groups = ms ? std::min( env->groupSize(), ms->group_count ) : 0;
        auto uploadReal = [&]( DeviceMatrix<Type::real>& m ) {
            for ( int g = 0; g < groups; g++ ) {
                env->calculate( system.filehandler, m.getHostPtr( g ), g, pol, dim, 0.0, clear );
                m.hostToDeviceSync( g );
                solver.dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
            }
        };
        auto uploadComplex = [&]( DeviceMatrix<Type::complex>& m ) {
            for ( int g = 0; g < groups; g++ ) {
                env->calculate( system.filehandler, m.getHostPtr( g ), g, pol, dim, 0.0, clear );
                m.hostToDeviceSync( g );
                solver.dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
            }
        };

        if ( n == "pump" || n == "pump_plus" ) { uploadReal( matrix.pump_plus ); continue; }
        if ( n == "pump_minus" ) { uploadReal( matrix.pump_minus ); continue; }
        if ( n == "pulse" || n == "pulse_plus" ) { uploadComplex( matrix.pulse_plus ); continue; }
        if ( n == "pulse_minus" ) { uploadComplex( matrix.pulse_minus ); continue; }
        if ( n == "potential" || n == "potential_plus" ) { uploadReal( matrix.potential_plus ); continue; }
        if ( n == "potential_minus" ) { uploadReal( matrix.potential_minus ); continue; }

        // FFT filter: evaluate into a real host buffer (default 1.0) and shift.
        if ( n == "fft_mask" || n == "fft_mask_plus" || n == "fft_mask_minus" ) {
            TaggedDeviceBuffer& dst = ( pol == Envelope::Polarization::Minus ) ? matrix.fft_mask_minus : matrix.fft_mask_plus;
            if ( dst.count() == 0 ) continue; // not allocated (FFT off)
            Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r, 1.0 );
            env->calculate( system.filehandler, buffer.data(), Envelope::AllGroups, pol, dim, 1.0 /* Default if no mask is applied */, clear );
            dst.fromHost( buffer.data() );
            shift( pol == Envelope::Polarization::Minus ? "FFT Shift Minus" : "FFT Shift Plus", dst.devicePtr() );
            continue;
        }
    }
}

} // namespace

void reinitializeEnvelopeMatrices( Solver& solver ) {
    auto& system = solver.system;

    // C1 subplan 08: drive the upload from the declared envelope slots. A slot
    // resolves to its target set (matrix + `group` members) and writes each
    // target with the matching per-component polarization; multiple slots
    // targeting one matrix stack in declaration order.
    std::set<std::string> cleared;
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) {
            if ( slot.name == "fftMask" )
                PHOENIX::print::warn( "No fft mask provided.", PHOENIX::print::Style::Secondary );
            continue;
        }
        uploadEnvelopeSlot( solver, slot, cleared );
    }
}

void Solver::initializeHaloMap() {
    PHOENIX::print::info( "Initializing Halo Map..." );

    // The cross-subgrid copy map (6 ints per halo cell) is pure geometry —
    // built by the shared helper so the autotuner can rebuild it per candidate
    // layout (see solver/subgrid_geometry.hpp).
    const std::vector<int> halo_map =
        buildHaloMap( system.p.subgrid_N_r, system.p.subgrid_N_c, system.p.halo_size );
    PHOENIX::print::success( "Designated number of halo spans: " + std::to_string( halo_map.size() / kHaloMapStride ), PHOENIX::print::Style::Secondary );
    // Host copy first (its size drives the launch geometry), then upload.
    matrix.halo_map_host = halo_map;
    matrix.halo_map.fromHost( halo_map.data(), halo_map.size() * sizeof( int ) );
}

} // namespace PHOENIX