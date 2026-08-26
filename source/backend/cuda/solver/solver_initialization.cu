#include <memory>
#include <algorithm>
#include <vector>
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "solver/subgrid_geometry.hpp"
#include "backend/autotuner.hpp"
#include "backend/bandwidth_probe.hpp"
#include "misc/kernel_cost.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/commandline_io.hpp"
#include "compute/host/rng.hpp"

namespace PHOENIX {

void Solver::initialize() {
    std::cout << CLIO::prettyPrint( "Creating Solver...", CLIO::Control::Info ) << std::endl;
    // Number of subgrid points
    // TODO: make this better, double definition
    system.p.halo_size = halo_size_;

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
            std::cout << CLIO::prettyPrint( std::string( explicit_peak ? "Device bandwidth (given): "
                                                                      : "Measured device bandwidth: " )
                                                + CLIO::to_str( gbs ) + " GB/s",
                                            CLIO::Control::Info )
                      << std::endl;
    }

    deriveSubgridGeometry( system.p );

    std::cout << CLIO::prettyPrint( "Building Solver '" + name_ + ": " + description_ + "'", CLIO::Control::Info ) << std::endl;
    std::cout << CLIO::prettyPrint( "Butcher Tableau:\n" + EscapeSequence::GRAY + butcher_tableau_, CLIO::Control::Info ) << std::endl;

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
    std::cout << EscapeSequence::BOLD << "-------------------- Initializing Host and Device Matrices ------------------------" << EscapeSequence::RESET << std::endl;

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
    matrix.constructAll( dispatcher(), system.precision, system.p.N_c, system.p.N_r, system.use_twin_mode, use_fft, system.use_stochastic, system.use_reservoir, k_max_, pulse_size, pump_size, potential_size, pulse_size, pump_size, potential_size, system.p.subgrids_columns, system.p.subgrids_rows, system.p.halo_size, not system.disableRender );

    // ==================================================
    // =................... Halo Map ...................=
    // ==================================================
    initializeHaloMap();

    // ==================================================
    // =................ Initial States ................=
    // ==================================================
    std::cout << CLIO::prettyPrint( "Initializing Host Matrices...", CLIO::Control::Info ) << std::endl;

    Envelope::Dimensions dim{ system.p.N_c, system.p.N_r, system.p.L_x, system.p.L_y, system.p.dx, system.p.dy };

    // First, check whether we should adjust the starting states to match a mask. This will initialize the buffer.
    system.initial_state.calculate( system.filehandler, matrix.initial_state_plus.data(), Envelope::AllGroups, Envelope::Polarization::Plus, dim );
    if ( system.use_reservoir )
        system.initial_reservoir.calculate( system.filehandler, matrix.initial_reservoir_plus.data(), Envelope::AllGroups, Envelope::Polarization::Plus, dim );
    if ( system.use_twin_mode ) {
        system.initial_state.calculate( system.filehandler, matrix.initial_state_minus.data(), Envelope::AllGroups, Envelope::Polarization::Minus, dim );
        if ( system.use_reservoir )
            system.initial_reservoir.calculate( system.filehandler, matrix.initial_reservoir_minus.data(), Envelope::AllGroups, Envelope::Polarization::Minus, dim );
    }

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

    // ==================================================
    // =................ Pump Envelopes ................=
    // ==================================================
    std::cout << CLIO::prettyPrint( "Initializing Pump Envelopes...", CLIO::Control::Info ) << std::endl;
    for ( int pump = 0; pump < system.pump.groupSize(); pump++ ) {
        system.pump.calculate( system.filehandler, matrix.pump_plus.getHostPtr( pump ), pump, Envelope::Polarization::Plus, dim );
        matrix.pump_plus.hostToDeviceSync( pump );
        dispatcher().synchronizeHalos( 0, matrix.pump_plus.getSubgridDevicePtrs( pump ), matrix.pump_plus.deviceElemType() );
        if ( system.use_twin_mode ) {
            system.pump.calculate( system.filehandler, matrix.pump_minus.getHostPtr( pump ), pump, Envelope::Polarization::Minus, dim );
            matrix.pump_minus.hostToDeviceSync( pump );
            dispatcher().synchronizeHalos( 0, matrix.pump_minus.getSubgridDevicePtrs( pump ), matrix.pump_minus.deviceElemType() );
        }
    }
    std::cout << CLIO::prettyPrint( "Succesfull, designated number of pump groups: " + std::to_string( system.pump.groupSize() ), CLIO::Control::Secondary | CLIO::Control::Success ) << std::endl;

    // ==================================================
    // =............. Potential Envelopes ..............=
    // ==================================================
    std::cout << CLIO::prettyPrint( "Initializing Potential Envelopes...", CLIO::Control::Info ) << std::endl;
    for ( int potential = 0; potential < system.potential.groupSize(); potential++ ) {
        system.potential.calculate( system.filehandler, matrix.potential_plus.getHostPtr( potential ), potential, Envelope::Polarization::Plus, dim );
        matrix.potential_plus.hostToDeviceSync( potential );
        dispatcher().synchronizeHalos( 0, matrix.potential_plus.getSubgridDevicePtrs( potential ), matrix.potential_plus.deviceElemType() );
        if ( system.use_twin_mode ) {
            system.potential.calculate( system.filehandler, matrix.potential_minus.getHostPtr( potential ), potential, Envelope::Polarization::Minus, dim );
            matrix.potential_minus.hostToDeviceSync( potential );
            dispatcher().synchronizeHalos( 0, matrix.potential_minus.getSubgridDevicePtrs( potential ), matrix.potential_minus.deviceElemType() );
        }
    }
    std::cout << CLIO::prettyPrint( "Succesfull, designated number of potential groups: " + std::to_string( system.potential.groupSize() ), CLIO::Control::Secondary | CLIO::Control::Success ) << std::endl;

    // ==================================================
    // =............... Pulse Envelopes ................=
    // ==================================================
    std::cout << CLIO::prettyPrint( "Initializing Pulse Envelopes...", CLIO::Control::Info ) << std::endl;
    for ( int pulse = 0; pulse < system.pulse.groupSize(); pulse++ ) {
        system.pulse.calculate( system.filehandler, matrix.pulse_plus.getHostPtr( pulse ), pulse, Envelope::Polarization::Plus, dim );
        matrix.pulse_plus.hostToDeviceSync( pulse );
        dispatcher().synchronizeHalos( 0, matrix.pulse_plus.getSubgridDevicePtrs( pulse ), matrix.pulse_plus.deviceElemType() );
        if ( system.use_twin_mode ) {
            system.pulse.calculate( system.filehandler, matrix.pulse_minus.getHostPtr( pulse ), pulse, Envelope::Polarization::Minus, dim );
            matrix.pulse_minus.hostToDeviceSync( pulse );
            dispatcher().synchronizeHalos( 0, matrix.pulse_minus.getSubgridDevicePtrs( pulse ), matrix.pulse_minus.deviceElemType() );
        }
    }
    std::cout << CLIO::prettyPrint( "Succesfull, designated number of pulse groups: " + std::to_string( system.pulse.groupSize() ), CLIO::Control::Secondary | CLIO::Control::Success ) << std::endl;

    // ==================================================
    // =................. FFT Envelopes ................=
    // ==================================================
    Type::host_vector<Type::real> buffer( system.p.N_c * system.p.N_r, 0.0 );
    std::cout << CLIO::prettyPrint( "Initializing FFT Envelopes...", CLIO::Control::Info ) << std::endl;
    if ( !system.use_fft_mask ) {
        std::cout << CLIO::prettyPrint( "No fft mask provided.", CLIO::Control::Secondary | CLIO::Control::Warning ) << std::endl;
    } else {
        system.fft_mask.calculate( system.filehandler, buffer.data(), Envelope::AllGroups, Envelope::Polarization::Plus, dim, 1.0 /* Default if no mask is applied */ );
        matrix.fft_mask_plus.fromHost( buffer.data() );
        // Shift the filter (JIT path: the DSL fft_shift kernel).
        auto [block_size, grid_size] = getLaunchParameters( system.p.N_c, system.p.N_r );
        auto shift = [&]( const char* name, void* data ) {
            KernelRuntime::Key key;
            key.family = KernelRuntime::Family::FftShift;
            KernelRuntime::MatrixBindings m;
            m.emplace( "data", DSL::SlangBuffer{ data, size_t( system.p.N_c ) * system.p.N_r } );
            dispatcher().jit().launch( key, m, 0, toShape( grid_size, block_size ), name, 0, 0 );
        };
        shift( "FFT Shift Plus", matrix.fft_mask_plus.devicePtr() );
        if ( system.use_twin_mode ) {
            system.fft_mask.calculate( system.filehandler, buffer.data(), Envelope::AllGroups, Envelope::Polarization::Minus, dim, 1.0 /* Default if no mask is applied */ );
            matrix.fft_mask_minus.fromHost( buffer.data() );
            // Shift the filter
            shift( "FFT Shift Minus", matrix.fft_mask_minus.devicePtr() );
        }
    }

    //////////////////////////////////////////////////
    // Custom Envelope Initializations go here      //
    // Just copy the one above and change the names //
    //////////////////////////////////////////////////
}

void Solver::initializeHaloMap() {
    std::cout << CLIO::prettyPrint( "Initializing Halo Map...", CLIO::Control::Info ) << std::endl;

    // The cross-subgrid copy map (6 ints per halo cell) is pure geometry —
    // built by the shared helper so the autotuner can rebuild it per candidate
    // layout (see solver/subgrid_geometry.hpp).
    const std::vector<int> halo_map =
        buildHaloMap( system.p.subgrid_N_r, system.p.subgrid_N_c, system.p.halo_size );
    std::cout << CLIO::prettyPrint( "Designated number of halo cells: " + std::to_string( halo_map.size() / 6 ), CLIO::Control::Secondary | CLIO::Control::Success ) << std::endl;
    // Host copy first (its size drives the launch geometry), then upload.
    matrix.halo_map_host = halo_map;
    matrix.halo_map.fromHost( halo_map.data(), halo_map.size() * sizeof( int ) );
}

} // namespace PHOENIX