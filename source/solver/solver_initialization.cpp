#include <memory>
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "solver/solver.hpp"
#include "backend/dispatcher_steps.hpp"
#include "dsl/envelope_emitter.hpp"
#include "solver/subgrid_geometry.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/envelope_compute.hpp"
#include "system/definition/kernel_binding.hpp"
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
    PHOENIX::print::trace( "Solver::initialize begin (precision='" + std::string( DSL::precisionCeilingName( system.precision ) ) +
                           "', grid=" + std::to_string( system.p.N_c ) + "x" + std::to_string( system.p.N_r ) + ")" );

    // The mode the constructor installed the execution strategy from. The fused
    // execution tuner below may resolve `auto` to fused/sequential and update
    // system.execution_mode; the strategy is re-installed when it does.
    const ExecutionMode mode_before = system.execution_mode;

    // Reset the FFT cadence markers. They used to be file-scope globals that
    // leaked across runs (a GUI relaunch could inherit the previous run's
    // marker); now they are per-Solver and seeded here.
    fft_cached_t_ = 0.0;
    fft_cached_iter_ = 0;
    fft_cached_wall_ = std::chrono::steady_clock::now();
    fft_wall_initialized_ = false;

    // One amplitude buffer pair per declared temporal envelope slot. Built here
    // so the binding layer and the count scalars see them before the first step.
    initializeTemporalAmplitudes();

    system.p.halo_size = halo_size_;

    // The iterator declares k_max stages and each stage reads one ring further
    // out, so the halo must cover all of them (currentHaloFor() also enforces
    // this at dispatch time, but a clear up-front error beats a mid-plan throw).
    if ( halo_size_ < k_max_ )
        throw std::runtime_error( "Solver: halo_size (" + std::to_string( halo_size_ ) +
                                  ") must be >= k_max (" + std::to_string( k_max_ ) + ")." );

    // Built-in stencil radius. A radius-r derivative consumes r rings of
    // validity per stage, so stage s launches on (halo - s*r) rings:
    //   r=1, RK4 -> 4,3,2,1 input rings (the historical behaviour)
    //   r=2, RK4 -> 8,6,4,2 input rings
    // The fused emitter's tile halo must cover the same S*r rings, so one
    // sizing serves both execution paths. SSFM has halo 0 and no RK stages.
    system.stencil_radius = Type::uint32( std::max(
        1, System::requiredStencilRadius( System::activeDocument(), system.hamilton_stencil ) ) );
    if ( halo_size_ > 0 )
        system.p.halo_size = std::max( halo_size_, k_max_ * system.stencil_radius );
    else
        system.p.halo_size = 0;

    // Launch-shape autotuning: sweep block size + subgrid layout once per
    // {device, driver, precision, grid, feature flags}, cache the winner. Runs
    // BEFORE the geometry derivation below so the tuned layout flows into the
    // matrix construction and halo map. Manual overrides (--solver ... blocksize
    // / ... subgrid) always win; the tuner is best-effort and never breaks a run
    // on failure.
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
                         + "  halo=" + std::to_string( system.p.halo_size )
                         + "  stencil_radius=" + std::to_string( system.stencil_radius )
                         + ( system.hamilton_stencil_explicit ? "  hamilton=" + system.hamilton_stencil : "" ) );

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
    initializeEnvelopeOrigins();

    // Fused execution tuning (D1 subplan 09): after the geometry is final, time
    // the fitting fused tiles and (in `auto` mode) compare against the
    // sequential step. It uses scratch buffers only, so it needs no matrices.
    if ( system.execution_mode == ExecutionMode::Fused || system.execution_mode == ExecutionMode::Auto ) {
        std::unique_ptr<Autotuner> fused_tuner = dispatcher_->makeAutotuner();
        if ( fused_tuner ) fused_tuner->applyExecutionMode();
        // `auto` may have resolved to fused; swap the strategy the constructor
        // installed (the sequential default) for the fused one.
        if ( system.execution_mode != mode_before )
            execution_strategy_ = makeExecutionStrategy( system.execution_mode, *dispatcher_ );
    }

    PHOENIX::print::info( "Building Solver '" + name_ + ": " + description_ + "'" );
    PHOENIX::print::print( "Butcher Tableau:\n" + butcher_tableau_ );

    initializeMatricesFromSystem();
    // Writes everything when --output was not passed. `--output initial never`
    // (and the master `--output never`) skip the dump entirely.
    if ( system.initialOutputEnabled() )
        outputInitialMatrices();

    // Eagerly compile the standard GPE variant on the JIT worker. The geometry
    // is only defined once the lines above ran, so prewarm has to live here
    // (not in the dispatcher constructor) to match the first kernel.
    // Disabled by --jit noprewarm.
    if ( system.jit.prewarm )
        dispatcher().jit().prewarm();

    PHOENIX::print::trace( "Solver::initialize complete" );
}

namespace {

// Fill one expressible envelope slot's MATRIX on the device, using the SAME
// generated helper the inline path uses (single source of truth). Returns false
// when the slot is not expressible (file-loaded term) or writes a non-grid / fft
// / state-init target, so the caller falls back to the host evaluator.
bool fillEnvelopeOnDevice( Solver& solver, const System::EnvelopeSlot& slot ) {
    auto& system = solver.system;
    auto& matrix = solver.matrix;
    Envelope* env = slot.envelope;
    if ( !env || env->groupSize() <= 0 ) return false;

    const System::MatrixDecl* m = System::activeDocument().matrix( slot.name );
    if ( !m ) return false;
    DSL::EnvSlotSpec spec;
    if ( !System::envelopeComputeSpec( *env, slot.name, m->types, system.precision, spec ) ) return false;
    // Apply the adaptive override: a layer the detector found stationary is a
    // cached layer now, and must be filled.
    {
        const auto& forced = solver.forcedCachedLayers();
        const auto  it     = forced.find( slot.name );
        if ( it != forced.end() )
            for ( std::size_t g = 0; g < spec.layers.size() && g < it->second.size(); ++g )
                if ( it->second[g] ) spec.layers[g].inline_layer = false;
    }

    MatrixContainer::SlotHandle h = matrix.handleFor( slot.name );
    if ( h.tagged ) return false; // fft mask: host + shift path
    DeviceMatrix<Type::complex>* cm = h.complex_mat;
    DeviceMatrix<Type::real>* rm = h.real_mat;
    if ( !cm && !rm ) return false;

    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    const size_t stride = system.p.subgrid_N2_with_halo;
    const LaunchShape shape = defaultLaunchShape( system.block_size, system.p.subgrid_N_c, system.p.subgrid_N_r );
    for ( Type::uint32 sg = 0; sg < S; ++sg ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::EnvelopeFill;
        key.env_fill_slot = slot.name;
        KernelRuntime::MatrixBindings bm;
        if ( rm )
            bm.emplace( "env", rm->binding( rm->getDevicePtr( sg ), size_t( rm->matrixCount() ) * stride ) );
        else
            bm.emplace( "env", cm->binding( cm->getDevicePtr( sg ), size_t( cm->matrixCount() ) * stride ) );
        bm.emplace( DSL::kEnvelopeOriginBinding,
                    DSL::SlangBuffer{ solver.env_origin.devicePtr( size_t( sg ) * 2 ), 2,
                                      DSL::vectorTypeSize( DSL::VectorType::Int32 ) } );
        solver.dispatcher().jit().launch( key, bm, sg, shape, "EnvelopeFill", 0, 0 );
    }
    // Cross-subgrid halo exchange so neighbour reads see the freshly filled
    // interior (the host path did the same after hostToDeviceSync).
    if ( rm ) {
        for ( Type::uint32 g = 0; g < rm->matrixCount(); ++g )
            solver.dispatcher().synchronizeHalos( 0, rm->getSubgridDevicePtrs( g ), rm->deviceElemType() );
    } else {
        for ( Type::uint32 g = 0; g < cm->matrixCount(); ++g )
            solver.dispatcher().synchronizeHalos( 0, cm->getSubgridDevicePtrs( g ), cm->deviceElemType() );
    }
    return true;
}

} // namespace

void Solver::initializeEnvelopeOrigins() {
    // Two int32 per subgrid: {origin_row, origin_col}. The generated envelope
    // helpers subtract the halo to recover the global coordinate, so one
    // compiled kernel serves every subgrid and graph replay stays correct.
    const Type::uint32 S = system.p.subgrids_columns * system.p.subgrids_rows;
    std::vector<std::int32_t> origins( std::size_t( S ) * 2, 0 );
    for ( Type::uint32 s = 0; s < S; ++s ) {
        const Type::uint32 gr = s / system.p.subgrids_columns;
        const Type::uint32 gc = s % system.p.subgrids_columns;
        origins[std::size_t( s ) * 2 + 0] = std::int32_t( gr * system.p.subgrid_N_r );
        origins[std::size_t( s ) * 2 + 1] = std::int32_t( gc * system.p.subgrid_N_c );
    }
    env_origin.construct( dispatcher(), DSL::VectorType::Int32, origins.size(), "env_origin",
                          BufferPersistence::PersistentDevice );
    env_origin.fromHost( origins.data(), origins.size() * sizeof( std::int32_t ) );
}

bool Solver::materializeEnvelopeMatrix( const std::string& slot_name ) {
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        if ( s.name == slot_name )
            return fillEnvelopeOnDevice( *this, s );
    return false;
}

void Solver::initializeMatricesFromSystem() {
    PHOENIX::print::info( "-------------------- Initializing Host and Device Matrices ------------------------", PHOENIX::print::Style::Bold );

    // The FFT spectrum/mask buffers are needed by the SSFM iterator on every
    // step and by the FFT-filter path (applyFFTFilter) whenever `--fft`
    // schedules it. use_fft gates their allocation.
    const bool is_ssfm = system.iterator == "SSFM";
    const bool use_fft = system.fftScheduled() or is_ssfm;
    // Each `& envelope` matrix's group count is its resolved envelope's group
    // size; an unpopulated envelope allocates nothing. Extra groups are
    // allocated on demand by Solver::ensureMatrix().
    std::map<std::string, int> envelope_groups;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        envelope_groups[s.name] = ( s.envelope ? s.envelope->groupSize() : 0 );
    matrix.constructAll( dispatcher(), system.precision, system.p.N_c, system.p.N_r, use_fft, k_max_, envelope_groups, system.p.subgrids_columns, system.p.subgrids_rows, system.p.halo_size, not system.disableRender, system.guard_defines );
    // Precompute the hot-path envelope handles (no per-launch string lookup).
    {
        std::vector<std::string> env_names;
        for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) env_names.push_back( s.name );
        matrix.buildEnvelopeBindings( env_names );
    }

    // Report the resolved declared state component list. This is what
    // swap/drain/restore/normalize/FFT-filter iterate; the diagnostics make the
    // mapping visible under --cli verbose (no per-step cost).
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        PHOENIX::print::debug( "State component '" + c.name + "'" + ( c.normalize ? " [normalize]" : "" ) +
                               ( c.has_fft ? " [fft]" : "" ) );
    }

    initializeHaloMap();

    PHOENIX::print::info( "Initializing Host Matrices..." );

    // Evaluate every envelope (initial state, initial reservoir, pump, pulse,
    // potential, FFT mask) from the current SystemParameters into its device
    // matrix. Shared with the GUI's "Reset to Initial" (under ResetEnvelopes)
    // so the two paths can never diverge.
    reinitializeEnvelopeMatrices( *this );

    // Then, check whether we should initialize the system randomly. Add that
    // random value to each state component's initial-condition vector, then seed
    // the device state from it. Driven by the declared state list, so a
    // multi-component system (any number of states) is handled uniformly.
    if ( system.randomly_initialize_system ) {
        Type::uint32 seed = system.random_seed;
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( system.init_noise_type == "perlin" ) {
                host_rng_.fillCorrelated( c.initial->data(), system.p.N_c, system.p.N_r,
                                          system.random_system_amplitude, seed,
                                          system.init_noise_correlation_length,
                                          system.p.dx, system.p.dy );
            } else if ( system.init_noise_type == "gauss" ) {
                host_rng_.fillGaussian( c.initial->data(), c.initial->size(),
                                        system.random_system_amplitude, seed );
            } else {
                host_rng_.fillUniform( c.initial->data(), c.initial->size(),
                                       system.random_system_amplitude, seed );
            }
            ++seed;
        }
    }
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        c.current->setTo( *c.initial );
        c.current->hostToDeviceSync();
        dispatcher().synchronizeHalos( 0, c.current->getSubgridDevicePtrs(), c.current->deviceElemType() );
        // The RK buffer is read by the stages (so its ghost ring is read too) but
        // is otherwise only ever filled by the plan-head exchange. With a STATIC
        // halo that exchange is skipped (see staticGhostHalos), so the ring has to
        // be filled here once — that is what makes the skip equivalent.
        //
        // Deliberately ONLY for a static halo: for every other boundary the plan
        // head refills the ring every step from whatever the buffer held at the
        // plan head (its last intermediate), which is the behaviour those runs
        // have always had. Seeding the buffer here too would change the first
        // step's ghost sample — and therefore an absorber run's results.
        if ( c.buffer && staticGhostHalos( system ) ) {
            c.buffer->setTo( *c.initial );
            c.buffer->hostToDeviceSync();
            dispatcher().synchronizeHalos( 0, c.buffer->getSubgridDevicePtrs(), c.buffer->deviceElemType() );
        }
    }
}

namespace {

// Upload one declared envelope slot. The slot is its own matrix: an
// `& envelope` input matrix is evaluated per group into that matrix; a state
// component that declares `& init envelope <slot>` / `& init copy <slot>` takes
// the envelope as its initial-condition host vector; an `fft mask` target is
// evaluated into its full-grid tagged buffer and shifted.
void uploadEnvelopeSlot( Solver& solver, const System::EnvelopeSlot& slot,
                         std::set<std::string>& cleared, bool initial_pass = true ) {
    auto& system = solver.system;
    auto& matrix = solver.matrix;
    Envelope* env = slot.envelope;
    if ( !env || env->size() == 0 ) return;

    const Envelope::Dimensions dim{ system.p.N_c, system.p.N_r, system.p.L_x, system.p.L_y, system.p.dx, system.p.dy };

    // Load every file-backed cache (temporal lists, spatial matrices, custom-move
    // point files) up front, regardless of the compute mode: the emitted envelope
    // helper needs the custom-move points even when the matrix itself is not
    // materialized on this path.
    env->prepareCache( system.filehandler, dim );

    // Shift a freshly uploaded FFT filter into place (DSL fft_shift kernel).
    const LaunchShape shift_shape = solver.getLaunchParameters( system.p.N_c, system.p.N_r );
    auto shift = [&]( const char* name, void* data ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::FftShift;
        KernelRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, size_t( system.p.N_c ) * system.p.N_r } );
        solver.dispatcher().jit().launch( key, m, 0, shift_shape, name, 0, 0 );
    };

    const std::string& n = slot.matrix;

    // State initial conditions: a state whose declared init references this slot
    // evaluates the envelope into its initial-condition host vector.
    bool handled_state = false;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( !initial_pass ) break;
        if ( !c.initial ) continue;
        const System::MatrixSlot* ms = matrix.registry().slot( c.name );
        if ( !ms ) continue;
        bool refs = false;
        for ( const System::InitLayer& l : ms->init )
            if ( ( l.kind == System::InitKind::Envelope || l.kind == System::InitKind::Copy ) && l.arg == n ) {
                refs = true;
                break;
            }
        if ( !refs ) continue;
        env->calculate( system.filehandler, c.initial->data(), Envelope::AllGroups,
                        dim, 0.0, cleared.insert( c.name ).second );
        handled_state = true;
    }
    if ( handled_state ) return;

    MatrixContainer::SlotHandle h = matrix.handleFor( n );

    // FFT filter: evaluate into a real host buffer (default 1.0) and shift.
    if ( h.tagged ) {
        if ( h.tagged->count() == 0 ) return; // not allocated (FFT off)
        const size_t N = size_t( system.p.N_c ) * system.p.N_r;
        Type::host_vector<Type::real> buffer( N, 1.0 );
        env->calculate( system.filehandler, buffer.data(), Envelope::AllGroups,
                        dim, 1.0 /* Default if no mask is applied */,
                        cleared.insert( n ).second );
        // The host buffer is fp64, but the tagged FFT mask lives in the runtime
        // DEVICE element type (fp16/fp32/fp64). Convert before uploading: a raw
        // fromHost() would reinterpret the doubles as floats and upload garbage,
        // which the FFT filter then multiplies in every step (and blows up).
        const DSL::VectorType elem = h.tagged->elem();
        std::vector<unsigned char> dev( N * DSL::vectorTypeSize( elem ) );
        switch ( elem ) {
            case DSL::VectorType::Float64:
                std::memcpy( dev.data(), buffer.data(), N * sizeof( double ) );
                break;
            case DSL::VectorType::Float32: {
                auto* out = reinterpret_cast<float*>( dev.data() );
                for ( size_t i = 0; i < N; ++i ) out[i] = static_cast<float>( buffer[i] );
                break;
            }
            case DSL::VectorType::Float16: {
                auto* out = reinterpret_cast<half_t*>( dev.data() );
                for ( size_t i = 0; i < N; ++i ) out[i] = halfFromFloat( static_cast<float>( buffer[i] ) );
                break;
            }
            default:
                break;
        }
        h.tagged->fromHost( dev.data(), dev.size() );
        shift( "FFT Shift", h.tagged->devicePtr() );
        // Mirror the shifted mask into the display matrix. The GUI's
        // syncDisplayMatrices() copies the display mask back into the tagged
        // filter buffer, so an unset display would clobber the filter mask.
        if ( h.real_mat && h.real_mat->getTotalSize() == N ) {
            std::vector<unsigned char> back( N * DSL::vectorTypeSize( elem ) );
            h.tagged->toHost( back.data() );
            Type::real* host = h.real_mat->getHostPtr( 0 );
            for ( size_t i = 0; i < N; ++i ) {
                switch ( elem ) {
                    case DSL::VectorType::Float64:
                        host[i] = reinterpret_cast<const double*>( back.data() )[i];
                        break;
                    case DSL::VectorType::Float32:
                        host[i] = reinterpret_cast<const float*>( back.data() )[i];
                        break;
                    case DSL::VectorType::Float16:
                        host[i] = halfToFloat( reinterpret_cast<const half_t*>( back.data() )[i] );
                        break;
                    default:
                        break;
                }
            }
            h.real_mat->hostToDeviceSync( 0 );
        }
        return;
    }

    // Operator chain: one ordered expression, evaluated on the host at the
    // CURRENT simulation time (per-term temporal factors are folded in). It is
    // re-uploaded every step by Solver::refreshChainEnvelopes().
    if ( env->isChain() ) {
        if ( h.real_mat ) {
            env->calculate( system.filehandler, h.real_mat->getHostPtr( 0 ), 0, dim, 0.0, true, system.p.t );
            h.real_mat->hostToDeviceSync( 0 );
            solver.dispatcher().synchronizeHalos( 0, h.real_mat->getSubgridDevicePtrs( 0 ), h.real_mat->deviceElemType() );
        } else if ( h.complex_mat ) {
            env->calculate( system.filehandler, h.complex_mat->getHostPtr( 0 ), 0, dim, 0.0, true, system.p.t );
            h.complex_mat->hostToDeviceSync( 0 );
            solver.dispatcher().synchronizeHalos( 0, h.complex_mat->getSubgridDevicePtrs( 0 ), h.complex_mat->deviceElemType() );
        }
        return;
    }

    // Cached matrix: compute it on the device from the SAME generated helper the
    // inline path uses (single source of truth). Falls back to the host
    // evaluator below when the slot is not expressible (file-loaded terms).
    // A DEVICE-computed slot is deliberately NOT materialized here: its kernel
    // inlines the envelope, so filling the matrix would be a second, redundant
    // evaluation. The matrix stays a display target only, and the GUI's matrix
    // panel offers an explicit opt-in recompute for visualization.
    if ( env->resolvedComputeMode() == Envelope::ComputeMode::Device ) {
        const System::MatrixDecl* md = System::activeDocument().matrix( slot.name );
        DSL::EnvSlotSpec probe;
        if ( md && System::envelopeComputeSpec( *env, slot.name, md->types, system.precision, probe ) ) {
            bool any_cached = false;
            for ( const DSL::EnvLayerSpec& l : probe.layers )
                if ( !l.inline_layer ) any_cached = true;
            if ( !any_cached ) {
                // Fully inline: the matrix is never read. Zero it for display.
                if ( h.real_mat ) h.real_mat->zeroDevice();
                else if ( h.complex_mat ) h.complex_mat->zeroDevice();
                return;
            }
            // Hybrid: fall through to fill the CACHED layers (the inline ones
            // are computed in the kernel and their matrix entry is unused).
        }
    }
    if ( fillEnvelopeOnDevice( solver, slot ) ) return;

    const bool clear = cleared.insert( n ).second;
    auto uploadReal = [&]( DeviceMatrix<Type::real>& m ) {
        const Type::uint32 groups = m.matrixCount();
        for ( Type::uint32 g = 0; g < groups; g++ ) {
            env->calculate( system.filehandler, m.getHostPtr( g ), (int)g, dim, 0.0, clear );
            m.hostToDeviceSync( g );
            solver.dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
        }
    };
    auto uploadComplex = [&]( DeviceMatrix<Type::complex>& m ) {
        const Type::uint32 groups = m.matrixCount();
        for ( Type::uint32 g = 0; g < groups; g++ ) {
            env->calculate( system.filehandler, m.getHostPtr( g ), (int)g, dim, 0.0, clear );
            m.hostToDeviceSync( g );
            solver.dispatcher().synchronizeHalos( 0, m.getSubgridDevicePtrs( g ), m.deviceElemType() );
        }
    };

    if ( h.real_mat ) { uploadReal( *h.real_mat ); return; }
    if ( h.complex_mat ) { uploadComplex( *h.complex_mat ); return; }
    // Declared-but-unbound slot with no state consumer: nothing to upload.
}

} // namespace

void reinitializeEnvelopeMatrices( Solver& solver ) {
    auto& system = solver.system;

    // One slot per `& envelope` matrix; each writes its own matrix (or the
    // initial-condition host vector of the state that copies it).
    std::set<std::string> cleared;
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || slot.envelope->size() == 0 ) {
            // A filter matrix whose `fft mask` names this slot has no mask.
            for ( const System::MatrixSlot& ms : solver.matrix.registry().slots() )
                if ( ms.fft_mask && *ms.fft_mask == slot.name )
                    PHOENIX::print::debug( "No fft mask provided for '" + slot.name + "' — filter skipped.", PHOENIX::print::Style::Secondary );
            continue;
        }
        // A slot asked to compute on the device but carrying a file-loaded term
        // cannot be expressed by the generator; fall back to the cached path and
        // say so (rather than silently ignoring the request).
        if ( slot.envelope->resolvedComputeMode() == Envelope::ComputeMode::Device ) {
            const System::MatrixDecl* m = System::activeDocument().matrix( slot.name );
            DSL::EnvSlotSpec probe;
            if ( !m || !System::envelopeComputeSpec( *slot.envelope, slot.name, m->types, system.precision, probe ) )
                PHOENIX::print::warn( "Envelope '" + slot.name
                                      + "' requested device compute but uses a file-loaded term; keeping the cached path." );
        }
        uploadEnvelopeSlot( solver, slot, cleared );
    }
}

void Solver::refreshChainEnvelopes() {
    // Only slots whose ordered operator chain must see the running value are
    // re-evaluated. Each writes its own matrix, so a fresh `cleared` set per
    // slot keeps `replace`/`multiply` semantics independent of slot order.
    for ( const System::EnvelopeSlot& slot : system.envelope_registry.slots() ) {
        if ( !slot.envelope || !slot.envelope->isChain() ) continue;
        std::set<std::string> cleared;
        uploadEnvelopeSlot( *this, slot, cleared, /*initial_pass=*/false );
    }
}

void Solver::initializeHaloMap() {
    PHOENIX::print::info( "Initializing Halo Map..." );

    // The cross-subgrid copy list (4 ints per copied element) is pure geometry,
    // built by the shared helper so the autotuner can rebuild it per candidate
    // layout. The span form (buildHaloMap) is the readable description; this
    // expansion is what the device kernel consumes (see buildHaloCopies).
    const std::vector<int> halo_copies = buildHaloCopies( system.p.subgrid_N_r, system.p.subgrid_N_c,
                                                          system.p.halo_size, system.p.subgrids_columns,
                                                          system.p.subgrids_rows );
    PHOENIX::print::debug( "Designated number of halo copy elements: "
                               + std::to_string( halo_copies.size() / kHaloCopyStride ),
                           PHOENIX::print::Style::Secondary );
    // Host copy first (its size drives the launch geometry), then upload.
    matrix.halo_map_host = halo_copies;
    matrix.halo_map.ensure( dispatcher(), DSL::VectorType::Int32, halo_copies.size(), "halo_map" );
    matrix.halo_map.fromHost( halo_copies.data(), halo_copies.size() * sizeof( int ) );
}

bool Solver::ensureMatrix( const std::string& name, int groups ) {
    if ( !matrix.ensure( name, groups ) )
        return false;

    // The hot-path envelope binding list must reflect the new storage.
    std::vector<std::string> env_names;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) env_names.push_back( s.name );
    matrix.buildEnvelopeBindings( env_names );

    // The execution plan bound the old (or absent) storage; re-record it.
    parameters_are_dirty.store( true );
    PHOENIX::print::info( "Allocated matrix '" + name + "' on demand" );
    return true;
}

bool Solver::refreshGuardsAndReconcile() {
    // 1. Re-evaluate the guard map from the live parameter/envelope state.
    const bool guards_changed = system.refreshGuards();

    // 2. Current group count per declared envelope slot (drives which active
    //    envelope matrices need storage).
    std::map<std::string, int> envelope_groups;
    for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() )
        envelope_groups[s.name] = ( s.envelope ? s.envelope->groupSize() : 0 );

    // 3. Remember which state components already existed so a newly
    //    materialized one can be given its declared initial condition below.
    std::vector<std::string> states_before;
    for ( const MatrixContainer::StateComponent& c : matrix.components() )
        states_before.push_back( c.name );
    std::vector<std::string> regen_before;
    for ( const MatrixContainer::RegenField& rf : matrix.regenFields() )
        regen_before.push_back( rf.name );

    // 4. Rebuild the allocation gate and materialize newly-active slots (a
    //    guard flip, or an envelope that grew a group count).
    const bool alloc_changed = matrix.reconcileAllocation( system.guard_defines, envelope_groups );

    if ( !guards_changed && !alloc_changed ) return false;

    // 5. The hot-path envelope bindings may reference storage that only now
    //    exists (e.g. a pump envelope added mid-run).
    if ( alloc_changed ) {
        std::vector<std::string> env_names;
        for ( const System::EnvelopeSlot& s : system.envelope_registry.slots() ) env_names.push_back( s.name );
        matrix.buildEnvelopeBindings( env_names );
    }

    // 6. Re-evaluate every envelope into its matrix. An envelope's storage can
    //    pre-exist with zero groups (allocated at startup) and only become
    //    populated when the feature is switched on, so this must run on a guard
    //    flip too, not only on a fresh allocation. It is what makes a mid-run
    //    envelope addition reach the device on the headless timeline path, where
    //    no GUI editor uploads it explicitly; it also refreshes the
    //    initial-condition host vectors a newly materialized state reads below.
    reinitializeEnvelopeMatrices( *this );

    // A state component that only just materialized would start at zero; seed it
    // from its declared `& init` layers so e.g. the reservoir is filled from
    // `initial_reservoir` rather than left empty — exactly like startup.
    bool new_state = false;
    for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
        if ( std::find( states_before.begin(), states_before.end(), c.name ) == states_before.end() ) {
            new_state = true;
            break;
        }
    }
    if ( new_state ) {
        for ( const MatrixContainer::StateComponent& c : matrix.components() ) {
            if ( std::find( states_before.begin(), states_before.end(), c.name ) != states_before.end() ) continue;
            if ( !c.initial || !c.current ) continue;
            c.current->setTo( *c.initial );
            c.current->hostToDeviceSync();
            if ( c.buffer ) {
                c.buffer->setTo( *c.initial );
                c.buffer->hostToDeviceSync();
            }
            dispatcher().synchronizeHalos( 0, c.current->getSubgridDevicePtrs(), c.current->deviceElemType() );
        }
    }

    // 7. A freshly materialized regen field has no generated data yet; zero it
    //    so a first read before the next regenerate cannot hit uninitialized
    //    device memory. (Already-active fields keep their current noise.)
    if ( alloc_changed ) {
        for ( const MatrixContainer::RegenField& rf : matrix.regenFields() ) {
            if ( std::find( regen_before.begin(), regen_before.end(), rf.name ) != regen_before.end() ) continue;
            if ( rf.grid ) rf.grid->zeroDevice();
            if ( rf.full ) rf.full->zeroDevice();
        }
    }

    // 8. Re-emit the kernels with the new guard `#define`s / bindings and
    //    re-record the plan on the next step.
    parameters_are_dirty.store( true );
    PHOENIX::print::info( "Structural change applied: re-emitting kernels"
                          + std::string( guards_changed ? " (guards changed)" : "" )
                          + std::string( alloc_changed ? " (matrices allocated)" : "" ) );
    return true;
}

} // namespace PHOENIX