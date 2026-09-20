#pragma once
#include <map>
#include <string>
#include "core/types.hpp"
#include "solver/device_matrix.hpp"
#include "solver/subgrid_geometry.hpp"
#include "backend/dispatcher.hpp"
#include "solver/tagged_device_buffer.hpp"
#include "solver/state_components.hpp"
#include "system/definition/matrix_registry.hpp"
#include "system/definition/active_system.hpp"

namespace PHOENIX {

// Maps the family + runtime precision ceiling to the device element type the
// DeviceMatrix device buffers are allocated at (complex family: Complex64 under
// FP64, else Complex32; real family: Float64/Float32/Float16 by the ceiling).
inline DSL::VectorType deviceElemFor( bool complex_family, DSL::PrecisionCeiling ceiling ) {
    if ( complex_family )
        return ceiling == DSL::PrecisionCeiling::FP64 ? DSL::VectorType::Complex64 : DSL::VectorType::Complex32;
    switch ( ceiling ) {
        case DSL::PrecisionCeiling::FP64: return DSL::VectorType::Float64;
        case DSL::PrecisionCeiling::FP32: return DSL::VectorType::Float32;
        case DSL::PrecisionCeiling::FP16: return DSL::VectorType::Float16;
    }
    return DSL::VectorType::Float64;
}

struct MatrixContainer {
    // Cache triggers
    bool use_twin_mode, use_fft, use_stochastic, use_reservoir;

    // Wavefunction and Reservoir Matrices.
    PHOENIX::DeviceMatrix<Type::complex> wavefunction_plus, wavefunction_minus, reservoir_plus, reservoir_minus;
    // Corresponding Buffer Matrices
    PHOENIX::DeviceMatrix<Type::complex> buffer_wavefunction_plus, buffer_wavefunction_minus, buffer_reservoir_plus, buffer_reservoir_minus;
    // Corresponding initial States. These are simple host vectors, not CUDAMatrices.
    PHOENIX::Type::host_vector<Type::complex> initial_state_plus, initial_state_minus, initial_reservoir_plus, initial_reservoir_minus;

    // Pump, Pulse and Potential Matrices. These are vectors of CUDAMatrices.
    PHOENIX::DeviceMatrix<Type::complex> pulse_plus, pulse_minus;
    PHOENIX::DeviceMatrix<Type::real> pump_plus, pump_minus, potential_plus, potential_minus;

    // FFT Matrices. These are tagged device buffers (runtime element type),
    // not CUDAMatrices.
    PHOENIX::TaggedDeviceBuffer fft_plus, fft_minus;
    PHOENIX::TaggedDeviceBuffer fft_mask_plus, fft_mask_minus;
    // Display mirrors for FFT matrices (host+device, used only for GUI sync).
    PHOENIX::DeviceMatrix<Type::complex> fft_display_plus, fft_display_minus;
    PHOENIX::DeviceMatrix<Type::real> fft_mask_display_plus, fft_mask_display_minus;

    // Random Number generator and buffer. The per-step noise is generated on the
    // FULL grid (so correlated noise stays continuous across subgrid boundaries)
    // and scattered into `random_number` with toSubgrids(); its halos are then
    // synchronized like any other matrix. `random_number_full` is the full-grid
    // staging buffer the RNG fills.
    PHOENIX::DeviceMatrix<Type::complex> random_number;
    PHOENIX::TaggedDeviceBuffer random_number_full;

    // RK45 Style Error Matrix.
    PHOENIX::DeviceMatrix<Type::real> rk_error;

    // K Matrices. These are vectors of CUDAMatrices.
    PHOENIX::DeviceMatrix<Type::complex> k_wavefunction_plus, k_wavefunction_minus, k_reservoir_plus, k_reservoir_minus;

    // Halo Map
    // The halo map lives in a backend Buffer, not a thrust device_vector: it is
    // handed to a DSL kernel as a binding, so it must be allocated by the ACTIVE
    // backend. A thrust vector is always a CUDA allocation, which a Vulkan run
    // would pass to a shader as an address belonging to no Vulkan buffer.
    // `halo_map_host` keeps the host copy (the size is needed on the host, and
    // it is written once at initialization).
    TaggedDeviceBuffer halo_map;
    std::vector<int> halo_map_host;

    // C1 subplan 04: the declared-slot registry built in constructAll(). It is
    // the description of what the active system owns (name, role, element
    // family, group count, init layers, allocation gate) and drives allocation;
    // the concrete DeviceMatrix members above are the typed handle cache the
    // solver hot path uses during migration (subplan 10 makes them generic).
    PHOENIX::System::MatrixRegistry registry_;

    // C1 subplan 10: a resolved state component. Built once in constructAll()
    // from the declared `state` slots (in declaration order), so the solver
    // operations (swap/drain/restore/normalize/FFT-filter) iterate handles
    // rather than naming GP matrices. The pointer fields are the typed handle
    // cache during the migration; only constructAll() still knows which GP
    // member a declared name maps to.
    struct StateComponent {
        std::string name;    // declared matrix name
        int slot_index = -1; // index into registry_.slots()
        bool normalize = false; // `& normalize`: imaginary-time normalization target
        // C1 subplan 11: reservoir components do not participate in the adaptive
        // error norm (the GP error estimate integrates the wavefunctions only).
        // Recorded here so the step verbs stay free of GP name heuristics.
        bool reservoir = false;

        // Optional FFT filter scratch (from an `fft filter_by <mask>` slot bound
        // to this component). `has_fft` is false when the component has none.
        bool has_fft = false;
        TaggedDeviceBuffer* fft = nullptr;
        TaggedDeviceBuffer* fft_mask = nullptr;

        // Current/buffer/k-stage storage and the initial-condition host vector.
        DeviceMatrix<Type::complex>* current = nullptr;
        DeviceMatrix<Type::complex>* buffer = nullptr;
        DeviceMatrix<Type::complex>* kstage = nullptr;
        Type::host_vector<Type::complex>* initial = nullptr;

        DeviceMatrix<Type::complex>& matrixFor( BufferRole role ) const {
            return role == BufferRole::Buffer ? *buffer : *current;
        }
    };

    // The ordered declared state components (D-C1-12/13). Empty until
    // constructAll() runs.
    std::vector<StateComponent> state_components_;
    const std::vector<StateComponent>& components() const { return state_components_; }

    // Declared state slot names (active or gated off), in declaration order.
    std::vector<std::string> declared_state_names_;

    // C1 subplan 11: every DECLARED state slot name, active or gated off. The
    // step verbs bind one accessor pair per declared slot so a kernel's declared
    // parameters are always satisfied; a gated-off slot has no storage and gets
    // a null placeholder (its guard's `#if` removes every use). Precomputed at
    // startup so the hot path allocates nothing.
    const std::vector<std::string>& declaredStateComponents() const { return declared_state_names_; }

    // The active handle for a declared state component, or nullptr when the slot
    // is gated off (not allocated).
    const StateComponent* component( const std::string& name ) const {
        for ( const StateComponent& c : state_components_ )
            if ( c.name == name ) return &c;
        return nullptr;
    }

    const PHOENIX::System::MatrixRegistry& registry() const { return registry_; }
    // Ordered indices of the declared `state` matrices (consumed by 10/11).
    std::vector<int> stateComponents() const { return registry_.stateComponents(); }

    // C1 subplan 09: resolve a declared matrix slot name to the concrete typed
    // storage it is bound to — the same mapping constructAll() allocates by.
    // The GUI registries use this to stay document-driven without duplicating
    // the GP member names. `bound` is false for declared-but-unbound slots (the
    // temporal-amplitude matrices, owned by subplan 08's amplitude vector).
    // `state` marks a state component and carries its `initial_state_*` host
    // vector so the envelope registry can bind the initial-condition target.
    struct SlotHandle {
        DeviceMatrix<Type::complex>*      complex_mat  = nullptr;
        DeviceMatrix<Type::real>*         real_mat     = nullptr;
        Type::host_vector<Type::complex>* initial_host = nullptr;
        // Raw FFT scratch/mask buffer (complex for `fft*`, real for `fft_mask*`).
        // The display DeviceMatrix mirrors above are only synced while rendering;
        // output/history must read the actual buffer, so it is carried here too.
        TaggedDeviceBuffer*               tagged       = nullptr;
        bool                              tagged_complex = false;
        bool                              state        = false;
        bool                              bound        = false;
    };

    SlotHandle handleFor( const std::string& name ) {
        SlotHandle h;
        auto stateComplex = [&]( DeviceMatrix<Type::complex>& m, Type::host_vector<Type::complex>& init ) {
            h.complex_mat  = &m;
            h.initial_host = &init;
            h.state        = true;
            h.bound        = true;
        };
        if ( name == "psi" || name == "psi_plus" )        { stateComplex( wavefunction_plus, initial_state_plus ); return h; }
        if ( name == "psi_minus" )                        { stateComplex( wavefunction_minus, initial_state_minus ); return h; }
        if ( name == "n" || name == "n_plus" )            { stateComplex( reservoir_plus, initial_reservoir_plus ); return h; }
        if ( name == "n_minus" )                          { stateComplex( reservoir_minus, initial_reservoir_minus ); return h; }
        if ( name == "pump" || name == "pump_plus" )      { h.real_mat = &pump_plus;      h.bound = true; return h; }
        if ( name == "pump_minus" )                       { h.real_mat = &pump_minus;     h.bound = true; return h; }
        if ( name == "pulse" || name == "pulse_plus" )    { h.complex_mat = &pulse_plus;  h.bound = true; return h; }
        if ( name == "pulse_minus" )                      { h.complex_mat = &pulse_minus; h.bound = true; return h; }
        if ( name == "potential" || name == "potential_plus" ) { h.real_mat = &potential_plus;  h.bound = true; return h; }
        if ( name == "potential_minus" )                  { h.real_mat = &potential_minus; h.bound = true; return h; }
        if ( name == "fft" || name == "fft_plus" )        { h.complex_mat = &fft_display_plus;  h.tagged = &fft_plus; h.tagged_complex = true; h.bound = true; return h; }
        if ( name == "fft_minus" )                        { h.complex_mat = &fft_display_minus; h.tagged = &fft_minus; h.tagged_complex = true; h.bound = true; return h; }
        if ( name == "fft_mask" || name == "fft_mask_plus" ) { h.real_mat = &fft_mask_display_plus;  h.tagged = &fft_mask_plus; h.bound = true; return h; }
        if ( name == "fft_mask_minus" )                   { h.real_mat = &fft_mask_display_minus; h.tagged = &fft_mask_minus; h.bound = true; return h; }
        if ( name == "rk_error" )                         { h.real_mat = &rk_error;       h.bound = true; return h; }
        if ( name == "dW" || name == "random_number" )    { h.complex_mat = &random_number; h.bound = true; return h; }
        return h;
    }

// User Defined Matrices
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, name ) PHOENIX::DeviceMatrix<type> name;
    MATRIX_LIST
    #undef X
#endif

    // Empty Constructor
    MatrixContainer() = default;

    // Owns CUDAMatrices (GPU memory). Move-only: copying would double-account
    // device memory and duplicate GPU allocations. Explicit for clarity.
    MatrixContainer( const MatrixContainer& ) = delete;
    MatrixContainer& operator=( const MatrixContainer& ) = delete;
    MatrixContainer( MatrixContainer&& ) = default;
    MatrixContainer& operator=( MatrixContainer&& ) = default;
    ~MatrixContainer() = default;

    // Construction Chain.
    // Persistence: every matrix is persistent_device (device-resident compute).
    // The GUI display set additionally keeps a host mirror (persistent_host)
    // while rendering is active (render_active); headless runs keep only the
    // device side (host mirror transient, freed after sync). The K (stage)
    // matrices are pure compute scratch: device-only.
    // `precision` is the runtime device-precision ceiling: it selects the
    // device element type of every buffer (see deviceElemFor).
    void constructAll( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, const int N_c, const int N_r, bool use_twin_mode, bool use_fft, bool use_stochastic, bool use_reservoir, int k_max, const int n_pulses_plus, const int n_pumps_plus, const int n_potentials_plus, const int n_pulses_minus, const int n_pumps_minus, const int n_potentials_minus, const int subgrids_columns, const int subgrids_rows, const int halo_size, bool render_active, const std::map<std::string, int>& guard_defines = {} ) {
        // Cache triggers
        this->use_twin_mode = use_twin_mode;
        this->use_fft = use_fft;
        this->use_stochastic = use_stochastic;
        this->use_reservoir = use_reservoir;

        const BufferPersistence display = render_active ? BufferPersistence::PersistentBoth : BufferPersistence::PersistentDevice;
        const BufferPersistence compute = BufferPersistence::PersistentDevice;

        const DSL::VectorType complex_elem = deviceElemFor( true, precision );
        const DSL::VectorType real_elem = deviceElemFor( false, precision );

        // C1 subplan 04: build the declared-slot registry from the active system
        // document and allocate what it declares. Slots whose storage is not
        // bound yet (the temporal-amplitude matrices and `dW`, owned by subplans
        // 07/08) are skipped; derived storage (buffers, k-stages, display
        // mirrors, full-grid staging) is allocated alongside its slot.
        PHOENIX::System::MatrixBuildOptions build;
        build.N_c = (Type::uint32)N_c;
        build.N_r = (Type::uint32)N_r;
        build.ceiling = precision;
        build.groups_plus = std::max( 1, n_pulses_plus );
        build.groups_minus = std::max( 1, n_pulses_minus );
        build.use_twin_mode = use_twin_mode;
        build.use_reservoir = use_reservoir;
        build.use_fft = use_fft;
        build.use_stochastic = use_stochastic;
        build.guards = guard_defines;
        registry_.build( PHOENIX::System::activeDocument(), build );
        state_components_.clear();
        declared_state_names_.clear();
        for ( int ci : registry_.stateComponents() )
            declared_state_names_.push_back( registry_.slot( (std::size_t)ci ).name );

        // C1 subplan 10: append a declared state component to the ordered handle
        // list as its storage is constructed. `normalize` is read from the
        // declared slot (D-C1-28).
        auto addComponent = [&]( const std::string& name, PHOENIX::DeviceMatrix<Type::complex>& cur,
                                 PHOENIX::DeviceMatrix<Type::complex>& buf, PHOENIX::DeviceMatrix<Type::complex>& k,
                                 PHOENIX::Type::host_vector<Type::complex>& init, bool reservoir ) {
            StateComponent c;
            c.name = name;
            c.slot_index = registry_.find( name );
            if ( c.slot_index >= 0 )
                c.normalize = registry_.slot( (std::size_t)c.slot_index ).normalize;
            c.reservoir = reservoir;
            c.current = &cur;
            c.buffer = &buf;
            c.kstage = &k;
            c.initial = &init;
            state_components_.push_back( c );
        };

        // Bind a component's FFT scratch/mask (declared on an `fft filter_by`
        // slot). Matched by name: gpscalar spells the component `psi`/`n`,
        // gptetm `psi_plus`/`psi_minus`/... .
        auto bindFft = [&]( const std::string& component_name, PHOENIX::TaggedDeviceBuffer& fft,
                            PHOENIX::TaggedDeviceBuffer& mask ) {
            for ( StateComponent& c : state_components_ ) {
                if ( c.name != component_name ) continue;
                c.has_fft = true;
                c.fft = &fft;
                c.fft_mask = &mask;
            }
        };

        auto constructSubgridComplex = [&]( PHOENIX::DeviceMatrix<Type::complex>& m, const std::string& name, Type::uint32 groups, BufferPersistence p ) {
            m.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, name, groups, p );
        };
        auto constructSubgridReal = [&]( PHOENIX::DeviceMatrix<Type::real>& m, const std::string& name, Type::uint32 groups, BufferPersistence p ) {
            m.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, real_elem, name, groups, p );
        };

        bool constructed_rk_error = false;

        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            if ( !slot.active ) continue;
            const std::string& n = slot.name;

            // MARK: State components (role == state)
            if ( n == "psi" || n == "psi_plus" ) {
                constructSubgridComplex( wavefunction_plus, "wavefunction_plus", 1, display );
                constructSubgridComplex( buffer_wavefunction_plus, "buffer_wavefunction_plus", 1, display );
                initial_state_plus = PHOENIX::Type::host_vector<Type::complex>( (size_t)N_c * N_r );
                constructSubgridComplex( k_wavefunction_plus, "k_wavefunction_plus_" + std::to_string( k_max ), (Type::uint32)k_max, compute );
                addComponent( n, wavefunction_plus, buffer_wavefunction_plus, k_wavefunction_plus, initial_state_plus, /*reservoir=*/false );
                continue;
            }
            if ( n == "psi_minus" ) {
                constructSubgridComplex( wavefunction_minus, "wavefunction_minus", 1, display );
                constructSubgridComplex( buffer_wavefunction_minus, "buffer_wavefunction_minus", 1, display );
                initial_state_minus = PHOENIX::Type::host_vector<Type::complex>( (size_t)N_c * N_r );
                constructSubgridComplex( k_wavefunction_minus, "k_wavefunction_minus_" + std::to_string( k_max ), (Type::uint32)k_max, compute );
                addComponent( n, wavefunction_minus, buffer_wavefunction_minus, k_wavefunction_minus, initial_state_minus, /*reservoir=*/false );
                continue;
            }
            if ( n == "n" || n == "n_plus" ) {
                constructSubgridComplex( reservoir_plus, "reservoir_plus", 1, display );
                constructSubgridComplex( buffer_reservoir_plus, "buffer_reservoir_plus", 1, display );
                initial_reservoir_plus = PHOENIX::Type::host_vector<Type::complex>( (size_t)N_c * N_r );
                constructSubgridComplex( k_reservoir_plus, "k_reservoir_plus_" + std::to_string( k_max ), (Type::uint32)k_max, compute );
                addComponent( n, reservoir_plus, buffer_reservoir_plus, k_reservoir_plus, initial_reservoir_plus, /*reservoir=*/true );
                continue;
            }
            if ( n == "n_minus" ) {
                constructSubgridComplex( reservoir_minus, "reservoir_minus", 1, display );
                constructSubgridComplex( buffer_reservoir_minus, "buffer_reservoir_minus", 1, display );
                initial_reservoir_minus = PHOENIX::Type::host_vector<Type::complex>( (size_t)N_c * N_r );
                constructSubgridComplex( k_reservoir_minus, "k_reservoir_minus_" + std::to_string( k_max ), (Type::uint32)k_max, compute );
                addComponent( n, reservoir_minus, buffer_reservoir_minus, k_reservoir_minus, initial_reservoir_minus, /*reservoir=*/true );
                continue;
            }

            // MARK: Input envelope matrices
            if ( n == "pump" || n == "pump_plus" ) {
                constructSubgridReal( pump_plus, "pump_plus", (Type::uint32)n_pumps_plus, display );
                continue;
            }
            if ( n == "pump_minus" ) {
                constructSubgridReal( pump_minus, "pump_minus", (Type::uint32)n_pumps_minus, display );
                continue;
            }
            if ( n == "pulse" || n == "pulse_plus" ) {
                constructSubgridComplex( pulse_plus, "pulse_plus", (Type::uint32)n_pulses_plus, display );
                continue;
            }
            if ( n == "pulse_minus" ) {
                constructSubgridComplex( pulse_minus, "pulse_minus", (Type::uint32)n_pulses_minus, display );
                continue;
            }
            if ( n == "potential" || n == "potential_plus" ) {
                constructSubgridReal( potential_plus, "potential_plus", (Type::uint32)n_potentials_plus, display );
                continue;
            }
            if ( n == "potential_minus" ) {
                constructSubgridReal( potential_minus, "potential_minus", (Type::uint32)n_potentials_minus, display );
                continue;
            }

            // MARK: Auxiliary matrices
            if ( n == "fft" || n == "fft_plus" ) {
                if ( !use_fft ) continue;
                fft_plus.construct( dispatcher, complex_elem, N_c * N_r, "fft_plus", compute );
                fft_display_plus.construct( dispatcher, N_r, N_c, 1, 1, 0, complex_elem, "fft_display_plus", 1, display );
                bindFft( "psi", fft_plus, fft_mask_plus );
                bindFft( "psi_plus", fft_plus, fft_mask_plus );
                continue;
            }
            if ( n == "fft_minus" ) {
                if ( !use_fft ) continue;
                fft_minus.construct( dispatcher, complex_elem, N_c * N_r, "fft_minus", compute );
                fft_display_minus.construct( dispatcher, N_r, N_c, 1, 1, 0, complex_elem, "fft_display_minus", 1, display );
                bindFft( "psi_minus", fft_minus, fft_mask_minus );
                continue;
            }
            if ( n == "fft_mask" || n == "fft_mask_plus" ) {
                if ( !use_fft ) continue;
                fft_mask_plus.construct( dispatcher, real_elem, N_c * N_r, "fft_mask_plus", compute );
                fft_mask_display_plus.construct( dispatcher, N_r, N_c, 1, 1, 0, real_elem, "fft_mask_display_plus", 1, display );
                continue;
            }
            if ( n == "fft_mask_minus" ) {
                if ( !use_fft ) continue;
                fft_mask_minus.construct( dispatcher, real_elem, N_c * N_r, "fft_mask_minus", compute );
                fft_mask_display_minus.construct( dispatcher, N_r, N_c, 1, 1, 0, real_elem, "fft_mask_display_minus", 1, display );
                continue;
            }
            // C1 subplan 07: the regen noise matrix is `dW` (renamed from the
            // retired hard-coded `random_number`). Its storage is the existing
            // per-subgrid `random_number` + full-grid `random_number_full`
            // staging buffer the device RNG fills.
            if ( n == "dW" || n == "random_number" ) {
                constructSubgridComplex( random_number, "dW", 1, compute );
                random_number_full.construct( dispatcher, complex_elem, size_t( N_c ) * size_t( N_r ), "dW_full", compute );
                continue;
            }
            if ( n == "rk_error" ) {
                constructSubgridReal( rk_error, "rk_error", 1, display );
                constructed_rk_error = true;
                continue;
            }
            // `dW` and the temporal-amplitude matrices are declared but not yet
            // bound (subplans 07/08 own their storage).
        }

        // The adaptive-step error matrix is required by every RK iterator even
        // when the active system does not declare it (historical behaviour).
        if ( !constructed_rk_error )
            constructSubgridReal( rk_error, "rk_error", 1, display );

        // Construct the halo map. The exact span count is 2*subgrid_N_r + 6*halo
        // (buildHaloMap's row-span form), NOT the full-grid perimeter of the
        // retired per-cell map — that formula over-allocated by ~an order of
        // magnitude on large grids.
        const Type::uint32 subgrid_N_r_ = Type::uint32( N_r ) / subgrids_rows;
        const Type::uint32 halo_span_count = haloMapSpanCount( subgrid_N_r_, halo_size );
        halo_map_host.assign( size_t( halo_span_count ) * kHaloMapStride, 0 );
        halo_map.construct( dispatcher, DSL::VectorType::Int32, halo_map_host.size(), "halo_map",
                            BufferPersistence::PersistentDevice );
    }

    struct Pointers {
        // Wavefunction and Reservoir Matrices
        void* wavefunction_plus = nullptr;
        void* wavefunction_minus = nullptr;
        void* reservoir_plus = nullptr;
        void* reservoir_minus = nullptr;
        // Corresponding Buffer Matrices
        void* buffer_wavefunction_plus = nullptr;
        void* buffer_wavefunction_minus = nullptr;
        void* buffer_reservoir_plus = nullptr;
        void* buffer_reservoir_minus = nullptr;

        // Pump, Pulse and Potential Matrices
        void* pump_plus = nullptr;
        void* pump_minus = nullptr;
        void* pulse_plus = nullptr;
        void* pulse_minus = nullptr;
        void* potential_plus = nullptr;
        void* potential_minus = nullptr;

        // K Matrices
        void* k_wavefunction_plus = nullptr;
        void* k_wavefunction_minus = nullptr;
        void* k_reservoir_plus = nullptr;
        void* k_reservoir_minus = nullptr;

        // FFT Matrices
        void* fft_plus = nullptr;
        void* fft_minus = nullptr;
        void* fft_mask_plus = nullptr;
        void* fft_mask_minus = nullptr;

        // Random Number generator and buffer
        void* random_number = nullptr;

        // RK Error
        void* rk_error = nullptr;

        // Halo Map
        int* halo_map = nullptr;

        // Custom Components
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, ptrstruct, name, size_scaling, condition_for_construction ) void* name = nullptr;
        MATRIX_LIST
    #undef X
#endif

        // Nullptr
        std::nullptr_t discard = nullptr;
    };

    Pointers pointers( const Type::uint32 subgrid ) {
        Pointers ptrs;

        // MARK: Plus Component
        // Wavefunction and Reservoir Matrices. Only the Plus components are initialized here. If the twin mode is enabled, the minus components are initialized in the next step.
        // The kernels can then check for nullptr and use the minus components if they are not nullptr.
        ptrs.wavefunction_plus = wavefunction_plus.getDevicePtr( subgrid );
        ptrs.buffer_wavefunction_plus = buffer_wavefunction_plus.getDevicePtr( subgrid );

        ptrs.reservoir_plus = reservoir_plus.getDevicePtr( subgrid );
        ptrs.buffer_reservoir_plus = buffer_reservoir_plus.getDevicePtr( subgrid );

        // Pump, Pulse and Potential Matrices
        ptrs.pump_plus = pump_plus.getDevicePtr( subgrid );
        ptrs.pulse_plus = pulse_plus.getDevicePtr( subgrid );
        ptrs.potential_plus = potential_plus.getDevicePtr( subgrid );

        // K Matrices
        ptrs.k_wavefunction_plus = k_wavefunction_plus.getDevicePtr( subgrid );
        ptrs.k_reservoir_plus = k_reservoir_plus.getDevicePtr( subgrid );

        // FFT Matrices
        ptrs.fft_plus = fft_plus.devicePtr();
        if ( use_fft ) {
            ptrs.fft_mask_plus = fft_mask_plus.devicePtr();
        }

        // MARK: Independent Components
        if ( use_stochastic ) {
            ptrs.random_number = random_number.getDevicePtr( subgrid );
        }

        ptrs.rk_error = rk_error.getDevicePtr( subgrid );

        // Halo Map
        ptrs.halo_map = static_cast<int*>( halo_map.devicePtr() );

        // User Defined Matrices
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, ptrstruct, name, size_scaling, condition_for_construction ) ptrs.name = name.getDevicePtr( subgrid );
        MATRIX_LIST
    #undef X
#endif

        // MARK: Minus Component
        if ( not use_twin_mode )
            return ptrs;

        // Wavefunction and Reservoir Matrices
        ptrs.wavefunction_minus = wavefunction_minus.getDevicePtr( subgrid );
        ptrs.reservoir_minus = reservoir_minus.getDevicePtr( subgrid );
        ptrs.buffer_wavefunction_minus = buffer_wavefunction_minus.getDevicePtr( subgrid );
        ptrs.buffer_reservoir_minus = buffer_reservoir_minus.getDevicePtr( subgrid );

        // Pump, Pulse and Potential Matrices
        ptrs.pump_minus = pump_minus.getDevicePtr( subgrid );
        ptrs.pulse_minus = pulse_minus.getDevicePtr( subgrid );
        ptrs.potential_minus = potential_minus.getDevicePtr( subgrid );

        // K Matrices
        ptrs.k_wavefunction_minus = k_wavefunction_minus.getDevicePtr( subgrid );
        ptrs.k_reservoir_minus = k_reservoir_minus.getDevicePtr( subgrid );

        // FFT Matrices
        ptrs.fft_minus = fft_minus.devicePtr();
        if ( use_fft ) {
            ptrs.fft_mask_minus = fft_mask_minus.devicePtr();
        }

        return ptrs;
    }
};

} // namespace PHOENIX
