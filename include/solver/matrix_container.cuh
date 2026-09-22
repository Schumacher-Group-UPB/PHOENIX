#pragma once

/**
 * @file matrix_container.cuh
 * @brief The MatrixContainer: owner of every compute matrix of a run.
 */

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

/**
 * @brief Map a matrix family and the runtime precision ceiling to the device
 *        element type its DeviceMatrix buffers are allocated at.
 *
 * Complex family: Complex64 under FP64, else Complex32. Real family: Float64 /
 * Float32 / Float16 by the ceiling.
 */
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

/**
 * @brief Owns every compute matrix of a run: the state components, their
 *        buffers and K stages, the input envelope matrices, the FFT/FFT-mask
 *        buffers, the RNG noise buffer, the error matrix and the halo map.
 *
 * Allocation is document-driven: constructAll() builds the declared-slot
 * registry from the active system and allocates what it declares. The typed
 * DeviceMatrix members below are the handle cache the solver hot path reads.
 * Move-only: owns backend device allocations.
 */
struct MatrixContainer {
    bool use_twin_mode, use_fft, use_stochastic, use_reservoir; ///< feature flags cached from constructAll()

    /** Current state matrices and their step buffers, plus/minus polarizations. */
    PHOENIX::DeviceMatrix<Type::complex> wavefunction_plus, wavefunction_minus, reservoir_plus, reservoir_minus;
    PHOENIX::DeviceMatrix<Type::complex> buffer_wavefunction_plus, buffer_wavefunction_minus, buffer_reservoir_plus, buffer_reservoir_minus;
    /** Initial conditions, held on the host; the device state is uploaded from them. */
    PHOENIX::Type::host_vector<Type::complex> initial_state_plus, initial_state_minus, initial_reservoir_plus, initial_reservoir_minus;

    /** Input envelope matrices; one grid per declared group. */
    PHOENIX::DeviceMatrix<Type::complex> pulse_plus, pulse_minus;
    PHOENIX::DeviceMatrix<Type::real> pump_plus, pump_minus, potential_plus, potential_minus;

    /** FFT buffers: tagged device buffers (runtime element type). */
    PHOENIX::TaggedDeviceBuffer fft_plus, fft_minus;
    PHOENIX::TaggedDeviceBuffer fft_mask_plus, fft_mask_minus;
    /** Display mirrors for FFT matrices (host+device, used only for GUI sync). */
    PHOENIX::DeviceMatrix<Type::complex> fft_display_plus, fft_display_minus;
    PHOENIX::DeviceMatrix<Type::real> fft_mask_display_plus, fft_mask_display_minus;

    /**
     * Random Number generator and buffer. The per-step noise is generated on the
     * FULL grid (so correlated noise stays continuous across subgrid boundaries)
     * and scattered into `random_number` with toSubgrids(); its halos are then
     * synchronized like any other matrix. `random_number_full` is the full-grid
     * staging buffer the RNG fills.
     */
    PHOENIX::DeviceMatrix<Type::complex> random_number;
    PHOENIX::TaggedDeviceBuffer random_number_full;

    /** Adaptive-step error estimate. */
    PHOENIX::DeviceMatrix<Type::real> rk_error;

    /** K-stage storage for every state component. */
    PHOENIX::DeviceMatrix<Type::complex> k_wavefunction_plus, k_wavefunction_minus, k_reservoir_plus, k_reservoir_minus;

    /**
     * The halo map is handed to a DSL kernel as a binding, so it must be
     * allocated by the ACTIVE backend (a CUDA-only allocation would be passed to
     * a Vulkan shader as an address belonging to no Vulkan buffer).
     * `halo_map_host` keeps the host copy; its size is needed on the host.
     */
    TaggedDeviceBuffer halo_map;
    std::vector<int> halo_map_host;

    /**
     * Description of what the active system owns (name, role, element family,
     * group count, init layers, allocation gate), built in constructAll() and
     * used to drive allocation.
     */
    PHOENIX::System::MatrixRegistry registry_;

    /**
     * @brief A resolved state component.
     *
     * Built once in constructAll() from the declared `state` slots in
     * declaration order, so solver operations (swap / drain / restore /
     * normalize / FFT-filter) iterate handles instead of naming GP matrices.
     */
    struct StateComponent {
        std::string name;    ///< declared matrix name
        int slot_index = -1; ///< index into registry_.slots()
        bool normalize = false; ///< `& normalize`: imaginary-time normalization target
        /**
         * @brief Reservoir components do not participate in the adaptive error
         *        norm (the GP error estimate integrates the wavefunctions only).
         */
        bool reservoir = false;

        /**
         * Optional FFT filter scratch (from an `fft filter_by <mask>` slot bound
         * to this component). `has_fft` is false when the component has none.
         */
        bool has_fft = false;
        TaggedDeviceBuffer* fft = nullptr;      ///< filter scratch buffer
        TaggedDeviceBuffer* fft_mask = nullptr; ///< filter mask buffer

        /** Current/buffer/k-stage storage and the initial-condition host vector. */
        DeviceMatrix<Type::complex>* current = nullptr;
        DeviceMatrix<Type::complex>* buffer = nullptr;
        DeviceMatrix<Type::complex>* kstage = nullptr;
        Type::host_vector<Type::complex>* initial = nullptr;

        /**
         * @brief The matrix for the requested buffer role.
         * @param role  which of the component's two buffers to return.
         * @return      the current or step buffer.
         */
        DeviceMatrix<Type::complex>& matrixFor( BufferRole role ) const {
            return role == BufferRole::Buffer ? *buffer : *current;
        }
    };

    /** The ordered declared state components. Empty until constructAll() runs. */
    std::vector<StateComponent> state_components_;
    /** @return the ordered declared state components. */
    const std::vector<StateComponent>& components() const { return state_components_; }

    /** Declared state slot names (active or gated off), in declaration order. */
    std::vector<std::string> declared_state_names_;

    /**
     * @brief Every DECLARED state slot name, active or gated off.
     *
     * The step verbs bind one accessor pair per declared slot so a kernel's
     * declared parameters are always satisfied; a gated-off slot has no storage
     * and gets a null placeholder (its guard's `#if` removes every use).
     * Precomputed at startup so the hot path allocates nothing.
     *
     * @return the declared state slot names.
     */
    const std::vector<std::string>& declaredStateComponents() const { return declared_state_names_; }

    /**
     * @brief The active handle for a declared state component.
     * @param name  the declared matrix name.
     * @return      the component, or nullptr when the slot is gated off.
     */
    const StateComponent* component( const std::string& name ) const {
        for ( const StateComponent& c : state_components_ )
            if ( c.name == name ) return &c;
        return nullptr;
    }

    /** @return the active system's matrix registry. */
    const PHOENIX::System::MatrixRegistry& registry() const { return registry_; }
    /** @return ordered indices of the declared `state` matrices. */
    std::vector<int> stateComponents() const { return registry_.stateComponents(); }

    /**
     * @brief Resolves a declared matrix slot name to the concrete typed storage
     *        it is bound to.
     *
     * The same mapping constructAll() allocates by. The GUI registries use this
     * to stay document-driven without duplicating the GP member names. `bound` is
     * false for declared-but-unbound slots (the temporal-amplitude matrices,
     * owned by the amplitude vector). `state` marks a state component and carries
     * its `initial_state_*` host vector so the envelope registry can bind the
     * initial-condition target.
     */
    struct SlotHandle {
        DeviceMatrix<Type::complex>*      complex_mat  = nullptr; ///< complex binding target
        DeviceMatrix<Type::real>*         real_mat     = nullptr; ///< real binding target
        Type::host_vector<Type::complex>* initial_host = nullptr; ///< initial-condition host vector (state slots)
        /**
         * Raw FFT scratch/mask buffer (complex for `fft*`, real for `fft_mask*`).
         * The display DeviceMatrix mirrors above are only synced while rendering;
         * output/history must read the actual buffer, so it is carried here too.
         */
        TaggedDeviceBuffer*               tagged       = nullptr;
        bool                              tagged_complex = false; ///< true when `tagged` holds complex elements
        bool                              state        = false;   ///< true for a state component
        bool                              bound        = false;   ///< true when the slot has bound storage
    };

    /**
     * @brief Resolve a declared matrix slot name to its typed storage handle.
     * @param name  the declared matrix name.
     * @return      the handle; all members stay null/false for unknown slots.
     */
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

    /** @brief Construct an empty container (no matrices). */
    MatrixContainer() = default;

    /** @brief Non-copyable: owns device allocations. */
    MatrixContainer( const MatrixContainer& ) = delete;
    MatrixContainer& operator=( const MatrixContainer& ) = delete;
    /** @brief Move-only: transfers ownership of the device allocations. */
    MatrixContainer( MatrixContainer&& ) = default;
    MatrixContainer& operator=( MatrixContainer&& ) = default;
    /** @brief Destroy the container and release its matrices. */
    ~MatrixContainer() = default;

    /**
     * @brief Allocate every matrix the active system document declares.
     *
     * Persistence: every matrix is persistent_device (device-resident compute).
     * The GUI display set additionally keeps a host mirror (persistent_host)
     * while rendering is active; headless runs keep only the device side (host
     * mirror transient, freed after sync). The K (stage) matrices are pure
     * compute scratch: device-only. `precision` is the runtime device-precision
     * ceiling; it selects the device element type of every buffer.
     *
     * @param dispatcher        the active backend's buffer factory.
     * @param precision         the runtime device-precision ceiling.
     * @param N_c,N_r           full-grid dimensions.
     * @param use_twin_mode     enable the minus-polarization state components.
     * @param use_fft           allocate the FFT scratch/mask buffers.
     * @param use_stochastic    allocate the RNG noise buffer.
     * @param use_reservoir     enable the reservoir state components.
     * @param k_max             number of K stages to allocate.
     * @param envelope_groups   group count per declared envelope slot.
     * @param subgrids_columns  subgrid layout columns.
     * @param subgrids_rows     subgrid layout rows.
     * @param halo_size         halo rings per subgrid.
     * @param render_active     keep host mirrors for the GUI display set.
     * @param guard_defines     the guard `#define` map driving slot activation.
     */
    void constructAll( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, const int N_c, const int N_r, bool use_twin_mode, bool use_fft, bool use_stochastic, bool use_reservoir, int k_max, const std::map<std::string, int>& envelope_groups, const int subgrids_columns, const int subgrids_rows, const int halo_size, bool render_active, const std::map<std::string, int>& guard_defines = {} ) {
        this->use_twin_mode = use_twin_mode;
        this->use_fft = use_fft;
        this->use_stochastic = use_stochastic;
        this->use_reservoir = use_reservoir;

        const BufferPersistence display = render_active ? BufferPersistence::PersistentBoth : BufferPersistence::PersistentDevice;
        const BufferPersistence compute = BufferPersistence::PersistentDevice;

        const DSL::VectorType complex_elem = deviceElemFor( true, precision );
        const DSL::VectorType real_elem = deviceElemFor( false, precision );

        // Build the declared-slot registry from the active system document and
        // allocate what it declares. Slots whose storage is not bound here (the
        // temporal-amplitude matrices and `dW`) are skipped; derived storage
        // (buffers, k-stages, display mirrors, full-grid staging) is allocated
        // alongside its slot.
        PHOENIX::System::MatrixBuildOptions build;
        build.N_c = (Type::uint32)N_c;
        build.N_r = (Type::uint32)N_r;
        build.ceiling = precision;
        build.groups_plus = 1;
        build.groups_minus = 1;
        build.envelope_groups = envelope_groups;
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

        // Append a declared state component to the ordered handle list as its
        // storage is constructed. `normalize` is read from the declared slot.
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

            // Input envelope matrices
            if ( n == "pump" || n == "pump_plus" ) {
                constructSubgridReal( pump_plus, "pump_plus", (Type::uint32)slot.group_count, display );
                continue;
            }
            if ( n == "pump_minus" ) {
                constructSubgridReal( pump_minus, "pump_minus", (Type::uint32)slot.group_count, display );
                continue;
            }
            if ( n == "pulse" || n == "pulse_plus" ) {
                constructSubgridComplex( pulse_plus, "pulse_plus", (Type::uint32)slot.group_count, display );
                continue;
            }
            if ( n == "pulse_minus" ) {
                constructSubgridComplex( pulse_minus, "pulse_minus", (Type::uint32)slot.group_count, display );
                continue;
            }
            if ( n == "potential" || n == "potential_plus" ) {
                constructSubgridReal( potential_plus, "potential_plus", (Type::uint32)slot.group_count, display );
                continue;
            }
            if ( n == "potential_minus" ) {
                constructSubgridReal( potential_minus, "potential_minus", (Type::uint32)slot.group_count, display );
                continue;
            }

            // Auxiliary matrices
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
            // The regen noise matrix `dW` reuses the per-subgrid
            // `random_number` + full-grid `random_number_full` staging buffer
            // the device RNG fills.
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
            // `dW` and the temporal-amplitude matrices are declared but bound
            // elsewhere.
        }

        // The adaptive-step error matrix is required by every RK iterator even
        // when the active system does not declare it.
        if ( !constructed_rk_error )
            constructSubgridReal( rk_error, "rk_error", 1, display );

        // The exact span count is 2*subgrid_N_r + 6*halo (buildHaloMap's
        // row-span form), not a full-grid perimeter.
        const Type::uint32 subgrid_N_r_ = Type::uint32( N_r ) / subgrids_rows;
        const Type::uint32 halo_span_count = haloMapSpanCount( subgrid_N_r_, halo_size );
        halo_map_host.assign( size_t( halo_span_count ) * kHaloMapStride, 0 );
        halo_map.construct( dispatcher, DSL::VectorType::Int32, halo_map_host.size(), "halo_map",
                            BufferPersistence::PersistentDevice );
    }

    /**
     * @brief Type-erased device addresses of the matrices one kernel launch
     *        binds, gathered for a given subgrid.
     *
     * Null entries mean the matrix is not allocated (feature off / gated slot);
     * kernels guard their use behind the matching feature flag.
     */
    struct Pointers {
        void* wavefunction_plus = nullptr;         ///< plus wavefunction
        void* wavefunction_minus = nullptr;        ///< minus wavefunction
        void* reservoir_plus = nullptr;            ///< plus reservoir
        void* reservoir_minus = nullptr;           ///< minus reservoir
        void* buffer_wavefunction_plus = nullptr;  ///< step buffer of the plus wavefunction
        void* buffer_wavefunction_minus = nullptr; ///< step buffer of the minus wavefunction
        void* buffer_reservoir_plus = nullptr;     ///< step buffer of the plus reservoir
        void* buffer_reservoir_minus = nullptr;    ///< step buffer of the minus reservoir

        void* pump_plus = nullptr;       ///< plus pump
        void* pump_minus = nullptr;      ///< minus pump
        void* pulse_plus = nullptr;      ///< plus pulse
        void* pulse_minus = nullptr;     ///< minus pulse
        void* potential_plus = nullptr;  ///< plus potential
        void* potential_minus = nullptr; ///< minus potential

        void* k_wavefunction_plus = nullptr;  ///< K stages of the plus wavefunction
        void* k_wavefunction_minus = nullptr; ///< K stages of the minus wavefunction
        void* k_reservoir_plus = nullptr;     ///< K stages of the plus reservoir
        void* k_reservoir_minus = nullptr;    ///< K stages of the minus reservoir

        void* fft_plus = nullptr;       ///< FFT scratch of the plus wavefunction
        void* fft_minus = nullptr;      ///< FFT scratch of the minus wavefunction
        void* fft_mask_plus = nullptr;  ///< FFT mask of the plus wavefunction
        void* fft_mask_minus = nullptr; ///< FFT mask of the minus wavefunction

        void* random_number = nullptr; ///< per-subgrid stochastic noise buffer

        void* rk_error = nullptr; ///< adaptive-step error estimate

        int* halo_map = nullptr; ///< cross-subgrid halo copy map

        std::nullptr_t discard = nullptr; ///< null placeholder for an unused binding
    };

    /**
     * @brief Gather the type-erased device addresses of the matrices one kernel
     *        launch binds, for a given subgrid.
     *
     * Minus components stay null unless twin mode is enabled; the kernels test
     * for null before using them.
     */
    Pointers pointers( const Type::uint32 subgrid ) {
        Pointers ptrs;

        ptrs.wavefunction_plus = wavefunction_plus.getDevicePtr( subgrid );
        ptrs.buffer_wavefunction_plus = buffer_wavefunction_plus.getDevicePtr( subgrid );

        ptrs.reservoir_plus = reservoir_plus.getDevicePtr( subgrid );
        ptrs.buffer_reservoir_plus = buffer_reservoir_plus.getDevicePtr( subgrid );

        ptrs.pump_plus = pump_plus.getDevicePtr( subgrid );
        ptrs.pulse_plus = pulse_plus.getDevicePtr( subgrid );
        ptrs.potential_plus = potential_plus.getDevicePtr( subgrid );

        ptrs.k_wavefunction_plus = k_wavefunction_plus.getDevicePtr( subgrid );
        ptrs.k_reservoir_plus = k_reservoir_plus.getDevicePtr( subgrid );

        ptrs.fft_plus = fft_plus.devicePtr();
        if ( use_fft ) {
            ptrs.fft_mask_plus = fft_mask_plus.devicePtr();
        }

        if ( use_stochastic ) {
            ptrs.random_number = random_number.getDevicePtr( subgrid );
        }

        ptrs.rk_error = rk_error.getDevicePtr( subgrid );

        ptrs.halo_map = static_cast<int*>( halo_map.devicePtr() );

        if ( not use_twin_mode )
            return ptrs;

        ptrs.wavefunction_minus = wavefunction_minus.getDevicePtr( subgrid );
        ptrs.reservoir_minus = reservoir_minus.getDevicePtr( subgrid );
        ptrs.buffer_wavefunction_minus = buffer_wavefunction_minus.getDevicePtr( subgrid );
        ptrs.buffer_reservoir_minus = buffer_reservoir_minus.getDevicePtr( subgrid );

        ptrs.pump_minus = pump_minus.getDevicePtr( subgrid );
        ptrs.pulse_minus = pulse_minus.getDevicePtr( subgrid );
        ptrs.potential_minus = potential_minus.getDevicePtr( subgrid );

        ptrs.k_wavefunction_minus = k_wavefunction_minus.getDevicePtr( subgrid );
        ptrs.k_reservoir_minus = k_reservoir_minus.getDevicePtr( subgrid );

        ptrs.fft_minus = fft_minus.devicePtr();
        if ( use_fft ) {
            ptrs.fft_mask_minus = fft_mask_minus.devicePtr();
        }

        return ptrs;
    }
};

} // namespace PHOENIX
