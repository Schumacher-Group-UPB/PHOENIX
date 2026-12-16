#pragma once

/**
 * @file matrix_container.cuh
 * @brief The MatrixContainer: owner of every compute matrix of a run.
 */

#include <map>
#include <string>
#include <vector>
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
 * @brief Map a matrix family and the runtime precision ceiling to the device element type its
 * DeviceMatrix buffers are allocated at.
 *
 * Complex family: Complex64 under FP64, else Complex32. Real family: Float64 / Float32 / Float16.
 * @param[in] complex_family [bool] `true` for the complex family, `false` for the real family.
 * @param[in] ceiling [DSL::PrecisionCeiling] Runtime device-precision ceiling.
 * @return [DSL::VectorType] Complex64 or Complex32 for the complex family; Float64, Float32 or Float16 for the real family.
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
 * @brief Owns every compute matrix of a run, keyed by the declared matrix name.
 *
 * Storage is built generically from the active system document: a `state` slot gets a current
 * matrix, a step buffer, a k-stage matrix and a host initial-condition vector; an `& fft` slot a
 * full-grid tagged buffer plus a display mirror; a regen slot a grid matrix plus full-grid
 * staging; and any other input slot a grid matrix at its declared group count.
 * @note Move-only: it owns device allocations.
 */
struct MatrixContainer {
    /**
     * @brief A resolved state component.
     *
     * Built in constructAll() from the declared `state` slots in declaration order, so solver
     * operations iterate handles instead of naming matrices.
     */
    struct StateComponent {
        std::string name;    ///< declared matrix name
        int slot_index = -1; ///< index into registry_.slots()
        bool normalize = false; ///< `& normalize`: imaginary-time normalization target
        bool error_exclude = false; ///< `& error_exclude`: not part of the adaptive error norm

        bool has_fft = false; ///< Optional FFT filter scratch, from an `& fft` / `& fft mask` slot bound to this component.
        TaggedDeviceBuffer* fft = nullptr;      ///< spectrum scratch buffer
        TaggedDeviceBuffer* fft_mask = nullptr; ///< filter mask buffer (null when no mask)
        TaggedDeviceBuffer* spectral[2] = { nullptr, nullptr }; ///< SSFM ping-pong buffers of the reflected spectral domain; null unless constructSpectralScratch() ran for an `& fft` component.

        DeviceMatrix<Type::complex>* current = nullptr; ///< Current/buffer/k-stage storage and the initial-condition host vector.
        DeviceMatrix<Type::complex>* buffer = nullptr; ///< Stage buffer matrix used as the scratch state of the integrator.
        DeviceMatrix<Type::complex>* kstage = nullptr; ///< Matrix holding the K stages of the scheme.
        Type::host_vector<Type::complex>* initial = nullptr; ///< Host vector holding the component's initial condition.

        /**
         * @brief The matrix for the requested buffer role.
         * @param[in] role [BufferRole] Which of the component's two buffers to return.
         * @return [DeviceMatrix<Type::complex>&] The current or step buffer.
         */
        DeviceMatrix<Type::complex>& matrixFor( BufferRole role ) const {
            return role == BufferRole::Buffer ? *buffer : *current;
        }
    };

    /**
     * @brief One declared `& envelope` matrix resolved to its storage, for the hot launch path.
     */
    struct EnvelopeBinding {
        std::string name;                       ///< declared matrix name
        DeviceMatrix<Type::complex>* complex_mat = nullptr; ///< when the grid is complex
        DeviceMatrix<Type::real>* real_mat = nullptr;       ///< when the grid is real
    };

    /**
     * @brief One regen noise field: its per-subgrid grid matrix and full-grid staging.
     */
    struct RegenField {
        std::string name; ///< Declared matrix name of the noise field.
        DeviceMatrix<Type::complex>* grid = nullptr; ///< Per-subgrid matrix the noise is generated into.
        DeviceMatrix<Type::complex>* full = nullptr; ///< Full-grid staging matrix the noise is generated into before it is scattered.
    };

    std::vector<StateComponent> state_components_; ///< The ordered declared state components. Empty until constructAll() runs.
    /**
     * @brief Ordered declared state components.
     * @return [const std::vector<StateComponent>&] the ordered declared state components.
     */
    const std::vector<StateComponent>& components() const { return state_components_; }

    std::vector<std::string> declared_state_names_; ///< Declared state slot names (active or gated off), in declaration order.

    /**
     * @brief Every declared state slot name, active or gated off.
     * @return [const std::vector<std::string>&] The declared state slot names.
     * @note The step verbs bind one accessor pair per declared slot, so a gated-off slot gets a
     * null placeholder whose uses its guard's `#if` removes.
     */
    const std::vector<std::string>& declaredStateComponents() const { return declared_state_names_; }

    /**
     * @brief The active handle for a declared state component.
     * @param[in] name [const std::string&] The declared matrix name.
     * @return [const StateComponent*] The component, or nullptr when the slot is gated off.
     */
    const StateComponent* component( const std::string& name ) const {
        for ( const StateComponent& c : state_components_ )
            if ( c.name == name ) return &c;
        return nullptr;
    }

    /**
     * @brief The active system's matrix registry.
     * @return [const PHOENIX::System::MatrixRegistry&] the active system's matrix registry.
     */
    const PHOENIX::System::MatrixRegistry& registry() const { return registry_; }
    /**
     * @brief Indices of the declared `state` matrices, in order.
     * @return [std::vector<int>] ordered indices of the declared `state` matrices.
     */
    std::vector<int> stateComponents() const { return registry_.stateComponents(); }

    /**
     * @brief Resolves a declared matrix slot name to the concrete typed storage it is bound to.
     *
     * `bound` is false for declared-but-unbound slots (the temporal-amplitude matrices and the
     * state initial-condition sources); `state` marks a state component.
     */
    struct SlotHandle {
        DeviceMatrix<Type::complex>*      complex_mat  = nullptr; ///< complex binding target
        DeviceMatrix<Type::real>*         real_mat     = nullptr; ///< real binding target
        Type::host_vector<Type::complex>* initial_host = nullptr; ///< initial-condition host vector (state slots)
        TaggedDeviceBuffer*               tagged       = nullptr; ///< Raw FFT scratch/mask buffer; output and history read this, not the display mirror.
        bool                              tagged_complex = false; ///< true when `tagged` holds complex elements
        bool                              state        = false;   ///< true for a state component
        bool                              bound        = false;   ///< true when the slot has bound storage
    };

    /**
     * @brief Resolve a declared matrix slot name to its typed storage handle.
     * @param[in] name [const std::string&] The declared matrix name.
     * @return [SlotHandle] The handle; all members stay null/false for unknown slots.
     */
    SlotHandle handleFor( const std::string& name ) {
        SlotHandle h;
        for ( const StateComponent& c : state_components_ ) {
            if ( c.name != name ) continue;
            h.complex_mat  = c.current;
            h.initial_host = c.initial;
            h.state        = true;
            h.bound        = true;
            return h;
        }
        if ( auto t = tagged_mats_.find( name ); t != tagged_mats_.end() ) {
            h.tagged = &t->second;
            h.tagged_complex = complex_mats_.count( name ) != 0;
            if ( auto cm = complex_mats_.find( name ); cm != complex_mats_.end() ) h.complex_mat = &cm->second;
            if ( auto rm = real_mats_.find( name ); rm != real_mats_.end() ) h.real_mat = &rm->second;
            h.bound = true;
            return h;
        }
        if ( name == "rk_error" ) { h.real_mat = &rk_error; h.bound = true; return h; }
        if ( auto cm = complex_mats_.find( name ); cm != complex_mats_.end() ) { h.complex_mat = &cm->second; h.bound = true; return h; }
        if ( auto rm = real_mats_.find( name ); rm != real_mats_.end() ) { h.real_mat = &rm->second; h.bound = true; return h; }
        return h;
    }

    /**
     * @brief Resolve a matrix by its declared name or its on-disk output name.
     * @param[in] raw [const std::string&] The declared name or `& output` name.
     * @return [SlotHandle] The handle; unbound when nothing matches.
     * @note Cold path only, for the GUI, output and analysis.
     */
    SlotHandle handleForOutput( const std::string& raw ) {
        if ( registry_.contains( raw ) ) return handleFor( raw );
        for ( const System::MatrixSlot& s : registry_.slots() )
            if ( s.output_name == raw ) return handleFor( s.name );
        return SlotHandle{};
    }

    /**
     * @brief Looks up a declared slot by name or output name.
     * @param[in] raw [const std::string&] Slot name or on-disk output name.
     * @return [const PHOENIX::System::MatrixSlot*] the declared slot whose name or output name is `raw`, or nullptr.
     */
    const PHOENIX::System::MatrixSlot* slotByName( const std::string& raw ) const {
        if ( const System::MatrixSlot* s = registry_.slot( raw ) ) return s;
        for ( const System::MatrixSlot& s : registry_.slots() )
            if ( s.output_name == raw ) return &s;
        return nullptr;
    }

    /**
     * @brief Active regen noise fields.
     * @return [const std::vector<RegenField>&] every active regen noise field, for the solver's regenerate path.
     */
    const std::vector<RegenField>& regenFields() const { return regen_fields_; }
    /**
     * @brief Looks up an active regen field by name.
     * @param[in] name [const std::string&] Declared name of the regen field.
     * @return [const RegenField*] the active regen field named `name`, or nullptr when inactive/absent.
     */
    const RegenField* regenField( const std::string& name ) const {
        for ( const RegenField& rf : regen_fields_ )
            if ( rf.name == name ) return &rf;
        return nullptr;
    }
    /**
     * @brief Active envelope bindings for the launch path.
     * @return [const std::vector<EnvelopeBinding>&] the active envelope bindings (hot launch path).
     */
    const std::vector<EnvelopeBinding>& envelopeBindings() const { return envelope_bindings_; }

    /**
     * @brief Construct an empty container (no matrices).
     */
    MatrixContainer() = default;

    /**
     * @brief Non-copyable: owns device allocations.
     */
    MatrixContainer( const MatrixContainer& ) = delete;
    /**
     * @brief Non-copyable: owns device allocations.
     * @return [MatrixContainer&] `*this`; deleted.
     */
    MatrixContainer& operator=( const MatrixContainer& ) = delete;
    /**
     * @brief Move-only: transfers ownership of the device allocations.
     */
    MatrixContainer( MatrixContainer&& ) = default;
    /**
     * @brief Move-only: transfers ownership of the device allocations.
     * @return [MatrixContainer&] `*this`.
     */
    MatrixContainer& operator=( MatrixContainer&& ) = default;
    /**
     * @brief Destroy the container and release its matrices.
     */
    ~MatrixContainer() = default;

    /**
     * @brief Allocates the two complex ping-pong buffers the SSFM keeps in its reflected spectral domain.
     * Each `& fft` state component gets a pair of @p count samples, bound to StateComponent::spectral.
     * @param[in] count [size_t] Samples of the reflected domain, `cols * rows` of the SpectralGrid.
     * @note Call after constructAll(), outside plan recording: the allocation is device memory.
     */
    void constructSpectralScratch( size_t count ) {
        for ( StateComponent& c : state_components_ ) {
            if ( !c.has_fft ) continue;
            for ( int k = 0; k < 2; ++k ) {
                const std::string name = c.name + "#spectral" + std::to_string( k );
                auto& t = spectral_mats_[name];
                t.construct( *dispatcher_, complex_elem_, count, name, compute_ );
                c.spectral[k] = &t;
            }
        }
    }

    /**
     * @brief Allocate every active matrix the active system document declares.
     * @param[in,out] dispatcher [Dispatcher&] The active backend's buffer factory.
     * @param[in] precision [DSL::PrecisionCeiling] The runtime device-precision ceiling.
     * @param[in] N_c [const int] Full-grid dimensions.
     * @param[in] N_r [const int] Full-grid dimensions.
     * @param[in] use_fft [bool] Allocate the FFT spectrum/mask buffers.
     * @param[in] k_max [int] Number of K stages to allocate.
     * @param[in] envelope_groups [const std::map<std::string, int>&] Group count per declared envelope slot.
     * @param[in] subgrids_columns [const int] Subgrid layout columns.
     * @param[in] subgrids_rows [const int] Subgrid layout rows.
     * @param[in] halo_size [const int] Halo rings per subgrid.
     * @param[in] render_active [bool] Keep host mirrors for the GUI display set.
     * @param[in] guard_defines [const std::map<std::string, int>&] The guard `#define` map driving slot activation.
     * @note The `rk_error` matrix is required by every RK iterator even when the active system does
     * not declare it.
     */
    void constructAll( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, const int N_c, const int N_r, bool use_fft, int k_max, const std::map<std::string, int>& envelope_groups, const int subgrids_columns, const int subgrids_rows, const int halo_size, bool render_active, const std::map<std::string, int>& guard_defines = {} ) {
        dispatcher_ = &dispatcher;
        precision_ = precision;
        render_active_ = render_active;
        N_c_ = N_c;
        N_r_ = N_r;
        use_fft_ = use_fft;
        subgrids_columns_ = subgrids_columns;
        subgrids_rows_ = subgrids_rows;
        halo_size_ = halo_size;
        k_max_ = k_max;
        complex_elem_ = deviceElemFor( true, precision );
        real_elem_ = deviceElemFor( false, precision );
        display_ = render_active ? BufferPersistence::PersistentBoth : BufferPersistence::PersistentDevice;
        compute_ = BufferPersistence::PersistentDevice;

        PHOENIX::System::MatrixBuildOptions build;
        build.N_c = (Type::uint32)N_c;
        build.N_r = (Type::uint32)N_r;
        build.ceiling = precision;
        build.envelope_groups = envelope_groups;
        build.guards = guard_defines;
        registry_.build( PHOENIX::System::activeDocument(), build );

        state_components_.clear();
        declared_state_names_.clear();
        complex_mats_.clear();
        real_mats_.clear();
        tagged_mats_.clear();
        spectral_mats_.clear();
        initial_host_.clear();
        regen_fields_.clear();
        envelope_bindings_.clear();
        for ( int ci : registry_.stateComponents() )
            declared_state_names_.push_back( registry_.slot( (std::size_t)ci ).name );

        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            if ( !slot.active ) continue;
            constructSlot( slot, slot.group_count );
        }

        constructRealAt( rk_error, "rk_error", 1, display_ );

        attachFftToComponents();

        const Type::uint32 subgrid_N_r_ = Type::uint32( N_r ) / Type::uint32( subgrids_rows );
        const Type::uint32 subgrid_N_c_ = Type::uint32( N_c ) / Type::uint32( subgrids_columns );
        const Type::uint32 halo_copies = haloCopyCount( subgrid_N_r_, subgrid_N_c_, Type::uint32( halo_size ),
                                                        Type::uint32( subgrids_columns ), Type::uint32( subgrids_rows ) );
        halo_map_host.assign( size_t( halo_copies ) * kHaloCopyStride, 0 );
        halo_map.construct( dispatcher, DSL::VectorType::Int32, halo_map_host.size(), "halo_map",
                            BufferPersistence::PersistentDevice );
    }

    /**
     * @brief Allocate a declared slot (and its derived storage) on demand.
     * @param[in] name [const std::string&] The declared matrix name.
     * @param[in] groups [int] Desired group count (<=0 => the slot's declared count, or 1).
     * @return [bool] true when new storage was allocated.
     * @note The caller must mark the plan dirty so the kernels re-emit with the new arguments.
     */
    bool ensure( const std::string& name, int groups ) {
        const System::MatrixSlot* slot = registry_.slot( name );
        if ( !slot ) return false;
        if ( groups <= 0 ) groups = slot->group_count > 0 ? slot->group_count : 1;

        const bool grew = ensureSlot( *slot, groups );
        if ( grew ) attachFftToComponents();
        return grew;
    }

    /**
     * @brief Recompute the allocation gate from a refreshed guard map and materialize every slot
     * that just became active.
     * Only slots whose gate or group count actually changed are touched: ensureSlot() for an
     * `fft_scratch` slot force-enables `use_fft_`, so walking every active slot would allocate FFT
     * buffers for a run that never scheduled FFT. Rebuilding the registry creates no storage and
     * keeps the slot indices, so the state components stay valid.
     * @param[in] guards [const std::map<std::string, int>&] The freshly evaluated guard map (`name -> 0|1`).
     * @param[in] envelope_groups [const std::map<std::string, int>&] Current group count per declared envelope slot.
     * @return [bool] true when any new storage was allocated.
     */
    bool reconcileAllocation( const std::map<std::string, int>& guards,
                              const std::map<std::string, int>& envelope_groups ) {
        std::map<std::string, bool> was_active;
        std::map<std::string, int>  was_groups;
        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            was_active[slot.name] = slot.active;
            was_groups[slot.name] = slot.group_count;
        }

        PHOENIX::System::MatrixBuildOptions build;
        build.N_c = (Type::uint32)N_c_;
        build.N_r = (Type::uint32)N_r_;
        build.ceiling = precision_;
        build.envelope_groups = envelope_groups;
        build.guards = guards;
        registry_.build( PHOENIX::System::activeDocument(), build );

        bool allocated = false;
        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            if ( !slot.active ) continue;
            const auto prev_active = was_active.find( slot.name );
            const auto prev_groups = was_groups.find( slot.name );
            const bool changed = prev_active == was_active.end() || !prev_active->second ||
                                 prev_groups == was_groups.end() || prev_groups->second != slot.group_count;
            if ( !changed ) continue;
            if ( ensureSlot( slot, slot.group_count ) ) allocated = true;
        }

        if ( allocated ) attachFftToComponents();
        return allocated;
    }

    /**
     * @brief Allocate the FFT spectrum scratch and filter-mask buffers of every active slot.
     * Used when the FFT is scheduled after start-up (the run began without `--fft`): the gate of those slots
     * did not change, so reconcileAllocation() leaves them unallocated. Slots that already own storage are
     * untouched, and a mask without an envelope group stays unallocated, exactly as at start-up.
     * @return [bool] true when any new storage was allocated.
     */
    bool ensureFft() {
        bool allocated = false;
        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            if ( !slot.active || !( slot.fft_scratch || slot.is_fft_mask ) ) continue;
            if ( ensureSlot( slot, slot.group_count ) ) allocated = true;
        }
        if ( allocated ) attachFftToComponents();
        return allocated;
    }

    Dispatcher* dispatcher_ = nullptr; ///< The active backend's dispatcher, cached for on-demand allocation.
    DSL::PrecisionCeiling precision_ = DSL::PrecisionCeiling::FP32; ///< The runtime device-precision ceiling, cached for on-demand allocation.
    bool render_active_ = false; ///< True while the GUI renders (display persistence), cached.
    int N_c_ = 0, N_r_ = 0, subgrids_columns_ = 1, subgrids_rows_ = 1, halo_size_ = 0, k_max_ = 1; ///< Geometry, cached for on-demand allocation.
    bool use_fft_ = false; ///< True when FFT buffers are allocated this run.
    DSL::VectorType complex_elem_ = DSL::VectorType::Complex32; ///< Cached device element types / persistence.
    DSL::VectorType real_elem_ = DSL::VectorType::Float32; ///< Cached device element type of the real family.
    BufferPersistence display_ = BufferPersistence::PersistentDevice; ///< Persistence of full-grid display matrices.
    BufferPersistence compute_ = BufferPersistence::PersistentDevice; ///< Persistence of compute (per-subgrid) matrices.

    std::map<std::string, PHOENIX::DeviceMatrix<Type::complex>> complex_mats_; ///< Named grid storage (complex family). Keyed by declared name.
    std::map<std::string, PHOENIX::DeviceMatrix<Type::real>> real_mats_; ///< Named grid storage (real family). Keyed by declared name.
    std::map<std::string, PHOENIX::TaggedDeviceBuffer> tagged_mats_; ///< Full-grid tagged buffers (FFT spectrum/mask), keyed by declared name.
    std::map<std::string, PHOENIX::TaggedDeviceBuffer> spectral_mats_; ///< Reflected-domain SSFM buffers, keyed by `<component>#spectral<0|1>`.
    std::map<std::string, PHOENIX::Type::host_vector<Type::complex>> initial_host_; ///< State initial-condition host vectors, keyed by component name.

    std::vector<RegenField> regen_fields_; ///< Regen noise fields (grid + full staging).
    std::vector<EnvelopeBinding> envelope_bindings_; ///< Resolved envelope matrix handles (hot launch path).

    PHOENIX::DeviceMatrix<Type::real> rk_error; ///< Adaptive-step error estimate (solver-internal scratch).

    TaggedDeviceBuffer halo_map; ///< The halo map handed to the DSL kernel as a binding. @note It must be allocated by the active backend; `halo_map_host` keeps the host copy, whose size the host side needs.
    std::vector<int> halo_map_host; ///< Host copy of the halo map; its size is what the host side needs.

    PHOENIX::System::MatrixRegistry registry_; ///< Description of what the active system owns, built in constructAll().

    /**
     * @brief Construct a complex grid matrix at the cached geometry.
     * @param[in,out] m [PHOENIX::DeviceMatrix<Type::complex>&] Matrix to construct.
     * @param[in] name [const std::string&] Declared matrix name.
     * @param[in] groups [Type::uint32] Number of chained groups (envelope groups) allocated in the matrix.
     * @param[in] p [BufferPersistence] Buffer persistence of the allocation.
     */
    void constructComplexAt( PHOENIX::DeviceMatrix<Type::complex>& m, const std::string& name, Type::uint32 groups, BufferPersistence p ) {
        m.construct( *dispatcher_, N_r_, N_c_, subgrids_columns_, subgrids_rows_, halo_size_, complex_elem_, name, groups, p );
    }
    /**
     * @brief Construct a real grid matrix at the cached geometry.
     * @param[in,out] m [PHOENIX::DeviceMatrix<Type::real>&] Matrix to construct.
     * @param[in] name [const std::string&] Declared matrix name.
     * @param[in] groups [Type::uint32] Number of chained groups (envelope groups) allocated in the matrix.
     * @param[in] p [BufferPersistence] Buffer persistence of the allocation.
     */
    void constructRealAt( PHOENIX::DeviceMatrix<Type::real>& m, const std::string& name, Type::uint32 groups, BufferPersistence p ) {
        m.construct( *dispatcher_, N_r_, N_c_, subgrids_columns_, subgrids_rows_, halo_size_, real_elem_, name, groups, p );
    }
    /**
     * @brief Construct a full-grid (1x1, halo-0) display matrix.
     * @param[in] name [const std::string&] Declared matrix name; replaces any existing complex matrix of that name.
     */
    void constructDisplayComplex( const std::string& name ) {
        auto& m = complex_mats_[name];
        m = PHOENIX::DeviceMatrix<Type::complex>{};
        m.construct( *dispatcher_, N_r_, N_c_, 1, 1, 0, complex_elem_, name, 1, display_ );
    }
    /**
     * @brief Construct a full-grid (1x1, halo-0) display matrix.
     * @param[in] name [const std::string&] Declared matrix name; replaces any existing real matrix of that name.
     */
    void constructDisplayReal( const std::string& name ) {
        auto& m = real_mats_[name];
        m = PHOENIX::DeviceMatrix<Type::real>{};
        m.construct( *dispatcher_, N_r_, N_c_, 1, 1, 0, real_elem_, name, 1, display_ );
    }

    /**
     * @brief Append a state component for `name` after its storage exists.
     * @param[in] name [const std::string&] Declared state component name.
     * @param[in,out] cur [PHOENIX::DeviceMatrix<Type::complex>&] Current-state matrix of the component.
     * @param[in,out] buf [PHOENIX::DeviceMatrix<Type::complex>&] Stage buffer matrix of the component.
     * @param[in,out] k [PHOENIX::DeviceMatrix<Type::complex>&] K-stage matrix of the component.
     * @param[in,out] init [PHOENIX::Type::host_vector<Type::complex>&] Host vector holding the component's initial condition.
     */
    void addComponent( const std::string& name, PHOENIX::DeviceMatrix<Type::complex>& cur,
                       PHOENIX::DeviceMatrix<Type::complex>& buf, PHOENIX::DeviceMatrix<Type::complex>& k,
                       PHOENIX::Type::host_vector<Type::complex>& init ) {
        StateComponent c;
        c.name = name;
        c.slot_index = registry_.find( name );
        if ( c.slot_index >= 0 ) {
            const System::MatrixSlot& s = registry_.slot( (std::size_t)c.slot_index );
            c.normalize = s.normalize;
            c.error_exclude = s.error_exclude;
        }
        c.current = &cur;
        c.buffer = &buf;
        c.kstage = &k;
        c.initial = &init;
        state_components_.push_back( c );
    }

    /**
     * @brief Construct every form of a declared slot (allocation path).
     * A regen noise field's grid is the displayed matrix the GP bodies call dW, so it gets a host
     * mirror when rendering; the full-grid staging is a compute-only intermediary. Without display
     * persistence the GUI would read a zero-filled lazy mirror, since the field is regenerated on
     * the device every step and never downloaded.
     * @param[in] slot [const PHOENIX::System::MatrixSlot&] The declared slot to materialize.
     * @param[in] groups [int] The group count to allocate the auxiliary grid at.
     */
    void constructSlot( const PHOENIX::System::MatrixSlot& slot, int groups ) {
        const std::string& n = slot.name;

        if ( slot.role == PHOENIX::System::MatrixRole::State ) {
            auto& cur = complex_mats_[n];
            constructComplexAt( cur, n, 1, display_ );
            auto& buf = complex_mats_[n + "#buffer"];
            constructComplexAt( buf, n + "#buffer", 1, display_ );
            auto& init = initial_host_[n];
            init.assign( (size_t)N_c_ * N_r_, Type::complex( 0.0, 0.0 ) );
            auto& k = complex_mats_[n + "#k"];
            constructComplexAt( k, n + "#k_" + std::to_string( k_max_ ), (Type::uint32)k_max_, compute_ );
            addComponent( n, cur, buf, k, init );
            return;
        }

        if ( slot.init_source ) return;

        if ( slot.fft_scratch ) {
            if ( !use_fft_ ) return;
            auto& t = tagged_mats_[n];
            t.construct( *dispatcher_, complex_elem_, size_t( N_c_ ) * size_t( N_r_ ), n, compute_ );
            constructDisplayComplex( n );
            return;
        }

        if ( slot.is_fft_mask ) {
            if ( !use_fft_ || groups <= 0 ) return;
            const DSL::VectorType elem = slot.complex_family ? complex_elem_ : real_elem_;
            auto& t = tagged_mats_[n];
            t.construct( *dispatcher_, elem, size_t( N_c_ ) * size_t( N_r_ ), n, compute_ );
            if ( slot.complex_family ) constructDisplayComplex( n );
            else constructDisplayReal( n );
            return;
        }

        if ( slot.regen && slot.random ) {
            auto& grid = complex_mats_[n];
            constructComplexAt( grid, n, 1, display_ );
            auto& full = complex_mats_[n + "#full"];
            full = PHOENIX::DeviceMatrix<Type::complex>{};
            full.construct( *dispatcher_, N_r_, N_c_, 1, 1, 0, complex_elem_, n + "#full", 1, compute_ );
            RegenField rf;
            rf.name = n;
            rf.grid = &grid;
            rf.full = &full;
            regen_fields_.push_back( rf );
            return;
        }

        if ( n == "rk_error" ) return;

        const Type::uint32 g = (Type::uint32)( groups > 0 ? groups : 1 );
        if ( slot.complex_family ) {
            auto& m = complex_mats_[n];
            m = PHOENIX::DeviceMatrix<Type::complex>{};
            constructComplexAt( m, n, g, display_ );
        } else {
            auto& m = real_mats_[n];
            m = PHOENIX::DeviceMatrix<Type::real>{};
            constructRealAt( m, n, g, display_ );
        }
    }

    /**
     * @brief Allocate `slot` if missing, or if a grid matrix's group count differs; no-op otherwise.
     * @param[in] slot [const PHOENIX::System::MatrixSlot&] Declared slot to allocate.
     * @param[in] groups [int] Required number of chained groups.
     * @return [bool] true when new storage was allocated.
     */
    bool ensureSlot( const PHOENIX::System::MatrixSlot& slot, int groups ) {
        const std::string& n = slot.name;

        if ( slot.role == PHOENIX::System::MatrixRole::State ) {
            if ( component( n ) ) return false;
            constructSlot( slot, groups );
            return true;
        }
        if ( slot.init_source ) return false;

        if ( slot.fft_scratch ) {
            if ( use_fft_ && tagged_mats_.count( n ) && tagged_mats_[n].count() > 0 ) return false;
            use_fft_ = true;
            constructSlot( slot, groups );
            return true;
        }
        if ( slot.is_fft_mask ) {
            if ( tagged_mats_.count( n ) && tagged_mats_[n].count() > 0 ) return false;
            if ( groups <= 0 ) return false;
            use_fft_ = true;
            constructSlot( slot, groups );
            return true;
        }
        if ( slot.regen && slot.random ) {
            if ( regenField( n ) ) return false;
            constructSlot( slot, groups );
            return true;
        }
        if ( n == "rk_error" ) return false;

        const Type::uint32 g = (Type::uint32)( groups > 0 ? groups : 1 );
        if ( slot.complex_family ) {
            auto it = complex_mats_.find( n );
            if ( it != complex_mats_.end() && it->second.getTotalSize() > 0 && it->second.matrixCount() == g ) return false;
            constructSlot( slot, groups );
            return true;
        }
        auto it = real_mats_.find( n );
        if ( it != real_mats_.end() && it->second.getTotalSize() > 0 && it->second.matrixCount() == g ) return false;
        constructSlot( slot, groups );
        return true;
    }

    /**
     * @brief Attach FFT scratch/mask to the owning state components.
     */
    void attachFftToComponents() {
        for ( StateComponent& c : state_components_ ) {
            const System::MatrixSlot* s = registry_.slot( c.name );
            if ( !s || !s->fft ) continue;
            auto it = tagged_mats_.find( c.name + "_fft" );
            if ( it == tagged_mats_.end() || it->second.count() == 0 ) continue;
            c.has_fft = true;
            c.fft = &it->second;
            c.fft_mask = nullptr;
            if ( s->fft_mask ) {
                auto mit = tagged_mats_.find( *s->fft_mask );
                if ( mit != tagged_mats_.end() && mit->second.count() > 0 ) c.fft_mask = &mit->second;
            }
        }
    }

   public:
    /**
     * @brief Rebuild the hot-path envelope binding list from the declared envelope slot names.
     * @param[in] envelope_names [const std::vector<std::string>&] The active system's declared `& envelope` matrices.
     * @note Called once after constructAll(), and again after an on-demand allocation.
     */
    void buildEnvelopeBindings( const std::vector<std::string>& envelope_names ) {
        envelope_bindings_.clear();
        for ( const std::string& n : envelope_names ) {
            SlotHandle h = handleFor( n );
            if ( !h.bound ) continue;
            if ( !h.complex_mat && !h.real_mat ) continue;
            EnvelopeBinding b;
            b.name = n;
            b.complex_mat = h.complex_mat;
            b.real_mat = h.real_mat;
            envelope_bindings_.push_back( b );
        }
    }
};

}
