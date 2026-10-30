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
 * @brief Owns every compute matrix of a run. Storage is keyed by the declared
 *        matrix name, built generically from the active system document — there
 *        is no hardcoded matrix-name ladder.
 *
 * A declared slot maps to exactly one storage family:
 *   - a `state` slot: a current grid matrix + step buffer + k-stage matrix
 *     (`k_max` groups) + host initial-condition vector, exposed as a
 *     `StateComponent`;
 *   - an `& fft` spectrum slot (`<matrix>_fft`): a full-grid tagged buffer +
 *     display mirror;
 *   - an FFT mask slot (`& fft mask <mask>`): a full-grid tagged buffer +
 *     display mirror (only when the mask envelope is non-empty);
 *   - a regen noise slot (`regen` + `init random`): a grid matrix + a full-grid
 *     staging matrix;
 *   - a state initial-condition source (`& init envelope/copy <slot>`): no grid
 *     storage — it feeds the state's host initial vector;
 *   - any other input/auxiliary slot: a grid matrix with the declared group
 *     count.
 *
 * The typed handles the hot path reads (`components()`, `envelopeBindings()`,
 * `regenFields()`) are precomputed once in constructAll(); the hot loop does no
 * string hashing. `ensure()` allocates a missing slot (and derived storage) on
 * demand, for live envelope edits / replay. Move-only: owns device allocations.
 */
struct MatrixContainer {
    /**
     * @brief A resolved state component.
     *
     * Built once in constructAll() from the declared `state` slots in
     * declaration order, so solver operations (swap / drain / restore /
     * normalize / FFT-filter) iterate handles instead of naming matrices.
     */
    struct StateComponent {
        std::string name;    ///< declared matrix name
        int slot_index = -1; ///< index into registry_.slots()
        bool normalize = false; ///< `& normalize`: imaginary-time normalization target
        bool error_exclude = false; ///< `& error_exclude`: not part of the adaptive error norm

        /**
         * Optional FFT filter scratch (from an `& fft` / `& fft mask` slot bound
         * to this component). `has_fft` is false when the component has none.
         */
        bool has_fft = false;
        TaggedDeviceBuffer* fft = nullptr;      ///< spectrum scratch buffer
        TaggedDeviceBuffer* fft_mask = nullptr; ///< filter mask buffer (null when no mask)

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

    /** One declared `& envelope` matrix resolved to its storage, for the hot
     *  launch path (no per-launch string lookup). */
    struct EnvelopeBinding {
        std::string name;                       ///< declared matrix name
        DeviceMatrix<Type::complex>* complex_mat = nullptr; ///< when the grid is complex
        DeviceMatrix<Type::real>* real_mat = nullptr;       ///< when the grid is real
    };

    /** One regen noise field: its per-subgrid grid matrix and full-grid staging. */
    struct RegenField {
        std::string name;
        DeviceMatrix<Type::complex>* grid = nullptr;
        DeviceMatrix<Type::complex>* full = nullptr;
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
     * `bound` is false for declared-but-unbound slots (the temporal-amplitude
     * matrices and the state initial-condition sources). `state` marks a state
     * component and carries its initial-condition host vector.
     */
    struct SlotHandle {
        DeviceMatrix<Type::complex>*      complex_mat  = nullptr; ///< complex binding target
        DeviceMatrix<Type::real>*         real_mat     = nullptr; ///< real binding target
        Type::host_vector<Type::complex>* initial_host = nullptr; ///< initial-condition host vector (state slots)
        /**
         * Raw FFT scratch/mask buffer (complex for a spectrum, real for a mask).
         * The display DeviceMatrix mirror is only synced while rendering;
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
     *
     * Cold-path lookup for the GUI, output and analysis (never the hot loop).
     * @param raw  the declared name or `& output` name.
     * @return     the handle; unbound when nothing matches.
     */
    SlotHandle handleForOutput( const std::string& raw ) {
        if ( registry_.contains( raw ) ) return handleFor( raw );
        for ( const System::MatrixSlot& s : registry_.slots() )
            if ( s.output_name == raw ) return handleFor( s.name );
        return SlotHandle{};
    }

    /** @return the declared slot whose name or output name is `raw`, or nullptr. */
    const PHOENIX::System::MatrixSlot* slotByName( const std::string& raw ) const {
        if ( const System::MatrixSlot* s = registry_.slot( raw ) ) return s;
        for ( const System::MatrixSlot& s : registry_.slots() )
            if ( s.output_name == raw ) return &s;
        return nullptr;
    }

    /** @return every active regen noise field, for the solver's regenerate path. */
    const std::vector<RegenField>& regenFields() const { return regen_fields_; }
    /** @return the active regen field named `name`, or nullptr when inactive/absent. */
    const RegenField* regenField( const std::string& name ) const {
        for ( const RegenField& rf : regen_fields_ )
            if ( rf.name == name ) return &rf;
        return nullptr;
    }
    /** @return the active envelope bindings (hot launch path). */
    const std::vector<EnvelopeBinding>& envelopeBindings() const { return envelope_bindings_; }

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
     * @brief Allocate every active matrix the active system document declares.
     *
     * @param dispatcher        the active backend's buffer factory.
     * @param precision         the runtime device-precision ceiling.
     * @param N_c,N_r           full-grid dimensions.
     * @param use_fft           allocate the FFT spectrum/mask buffers.
     * @param k_max             number of K stages to allocate.
     * @param envelope_groups   group count per declared envelope slot.
     * @param subgrids_columns  subgrid layout columns.
     * @param subgrids_rows     subgrid layout rows.
     * @param halo_size         halo rings per subgrid.
     * @param render_active     keep host mirrors for the GUI display set.
     * @param guard_defines     the guard `#define` map driving slot activation.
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
        initial_host_.clear();
        regen_fields_.clear();
        envelope_bindings_.clear();
        for ( int ci : registry_.stateComponents() )
            declared_state_names_.push_back( registry_.slot( (std::size_t)ci ).name );

        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            if ( !slot.active ) continue;
            constructSlot( slot, slot.group_count );
        }

        // The adaptive-step error matrix is required by every RK iterator even
        // when the active system does not declare it.
        constructRealAt( rk_error, "rk_error", 1, display_ );

        attachFftToComponents();

        // The exact copy-list size: one entry per copied element, expanded
        // across the whole subgrid layout (see buildHaloCopies). Computed from
        // the same span loops, so allocation and content cannot drift.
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
     *
     * Used to grow an envelope's group count or to materialise a matrix that
     * was not allocated at startup (a guard-off slot, an FFT buffer). The caller
     * must mark the plan dirty so kernels re-emit with the new arguments.
     *
     * @param name    the declared matrix name.
     * @param groups  desired group count (<=0 => the slot's declared count, or 1).
     * @return        true when new storage was allocated.
     */
    bool ensure( const std::string& name, int groups ) {
        const System::MatrixSlot* slot = registry_.slot( name );
        if ( !slot ) return false;
        if ( groups <= 0 ) groups = slot->group_count > 0 ? slot->group_count : 1;

        // Already fully allocated with the desired group count?
        const bool grew = ensureSlot( *slot, groups );
        if ( grew ) attachFftToComponents();
        return grew;
    }

    /**
     * @brief Recompute the allocation gate from a refreshed guard map and
     *        materialize every slot that just became active.
     *
     * The guard map is normally frozen at startup, but a live edit of a parameter
     * or envelope that a guard reads can flip it (raising `stochastic_amplitude`
     * turns on `PHOENIX_USE_STOCHASTIC`; adding a pump turns on
     * `PHOENIX_USE_PUMP`). This rebuilds the descriptor registry so
     * `MatrixSlot::active` (and the GUI's `available`) tracks the new map and the
     * current envelope group counts, then allocates every now-active slot that
     * has no storage yet. Existing storage is never touched, and the allocation
     * path is identical to constructAll() — `ensureSlot(slot, slot.group_count)`.
     *
     * @param guards           the freshly evaluated guard map (`name -> 0|1`).
     * @param envelope_groups  current group count per declared envelope slot.
     * @return true when any new storage was allocated.
     */
    bool reconcileAllocation( const std::map<std::string, int>& guards,
                              const std::map<std::string, int>& envelope_groups ) {
        // Capture the previous gate/group state so only slots that genuinely
        // changed are touched. This matters: `ensureSlot` for an `fft_scratch`
        // slot force-enables `use_fft_`, so blindly walking every active slot
        // would allocate FFT buffers for a run that never scheduled FFT.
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
        // Descriptors only: rebuilding the registry neither creates nor destroys
        // device storage. `state_components_` keep their slot indices (same
        // document, same declaration order).
        registry_.build( PHOENIX::System::activeDocument(), build );

        bool allocated = false;
        for ( const PHOENIX::System::MatrixSlot& slot : registry_.slots() ) {
            if ( !slot.active ) continue;
            const auto prev_active = was_active.find( slot.name );
            const auto prev_groups = was_groups.find( slot.name );
            const bool changed = prev_active == was_active.end() || !prev_active->second ||
                                 prev_groups == was_groups.end() || prev_groups->second != slot.group_count;
            if ( !changed ) continue; // already had storage; never touch it
            if ( ensureSlot( slot, slot.group_count ) ) allocated = true;
        }

        if ( allocated ) attachFftToComponents();
        return allocated;
    }

    /** @brief The active backend's dispatcher, cached for on-demand allocation. */
    Dispatcher* dispatcher_ = nullptr;
    /** @brief The runtime device-precision ceiling, cached for on-demand allocation. */
    DSL::PrecisionCeiling precision_ = DSL::PrecisionCeiling::FP32;
    /** @brief True while the GUI renders (display persistence), cached. */
    bool render_active_ = false;
    /** @brief Geometry, cached for on-demand allocation. */
    int N_c_ = 0, N_r_ = 0, subgrids_columns_ = 1, subgrids_rows_ = 1, halo_size_ = 0, k_max_ = 1;
    /** @brief True when FFT buffers are allocated this run. */
    bool use_fft_ = false;
    /** @brief Cached device element types / persistence. */
    DSL::VectorType complex_elem_ = DSL::VectorType::Complex32;
    DSL::VectorType real_elem_ = DSL::VectorType::Float32;
    BufferPersistence display_ = BufferPersistence::PersistentDevice;
    BufferPersistence compute_ = BufferPersistence::PersistentDevice;

    /** @brief Named grid storage (complex family). Keyed by declared name. */
    std::map<std::string, PHOENIX::DeviceMatrix<Type::complex>> complex_mats_;
    /** @brief Named grid storage (real family). Keyed by declared name. */
    std::map<std::string, PHOENIX::DeviceMatrix<Type::real>> real_mats_;
    /** @brief Full-grid tagged buffers (FFT spectrum/mask), keyed by declared name. */
    std::map<std::string, PHOENIX::TaggedDeviceBuffer> tagged_mats_;
    /** @brief State initial-condition host vectors, keyed by component name. */
    std::map<std::string, PHOENIX::Type::host_vector<Type::complex>> initial_host_;

    /** @brief Regen noise fields (grid + full staging). */
    std::vector<RegenField> regen_fields_;
    /** @brief Resolved envelope matrix handles (hot launch path). */
    std::vector<EnvelopeBinding> envelope_bindings_;

    /** Adaptive-step error estimate (solver-internal scratch). */
    PHOENIX::DeviceMatrix<Type::real> rk_error;

    /**
     * The halo map is handed to a DSL kernel as a binding, so it must be
     * allocated by the ACTIVE backend. `halo_map_host` keeps the host copy; its
     * size is needed on the host.
     */
    TaggedDeviceBuffer halo_map;
    std::vector<int> halo_map_host;

    /** Description of what the active system owns, built in constructAll(). */
    PHOENIX::System::MatrixRegistry registry_;

    // ------------------------------------------------------------------
    // Internals
    // ------------------------------------------------------------------

    /** @brief Construct a complex grid matrix at the cached geometry. */
    void constructComplexAt( PHOENIX::DeviceMatrix<Type::complex>& m, const std::string& name, Type::uint32 groups, BufferPersistence p ) {
        m.construct( *dispatcher_, N_r_, N_c_, subgrids_columns_, subgrids_rows_, halo_size_, complex_elem_, name, groups, p );
    }
    /** @brief Construct a real grid matrix at the cached geometry. */
    void constructRealAt( PHOENIX::DeviceMatrix<Type::real>& m, const std::string& name, Type::uint32 groups, BufferPersistence p ) {
        m.construct( *dispatcher_, N_r_, N_c_, subgrids_columns_, subgrids_rows_, halo_size_, real_elem_, name, groups, p );
    }
    /** @brief Construct a full-grid (1x1, halo-0) display matrix. */
    void constructDisplayComplex( const std::string& name ) {
        auto& m = complex_mats_[name];
        m = PHOENIX::DeviceMatrix<Type::complex>{};
        m.construct( *dispatcher_, N_r_, N_c_, 1, 1, 0, complex_elem_, name, 1, display_ );
    }
    void constructDisplayReal( const std::string& name ) {
        auto& m = real_mats_[name];
        m = PHOENIX::DeviceMatrix<Type::real>{};
        m.construct( *dispatcher_, N_r_, N_c_, 1, 1, 0, real_elem_, name, 1, display_ );
    }

    /** @brief Append a state component for `name` after its storage exists. */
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

    /** @brief Construct every form of a declared slot (allocation path). */
    void constructSlot( const PHOENIX::System::MatrixSlot& slot, int groups ) {
        const std::string& n = slot.name;

        // --- State component: current + buffer + k-stage + initial host. ---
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

        // --- A state's initial-condition source: no grid storage of its own. ---
        if ( slot.init_source ) return;

        // --- FFT spectrum scratch (`<matrix>_fft`). ---
        if ( slot.fft_scratch ) {
            if ( !use_fft_ ) return;
            auto& t = tagged_mats_[n];
            t.construct( *dispatcher_, complex_elem_, size_t( N_c_ ) * size_t( N_r_ ), n, compute_ );
            constructDisplayComplex( n );
            return;
        }

        // --- FFT mask (named by another matrix's `& fft mask`). ---
        if ( slot.is_fft_mask ) {
            if ( !use_fft_ || groups <= 0 ) return;
            const DSL::VectorType elem = slot.complex_family ? complex_elem_ : real_elem_;
            auto& t = tagged_mats_[n];
            t.construct( *dispatcher_, elem, size_t( N_c_ ) * size_t( N_r_ ), n, compute_ );
            if ( slot.complex_family ) constructDisplayComplex( n );
            else constructDisplayReal( n );
            return;
        }

        // --- Regen noise field (`regen` + `init random`): grid + full staging. ---
        if ( slot.regen && slot.random ) {
            // The grid is the DISPLAYED matrix (the GP bodies call it dW), so it
            // gets a host mirror when rendering; the full-grid staging is a
            // compute-only intermediary. Without display persistence the GUI
            // would read a zero-filled lazy mirror (the field is regenerated on
            // the device every step, never downloaded).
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

        // --- The solver-internal adaptive-error scratch is allocated below. ---
        if ( n == "rk_error" ) return;

        // --- Any other input/auxiliary grid matrix. ---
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
     * @brief Allocate `slot` if missing (or if a grid matrix's group count
     *        differs); no-op otherwise.
     * @return true when new storage was allocated.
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

    /** @brief Attach FFT scratch/mask to the owning state components. */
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
     * @brief Rebuild the hot-path envelope binding list from the declared
     *        envelope slot names. Called once after constructAll(), and again
     *        after an on-demand allocation changes the storage set.
     * @param envelope_names  the active system's declared `& envelope` matrices.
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

} // namespace PHOENIX
