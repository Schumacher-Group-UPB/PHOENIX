#pragma once
#include "core/types.hpp"
#include "solver/device_matrix.hpp"
#include "backend/dispatcher.hpp"
#include "solver/tagged_device_buffer.hpp"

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

    // Random Number generator and buffer. We only need a single random number matrix of size subgrid_x*subgrid_y
    // These can also be simple device buffers, as subgridding is not required here
    // (the RNG engine state lives on the backend RNG object, not here).
    PHOENIX::TaggedDeviceBuffer random_number;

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
    void constructAll( Dispatcher& dispatcher, DSL::PrecisionCeiling precision, const int N_c, const int N_r, bool use_twin_mode, bool use_fft, bool use_stochastic, bool use_reservoir, int k_max, const int n_pulses_plus, const int n_pumps_plus, const int n_potentials_plus, const int n_pulses_minus, const int n_pumps_minus, const int n_potentials_minus, const int subgrids_columns, const int subgrids_rows, const int halo_size, bool render_active ) {
        // Cache triggers
        this->use_twin_mode = use_twin_mode;
        this->use_fft = use_fft;
        this->use_stochastic = use_stochastic;
        this->use_reservoir = use_reservoir;

        const BufferPersistence display = render_active ? BufferPersistence::PersistentBoth : BufferPersistence::PersistentDevice;
        const BufferPersistence compute = BufferPersistence::PersistentDevice;

        const DSL::VectorType complex_elem = deviceElemFor( true, precision );
        const DSL::VectorType real_elem = deviceElemFor( false, precision );

        // MARK: Plus Components
        // ======================================================================================================== //
        // =------------------------- Construct Plus Components of the matrices ----------------------------------= //
        // ======================================================================================================== //

        // Wavefunction and Reservoir Matrices
        wavefunction_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "wavefunction_plus", 1, display );
        buffer_wavefunction_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "buffer_wavefunction_plus", 1, display );

        initial_state_plus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        if ( use_reservoir ) {
            reservoir_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "reservoir_plus", 1, display );
            buffer_reservoir_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "buffer_reservoir_plus", 1, display );
            initial_reservoir_plus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        }

        // Pump, Pulse and Potential Matrices
        pump_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, real_elem, "pump_plus", n_pumps_plus, display );
        pulse_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "pulse_plus", n_pulses_plus, display );
        potential_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, real_elem, "potential_plus", n_potentials_plus, display );

        k_wavefunction_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "k_wavefunction_plus_" + std::to_string( k_max ), k_max, compute );
        if ( use_reservoir )
            k_reservoir_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "k_reservoir_plus_" + std::to_string( k_max ), k_max, compute );

        // FFT Matrices
        if ( use_fft ) {
            fft_plus.construct( dispatcher, complex_elem, N_c * N_r, "fft_plus", compute );
            fft_mask_plus.construct( dispatcher, real_elem, N_c * N_r, "fft_mask_plus", compute );
            fft_display_plus.construct( dispatcher, N_r, N_c, 1, 1, 0, complex_elem, "fft_display_plus", 1, display );
            fft_mask_display_plus.construct( dispatcher, N_r, N_c, 1, 1, 0, real_elem, "fft_mask_display_plus", 1, display );
        }

        // MARK: Independent Components
        // ======================================================================================================== //
        // =------------------------------------ Independent Components ------------------------------------------= //
        // ======================================================================================================== //

        // Random Number generator and buffer
        if ( use_stochastic ) {
            const Type::uint32 subgrid_N = ( N_c / subgrids_columns + 2 * halo_size ) * ( N_r / subgrids_rows + 2 * halo_size );
            random_number.construct( dispatcher, complex_elem, subgrid_N, "random_number", compute );
        }

        // RK Error Matrix. For now, use k_max > 4 as a construction condition.
        // TODO: we removed RK45, so we dont need this any more.
        //if ( k_max > 4 )
            rk_error.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, real_elem, "rk_error", 1, display );

        // Construct the halo map. 6*total halo points because we have 6 coordinates for each point
        const Type::uint32 total_halo_points = ( N_c + 2 * halo_size ) * ( N_r + 2 * halo_size ) - N_c * N_r;
        halo_map_host.assign( size_t( total_halo_points ) * 6, 0 );
        halo_map.construct( dispatcher, DSL::VectorType::Int32, halo_map_host.size(), "halo_map",
                            BufferPersistence::PersistentDevice );

        // User defined matrices
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, name ) name.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, deviceElemFor( std::is_same_v<type, Type::complex>, precision ), #name, 1, compute );
        MATRIX_LIST
    #undef X
#endif

        if ( not use_twin_mode )
            return;

        // MARK: Minus Components
        // ======================================================================================================== //
        // =------------------------- Construct Minus Components of the matrices ---------------------------------= //
        // ======================================================================================================== //

        // Wavefunction and Reservoir Matrices
        wavefunction_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "wavefunction_minus", 1, display );
        buffer_wavefunction_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "buffer_wavefunction_minus", 1, display );
        initial_state_minus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        if ( use_reservoir ) {
            reservoir_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "reservoir_minus", 1, display );
            buffer_reservoir_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "buffer_reservoir_minus", 1, display );
            initial_reservoir_minus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        }

        // Pump, Pulse and Potential Matrices
        pump_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, real_elem, "pump_minus", n_pumps_minus, display );
        pulse_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "pulse_minus", n_pulses_minus, display );
        potential_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, real_elem, "potential_minus", n_potentials_minus, display );

        // K Matrices
        k_wavefunction_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "k_wavefunction_minus_" + std::to_string( k_max ), k_max, compute );
        if ( use_reservoir )
            k_reservoir_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, complex_elem, "k_reservoir_minus_" + std::to_string( k_max ), k_max, compute );

        // FFT Matrices
        if ( use_fft ) {
            fft_minus.construct( dispatcher, complex_elem, N_c * N_r, "fft_minus", compute );
            fft_mask_minus.construct( dispatcher, real_elem, N_c * N_r, "fft_mask_minus", compute );
            fft_display_minus.construct( dispatcher, N_r, N_c, 1, 1, 0, complex_elem, "fft_display_minus", 1, display );
            fft_mask_display_minus.construct( dispatcher, N_r, N_c, 1, 1, 0, real_elem, "fft_mask_display_minus", 1, display );
        }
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
            ptrs.random_number = random_number.devicePtr();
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
