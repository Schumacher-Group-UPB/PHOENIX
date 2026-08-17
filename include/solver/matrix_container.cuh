#pragma once
#include "cuda/typedef.cuh"
#include "cuda/cuda_matrix.cuh"
#include "backend/dispatcher.hpp"

namespace PHOENIX {

// #define MATRIX_LIST \ // <--- Backslash at the end of every but the last line!
// DEFINE_MATRIX(Type::complex, custom_matrix ) // \  <--- Backslash at the end of every but the last line!
/////////////////////////////
// Add your matrices here. //
// Make sure to end each   //
// but the last line with  //
// a backslash!            //
/////////////////////////////

struct MatrixContainer {
    // Cache triggers
    bool use_twin_mode, use_fft, use_stochastic, use_reservoir;

    // Wavefunction and Reservoir Matrices.
    PHOENIX::CUDAMatrix<Type::complex> wavefunction_plus, wavefunction_minus, reservoir_plus, reservoir_minus;
    // Corresponding Buffer Matrices
    PHOENIX::CUDAMatrix<Type::complex> buffer_wavefunction_plus, buffer_wavefunction_minus, buffer_reservoir_plus, buffer_reservoir_minus;
    // Corresponding initial States. These are simple host vectors, not CUDAMatrices.
    PHOENIX::Type::host_vector<Type::complex> initial_state_plus, initial_state_minus, initial_reservoir_plus, initial_reservoir_minus;

    // Pump, Pulse and Potential Matrices. These are vectors of CUDAMatrices.
    PHOENIX::CUDAMatrix<Type::complex> pulse_plus, pulse_minus;
    PHOENIX::CUDAMatrix<Type::real> pump_plus, pump_minus, potential_plus, potential_minus;

    // FFT Matrices. These are simple device vectors, not CUDAMatrices.
    PHOENIX::Type::device_vector<Type::complex> fft_plus, fft_minus;
    PHOENIX::Type::device_vector<Type::real> fft_mask_plus, fft_mask_minus;
    // Display mirrors for FFT matrices (host+device, used only for GUI sync).
    PHOENIX::CUDAMatrix<Type::complex> fft_display_plus, fft_display_minus;
    PHOENIX::CUDAMatrix<Type::real> fft_mask_display_plus, fft_mask_display_minus;

    // Random Number generator and buffer. We only need a single random number matrix of size subgrid_x*subgrid_y
    // These can also be simple device vectors, as subgridding is not required here
    PHOENIX::Type::device_vector<Type::complex> random_number;
    PHOENIX::Type::device_vector<Type::cuda_random_state> random_state;

    // RK45 Style Error Matrix.
    PHOENIX::CUDAMatrix<Type::real> rk_error;

    // K Matrices. These are vectors of CUDAMatrices.
    PHOENIX::CUDAMatrix<Type::complex> k_wavefunction_plus, k_wavefunction_minus, k_reservoir_plus, k_reservoir_minus;

    // Halo Map
    PHOENIX::Type::device_vector<int> halo_map;

// User Defined Matrices
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, name ) PHOENIX::CUDAMatrix<type> name;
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
    // H6 persistence (D-36): every matrix is persistent_device (device-resident
    // compute). The GUI display set additionally keeps a host mirror
    // (persistent_host) while rendering is active (render_active); headless
    // runs keep only the device side (host mirror transient, freed after sync).
    // The K (stage) matrices are pure compute scratch: device-only.
    void constructAll( Dispatcher& dispatcher, const int N_c, const int N_r, bool use_twin_mode, bool use_fft, bool use_stochastic, bool use_reservoir, int k_max, const int n_pulses_plus, const int n_pumps_plus, const int n_potentials_plus, const int n_pulses_minus, const int n_pumps_minus, const int n_potentials_minus, const int subgrids_columns, const int subgrids_rows, const int halo_size, bool render_active ) {
        // Cache triggers
        this->use_twin_mode = use_twin_mode;
        this->use_fft = use_fft;
        this->use_stochastic = use_stochastic;
        this->use_reservoir = use_reservoir;

        const BufferPersistence display = render_active ? BufferPersistence::PersistentBoth : BufferPersistence::PersistentDevice;
        const BufferPersistence compute = BufferPersistence::PersistentDevice;

        // MARK: Plus Components
        // ======================================================================================================== //
        // =------------------------- Construct Plus Components of the matrices ----------------------------------= //
        // ======================================================================================================== //

        // Wavefunction and Reservoir Matrices
        wavefunction_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "wavefunction_plus", 1, display );
        buffer_wavefunction_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "buffer_wavefunction_plus", 1, display );

        initial_state_plus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        if ( use_reservoir ) {
            reservoir_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "reservoir_plus", 1, display );
            buffer_reservoir_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "buffer_reservoir_plus", 1, display );
            initial_reservoir_plus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        }

        // Pump, Pulse and Potential Matrices
        pump_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "pump_plus", n_pumps_plus, display );
        pulse_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "pulse_plus", n_pulses_plus, display );
        potential_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "potential_plus", n_potentials_plus, display );

        k_wavefunction_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "k_wavefunction_plus_" + std::to_string( k_max ), k_max, compute );
        if ( use_reservoir )
            k_reservoir_plus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "k_reservoir_plus_" + std::to_string( k_max ), k_max, compute );

        // FFT Matrices
        if ( use_fft ) {
            fft_plus = PHOENIX::Type::device_vector<Type::complex>( N_c * N_r );
            fft_mask_plus = PHOENIX::Type::device_vector<Type::real>( N_c * N_r );
            fft_display_plus.construct( dispatcher, N_r, N_c, 1, 1, 0, "fft_display_plus", 1, display );
            fft_mask_display_plus.construct( dispatcher, N_r, N_c, 1, 1, 0, "fft_mask_display_plus", 1, display );
        }

        // MARK: Independent Components
        // ======================================================================================================== //
        // =------------------------------------ Independent Components ------------------------------------------= //
        // ======================================================================================================== //

        // Random Number generator and buffer
        if ( use_stochastic ) {
            const Type::uint32 subgrid_N = ( N_c / subgrids_columns + 2 * halo_size ) * ( N_r / subgrids_rows + 2 * halo_size );
            random_number = PHOENIX::Type::device_vector<Type::complex>( subgrid_N );
            random_state = PHOENIX::Type::device_vector<Type::cuda_random_state>( subgrid_N );
        }

        // RK Error Matrix. For now, use k_max > 4 as a construction condition.
        // TODO: we removed RK45, so we dont need this any more.
        //if ( k_max > 4 )
            rk_error.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "rk_error", 1, display );

        // Construct the halo map. 6*total halo points because we have 6 coordinates for each point
        const Type::uint32 total_halo_points = ( N_c + 2 * halo_size ) * ( N_r + 2 * halo_size ) - N_c * N_r;
        halo_map = PHOENIX::Type::device_vector<int>( total_halo_points * 6 );

        // User defined matrices
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, name ) name.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, #name, 1, compute );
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
        wavefunction_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "wavefunction_minus", 1, display );
        buffer_wavefunction_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "buffer_wavefunction_minus", 1, display );
        initial_state_minus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        if ( use_reservoir ) {
            reservoir_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "reservoir_minus", 1, display );
            buffer_reservoir_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "buffer_reservoir_minus", 1, display );
            initial_reservoir_minus = PHOENIX::Type::host_vector<Type::complex>( N_c * N_r );
        }

        // Pump, Pulse and Potential Matrices
        pump_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "pump_minus", n_pumps_minus, display );
        pulse_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "pulse_minus", n_pulses_minus, display );
        potential_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "potential_minus", n_potentials_minus, display );

        // K Matrices
        k_wavefunction_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "k_wavefunction_minus_" + std::to_string( k_max ), k_max, compute );
        if ( use_reservoir )
            k_reservoir_minus.construct( dispatcher, N_r, N_c, subgrids_columns, subgrids_rows, halo_size, "k_reservoir_minus_" + std::to_string( k_max ), k_max, compute );

        // FFT Matrices
        if ( use_fft ) {
            fft_minus = PHOENIX::Type::device_vector<Type::complex>( N_c * N_r );
            fft_mask_minus = PHOENIX::Type::device_vector<Type::real>( N_c * N_r );
            fft_display_minus.construct( dispatcher, N_r, N_c, 1, 1, 0, "fft_display_minus", 1, display );
            fft_mask_display_minus.construct( dispatcher, N_r, N_c, 1, 1, 0, "fft_mask_display_minus", 1, display );
        }
    }

    struct Pointers {
        // Wavefunction and Reservoir Matrices
        Type::complex* wavefunction_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* wavefunction_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* reservoir_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* reservoir_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        // Corresponding Buffer Matrices
        Type::complex* buffer_wavefunction_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* buffer_wavefunction_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* buffer_reservoir_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* buffer_reservoir_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;

        // Pump, Pulse and Potential Matrices
        Type::real* pump_plus PHOENIX_ALIGNED( Type::real ) = nullptr;
        Type::real* pump_minus PHOENIX_ALIGNED( Type::real ) = nullptr;
        Type::complex* pulse_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* pulse_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::real* potential_plus PHOENIX_ALIGNED( Type::real ) = nullptr;
        Type::real* potential_minus PHOENIX_ALIGNED( Type::real ) = nullptr;

        // K Matrices
        Type::complex* k_wavefunction_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* k_wavefunction_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* k_reservoir_plus PHOENIX_ALIGNED( Type::complex ) = nullptr;
        Type::complex* k_reservoir_minus PHOENIX_ALIGNED( Type::complex ) = nullptr;

        // FFT Matrices
        Type::complex* fft_plus = nullptr;
        Type::complex* fft_minus = nullptr;
        Type::real* fft_mask_plus = nullptr;
        Type::real* fft_mask_minus = nullptr;

        // Random Number generator and buffer
        Type::complex* random_number = nullptr;
        Type::cuda_random_state* random_state = nullptr;

        // RK Error
        Type::real* rk_error = nullptr;

        // Halo Map
        int* halo_map = nullptr;

        // Custom Components
#ifdef MATRIX_LIST
    #define DEFINE_MATRIX( type, ptrstruct, name, size_scaling, condition_for_construction ) type* name = nullptr;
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
        ptrs.fft_plus = GET_RAW_PTR( fft_plus );
        if ( use_fft ) {
            ptrs.fft_mask_plus = GET_RAW_PTR( fft_mask_plus );
        }

        // MARK: Independent Components
        if ( use_stochastic ) {
            ptrs.random_number = GET_RAW_PTR( random_number );
            ptrs.random_state = GET_RAW_PTR( random_state );
        }

        ptrs.rk_error = rk_error.getDevicePtr( subgrid );

        // Halo Map
        ptrs.halo_map = GET_RAW_PTR( halo_map );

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
        ptrs.fft_minus = GET_RAW_PTR( fft_minus );
        if ( use_fft ) {
            ptrs.fft_mask_minus = GET_RAW_PTR( fft_mask_minus );
        }

        return ptrs;
    }
};

} // namespace PHOENIX
