#include "cuda/typedef.cuh"
#include "system/system_parameters.hpp"
#include "solver/solver.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"

/*
 * This function calculates the Fast Fourier Transformation of Psi+ and Psi-
 * and saves the result in dev_fft_plus and dev_fft_minus. These values can
 * then be grabbed using the getDeviceArrays() function. The FFT is then
 * shifted such that k = 0 is in the center of the FFT matrix. Then, the
 * FFT Filter is applied to the FFT, and the FFT is shifted back. Finally,
 * the inverse FFT is calculated and the result is saved in dev_current_Psi_Plus
 * and dev_current_Psi_Minus. The FFT Arrays are shifted once again for
 * visualization purposes.
 * NOTE/OPTIMIZATION: The Shift->Filter->Shift function will be changed later
 * to a cached filter mask, which itself will be shifted.
 */

void PHOENIX::Solver::applyFFTFilter( bool apply_mask ) {
    auto [block_size, grid_size] = getLaunchParameters( system.p.N_c, system.p.N_r );
    const size_t full = size_t( system.p.N_c ) * system.p.N_r;

    matrix.wavefunction_plus.toFull( matrix.fft_plus );
    // Calculate the actual FFTs
    fft_->transform_2d( GET_RAW_PTR( matrix.fft_plus ), GET_RAW_PTR( matrix.fft_plus ), system.p.N_c, system.p.N_r, FFTDirection::forward );

    // Do the FFT and the shifting here already for visualization only
    if ( system.use_twin_mode ) {
        matrix.wavefunction_minus.toFull( matrix.fft_minus );
        fft_->transform_2d( GET_RAW_PTR( matrix.fft_minus ), GET_RAW_PTR( matrix.fft_minus ), system.p.N_c, system.p.N_r, FFTDirection::forward );
    }

    if ( not apply_mask )
        return;

    // Apply the FFT Mask Filter (JIT path, subplan 16: the DSL fft_mask kernel).
    auto mask = [&]( const char* name, void* data, void* mask_data ) {
        JitRuntime::Key key;
        key.family = JitRuntime::Family::FftMask;
        JitRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, full } );
        m.emplace( "mask", DSL::SlangBuffer{ mask_data, full } );
        dispatcher().jit().launch( key, m, 0, grid_size, block_size, name, 0, 0 );
    };
    mask( "FFT Mask Plus", GET_RAW_PTR( matrix.fft_plus ), GET_RAW_PTR( matrix.fft_mask_plus ) );
    if ( system.use_twin_mode )
        mask( "FFT Mask Minus", GET_RAW_PTR( matrix.fft_minus ), GET_RAW_PTR( matrix.fft_mask_minus ) );

    // Transform back.
    fft_->transform_2d( GET_RAW_PTR( matrix.fft_plus ), matrix.wavefunction_plus.fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
    matrix.wavefunction_plus.toSubgrids();

    if ( system.use_twin_mode ) {
        fft_->transform_2d( GET_RAW_PTR( matrix.fft_minus ), matrix.wavefunction_minus.fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
        matrix.wavefunction_minus.toSubgrids();
    }
}
