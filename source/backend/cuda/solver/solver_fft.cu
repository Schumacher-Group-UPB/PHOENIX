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

    matrix.wavefunction_plus.toFull( matrix.fft_plus.devicePtr() );
    // Calculate the actual FFTs
    fft_->transform_2d( matrix.fft_plus.devicePtr(), matrix.fft_plus.devicePtr(), system.p.N_c, system.p.N_r, FFTDirection::forward );

    // Do the FFT and the shifting here already for visualization only
    if ( system.use_twin_mode ) {
        matrix.wavefunction_minus.toFull( matrix.fft_minus.devicePtr() );
        fft_->transform_2d( matrix.fft_minus.devicePtr(), matrix.fft_minus.devicePtr(), system.p.N_c, system.p.N_r, FFTDirection::forward );
    }

    if ( not apply_mask )
        return;

    // Apply the FFT Mask Filter (JIT path: the DSL fft_mask kernel).
    auto mask = [&]( const char* name, void* data, void* mask_data ) {
        KernelRuntime::Key key;
        key.family = KernelRuntime::Family::FftMask;
        KernelRuntime::MatrixBindings m;
        m.emplace( "data", DSL::SlangBuffer{ data, full } );
        m.emplace( "mask", DSL::SlangBuffer{ mask_data, full } );
        dispatcher().jit().launch( key, m, 0, toShape( grid_size, block_size ), name, 0, 0 );
    };
    mask( "FFT Mask Plus", matrix.fft_plus.devicePtr(), matrix.fft_mask_plus.devicePtr() );
    if ( system.use_twin_mode )
        mask( "FFT Mask Minus", matrix.fft_minus.devicePtr(), matrix.fft_mask_minus.devicePtr() );

    // Transform back.
    fft_->transform_2d( matrix.fft_plus.devicePtr(), matrix.wavefunction_plus.fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
    matrix.wavefunction_plus.toSubgrids();

    if ( system.use_twin_mode ) {
        fft_->transform_2d( matrix.fft_minus.devicePtr(), matrix.wavefunction_minus.fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
        matrix.wavefunction_minus.toSubgrids();
    }
}
