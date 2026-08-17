#include "cuda/typedef.cuh"
#include "kernel/kernel_fft.cuh"
#include "system/system_parameters.hpp"
#include "solver/solver.hpp"

#define fft_template_type PHOENIX::Type::complex, PHOENIX::Type::real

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

    // Apply the FFT Mask Filter
    CALL_FULL_KERNEL( PHOENIX::Kernel::kernel_mask_fft<fft_template_type>, "FFT Mask Plus", grid_size, block_size, 0, // 0 = default stream
                      GET_RAW_PTR( matrix.fft_plus ), GET_RAW_PTR( matrix.fft_mask_plus ), system.p.N_c * system.p.N_r );

    if ( system.use_twin_mode ) {
        CALL_FULL_KERNEL( PHOENIX::Kernel::kernel_mask_fft<fft_template_type>, "FFT Mask Minus", grid_size, block_size, 0, // 0 = default stream
                          GET_RAW_PTR( matrix.fft_minus ), GET_RAW_PTR( matrix.fft_mask_minus ), system.p.N_c * system.p.N_r );
    }

    // Transform back.
    fft_->transform_2d( GET_RAW_PTR( matrix.fft_plus ), matrix.wavefunction_plus.fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
    matrix.wavefunction_plus.toSubgrids();

    if ( system.use_twin_mode ) {
        fft_->transform_2d( GET_RAW_PTR( matrix.fft_minus ), matrix.wavefunction_minus.fullMatrixPointer(), system.p.N_c, system.p.N_r, FFTDirection::inverse );
        matrix.wavefunction_minus.toSubgrids();
    }
}
