# PHOENIX DSL kernel -- fft_mask (apply the FFT filter mask)
#
# Op-for-op mirror of `kernel_mask_fft` (subplan 16): data[i] = data[i]/N *
# mask[i] with N = N_c*N_r. Full-grid kernel (geometry {N_c, N_r, 0, 0, N_c});
# `stage_stride` is the padded area N_c*N_r, i.e. exactly N. `data` is inout:
# the mask is applied in place on the forward-transformed spectrum.

-- Input --
data : complex64 | complex32 & matrix
mask : float64 | float32 & matrix
-- Output --
data : complex64 | complex32 & matrix
-- Kernel --
    data[i] = data[i] / stage_stride * mask[i];
