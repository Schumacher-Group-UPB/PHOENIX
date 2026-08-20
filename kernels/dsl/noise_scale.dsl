# PHOENIX DSL kernel -- noise_scale (in-place per-channel rescale)
#
# Op-for-op mirror of `noise_scale` (subplan 06): scales the real and imag
# channels of a correlated-noise field back to the requested amplitude after
# the separable convolution (the analytic-gain division is folded into the
# scales by the host RNG).

-- Input --
buffer : complex64 | complex32 & matrix
real_scale : float64 | float32
imag_scale : float64 | float32
-- Output --
buffer : complex64 | complex32 & matrix
-- Kernel --
    buffer[i] = cmake(creal(buffer[i]) * real_scale, cimag(buffer[i]) * imag_scale);
