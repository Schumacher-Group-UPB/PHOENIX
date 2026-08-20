# PHOENIX DSL kernel -- noise_convolve (separable Gaussian convolution pass)
#
# Op-for-op mirror of `noise_convolve<ConvPass>` (subplan 06): one clamped
# (zero-flux border) 1-D convolution pass over the complex field's real/imag
# channels. The axis is baked: PHOENIX_CONVOLVE_AXIS 1 = vertical, 0 =
# horizontal (the AOT's ConvPass template). Kernel weights are computed inline
# from sigma, so no weight buffer is transferred.
#
# width/height/sigma are runtime scalars supplied by the RNG backend; the grid
# is the whole buffer (geometry {width*height, 1, 0, 0, width*height}).

-- Input --
in : complex64 | complex32 & matrix
width : int32
height : int32
sigma : float64 | float32
-- Output --
out : complex64 | complex32 & matrix
-- Kernel --
    var row = i / width;
    var col = i % width;
    var r = Rng::gaussianKernelRadius(sigma);
    var wsum = sigma - sigma;
    for (int k = -r; k <= r; ++k)
        wsum += Rng::gaussianKernelWeight(sigma, k);
    var acc = cmake(sigma - sigma, sigma - sigma);
    for (int k = -r; k <= r; ++k)
    {
        var w = Rng::gaussianKernelWeight(sigma, k) / wsum;
        #if PHOENIX_CONVOLVE_AXIS
            var pos = row + k;
            var idx = (pos < 0 ? 0 : (pos >= height ? height - 1 : pos)) * width + col;
        #else
            var pos = col + k;
            var idx = row * width + (pos < 0 ? 0 : (pos >= width ? width - 1 : pos));
        #endif
        acc = cadd(acc, cmul_scalar(in[idx], w));
    }
    out[i] = acc;
