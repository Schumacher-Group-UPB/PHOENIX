# PHOENIX DSL kernel -- rng_gaussian (Philox Gaussian noise fill)
#
# Op-for-op mirror of `philox_fill_gaussian` (subplan 06, D-15): one complex
# standard-normal pair per element from the counter (element, step) under key
# (seed), each channel scaled by its amplitude. Stateless, counter-based, so
# identical (seed, step) produce an identical stream on every backend.
#
# The kernel is launched full-grid (geometry {count, 1, 0, 0, count}, so `i`
# runs over the whole buffer) on the default stream, outside any recorded plan
# (the solver regenerates noise once per step).

-- Input --
buffer : complex64 | complex32 & matrix
seed : int32
step : int32
real_amp : float64 | float32
imag_amp : float64 | float32
-- Output --
buffer : complex64 | complex32 & matrix
-- Kernel --
    var key = Rng::PhiloxKey(uint(seed), 0u);
    var ctr = Rng::PhiloxCounter(uint(i), 0u, uint(step), 0u);
    var rng = Rng::philox4x32_10(ctr, key);
    buffer[i] = Rng::gaussian_scaled(real_amp, imag_amp, rng.c0, rng.c1);
