# PHOENIX DSL kernel -- rng_uniform (Philox uniform noise fill)
#
# Op-for-op mirror of `philox_fill_uniform` (subplan 06, D-15): each channel is
# uniform in [-amp, +amp] from the counter (element, step) under key (seed).
# Same launch shape and stream discipline as rng_gaussian.dsl.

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
    buffer[i] = Rng::uniform_scaled(real_amp, imag_amp, rng.c0, rng.c1);
