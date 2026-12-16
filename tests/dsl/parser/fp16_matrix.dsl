# PHOENIX DSL kernel -- fp16 matrix buffer smoke: a real buffer declared with a
# float16 option resolves to float16 under an fp16 ceiling, and the body's
# half arithmetic emits + NVRTC-compiles (compile + launch check only; mirrors
# a demoted pump/potential buffer coexisting with a float32 scalar).

-- Input --
pump : float64 | float32 | float16 & matrix
w : float32
-- Output --
out : float64 | float32 | float16 & matrix
-- Kernel --
    out[i] = half(pump[i] * w);
