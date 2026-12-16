# PHOENIX DSL kernel -- datatype smoke: int64 + float16 scalar params through
# the Arguments ABI (compile + launch check only; proves StructuredBuffer<int64_t>
# and StructuredBuffer<half> emit and NVRTC-compile on the CUDA target).

-- Input --
a : int64
b : float16
-- Output --
out : float32 & matrix
-- Kernel --
    out[i] = float(arguments.int64[0]) + float(arguments.float16[0]);
