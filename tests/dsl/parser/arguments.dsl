# PHOENIX DSL kernel -- DeviceArguments round-trip (subplan 14).
#
# Three unbaked scalar params read via the Arguments ABI (D-28 vector-loads).
# The body references the declared names; the parser rewrites them:
#   fp32 ceiling: a -> arguments.float32[0], b -> arguments.float32[1]
#   fp64 ceiling: a -> arguments.float64[0], b -> arguments.float32[0]
#   scale        -> arguments.int32[0] (both)
# out_wf[i] = in_wf[i] + (a + b + scale)  (real part added to the complex input).

-- Input --
in_wf : complex32 & matrix
a : float64 | float32
b : float32
scale : int32
-- Output --
out_wf : complex32 & matrix
-- Kernel --
    var s = float(a) + b + float(scale);
    out_wf[i] = cadd_real(in_wf[i], s);
