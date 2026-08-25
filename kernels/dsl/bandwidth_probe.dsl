# PHOENIX DSL kernel -- bandwidth_probe (STREAM-style copy)
#
# Not physics: this is the measuring stick for the roofline. One element read,
# one element written, no arithmetic -- so the time it takes over a buffer far
# larger than L2 IS the device's achievable memory bandwidth.
#
# Measured rather than computed because the spec figure (2 x memory clock x bus
# width) is unreachable in practice, and because Vulkan exposes no portable way
# to ask for it at all. A number every backend can produce the same way is worth
# more than a number only one backend has.

-- Input --
in : complex64 | complex32 & matrix
-- Output --
out : complex64 | complex32 & matrix
-- Kernel --
    out[i] = in[i];
