# PHOENIX DSL kernel -- gather_region (full grid -> compact region/point/line)
#
# One thread per requested output element: maps the compact linear index to a
# global source coordinate through a baked region origin + stride, then reads
# the full-grid staging buffer. A point is out_w=1/out_h=1, a line is one row or
# column, a window is a bounding box with optional decimation. `$T` is the
# element family; the source and destination share it.
#
# Linear skeleton geometry {out_count, 1, 0, 0, out_count}: `i` is the flat
# thread index and `phx_domain` its count.

-- Input --
data : $T & matrix
out_w : int32
full_w : int32
x0 : int32
y0 : int32
sx : int32
sy : int32
-- Output --
out : $T & matrix
-- Kernel --
    if (i >= phx_domain) return;
    const int ox = i % out_w;
    const int oy = i / out_w;
    const int gx = x0 + ox * sx;
    const int gy = y0 + oy * sy;
    out[i] = data[gy * full_w + gx];
