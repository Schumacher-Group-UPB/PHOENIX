# PHOENIX DSL kernel -- fft_shift (2-D quadrant swap of a real filter mask)
#
# Op-for-op mirror of `fft_shift_2D`: swaps the four quadrants of
# an N_c x N_r matrix so k = 0 lands in the center. Only the upper-left
# quadrant threads do work (each cell is touched exactly once). Full-grid
# kernel (geometry {N_c, N_r, 0, 0, N_c}); `row_stride` = N_c, `stage_stride`
# = N_c*N_r, so N_r = stage_stride / row_stride.

-- Input --
data : float64 | float32 | float16 & matrix
-- Output --
data : float64 | float32 | float16 & matrix
-- Kernel --
    var k = i / row_stride;
    var l = i % row_stride;
    var N_r = stage_stride / row_stride;
    if (k >= N_r / 2 || l >= row_stride / 2) return;

    var half_r = N_r / 2;
    var half_c = row_stride / 2;
    var tmp = data[k * row_stride + l];
    data[k * row_stride + l] = data[(k + half_r) * row_stride + l + half_c];
    data[(k + half_r) * row_stride + l + half_c] = tmp;

    tmp = data[k * row_stride + l + half_c];
    data[k * row_stride + l + half_c] = data[(k + half_r) * row_stride + l];
    data[(k + half_r) * row_stride + l] = tmp;
