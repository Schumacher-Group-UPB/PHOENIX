// spectral.slang — PHOENIX DSL spectral (k-space) helpers.
//
// Free functions a system's `-- Kernel SSFM Linear --` body uses to build the
// spectral symbol of a linear operator. They are pure index arithmetic: the
// wave numbers of a FULL-GRID (halo 0) kernel whose flat index is
// `i = row_stride * r + c`.
//
//   k = 2*pi*n / (N*dx)     (periodic length N*dx, NOT L_x/L_y)
//   n = c <= N/2 ? c : c - N
//
// The constant literal is the one the GP SSFM bodies have always used, so a
// body migrated to these helpers keeps its k grid.
//
// Usage (inside `-- Kernel SSFM Linear --`):
//
//   var k_x = ssfm_kx(i, row_stride, dx);
//   var k_y = ssfm_ky(i, row_stride, stage_stride, dy);
//
// `row_stride` is the padded row width (== N_c for the SSFM kernels) and
// `stage_stride` the padded area (== N_c * N_r). Passing the prologue values
// therefore needs no `N_c` / `N_r` body access.
//
// A linear operator that mixes components (e.g. the TE/TM cross-Hamiltonian
// `(d2/dx2 - d2/dy2) - 2i d2/dxdy`, whose symbol is
// `-(k_x*k_x - k_y*k_y) + 2i*k_x*k_y`) is built from these wave numbers in the
// LINEAR block and applied as an exact matrix exponential there; the SSFM
// nonlinear block is the space-diagonal part only.

T ssfm_kx<T>(int idx, int row_stride, T dx) where T : IFloat
{
    const int c = idx % row_stride;
    const T cc = T(c);
    const T n = T(row_stride);
    return T(2.0) * T(3.1415926535) * (cc <= T(row_stride / 2) ? cc : -n + cc) / (n * dx);
}

T ssfm_ky<T>(int idx, int row_stride, int stage_stride, T dy) where T : IFloat
{
    const int rows = stage_stride / row_stride;
    const int r = idx / row_stride;
    const T rr = T(r);
    const T n = T(rows);
    return T(2.0) * T(3.1415926535) * (rr <= T(rows / 2) ? rr : -n + rr) / (n * dy);
}
