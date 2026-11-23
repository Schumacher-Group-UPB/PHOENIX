# PHOENIX DSL kernel -- spectral_extend (compact field -> symmetry-extended FFT domain)
#
# Builds the periodic domain whose FFT diagonalises a wall: each non-periodic
# axis is extended by reflection, so the plain complex FFT of the extension is
# the DST-I (odd extension, zero walls) or the half-sample DCT (even extension,
# zero-flux walls) of the field. A periodic axis is copied unchanged.
#
#   mode 0, periodic   ext length n,         ext[e] = f[e]
#   mode 1, odd        ext length 2 (n + 1), ext[0] = ext[n + 1] = 0,
#                      ext[e] = f[e - 1] for 1 <= e <= n, ext[e] = -f[2 n + 1 - e] beyond
#   mode 2, even       ext length 2 n,       ext[e] = f[e] for e < n, f[2 n - 1 - e] beyond
#
# One thread per extended element. The two axes compose: the value is the
# source cell, negated when exactly one axis is on its odd mirror image and
# zero when either axis sits on a wall node. Linear skeleton, `i` is the flat
# extended index and `phx_domain` the extended element count.

-- Input --
in : complex64 | complex32 & matrix
ext_c : int32
n_c : int32
n_r : int32
mode_x : int32
mode_y : int32
-- Output --
out : complex64 | complex32 & matrix
-- Kernel --
    if (i >= phx_domain) return;
    const int ec = i % ext_c;
    const int er = i / ext_c;
    int sc = ec;
    int sr = er;
    bool wall = false;
    bool flip_c = false;
    bool flip_r = false;
    if (mode_x == 1)
    {
        if (ec == 0 || ec == n_c + 1) wall = true;
        else if (ec <= n_c) sc = ec - 1;
        else { sc = 2 * n_c + 1 - ec; flip_c = true; }
    }
    else if (mode_x == 2 && ec >= n_c) sc = 2 * n_c - 1 - ec;
    if (mode_y == 1)
    {
        if (er == 0 || er == n_r + 1) wall = true;
        else if (er <= n_r) sr = er - 1;
        else { sr = 2 * n_r + 1 - er; flip_r = true; }
    }
    else if (mode_y == 2 && er >= n_r) sr = 2 * n_r - 1 - er;
    var zero = in[0] - in[0];
    if (wall) { out[i] = zero; return; }
    if (flip_c != flip_r) { out[i] = zero - in[sr * n_c + sc]; return; }
    out[i] = in[sr * n_c + sc];
