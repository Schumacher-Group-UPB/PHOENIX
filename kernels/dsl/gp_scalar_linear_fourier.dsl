# PHOENIX DSL kernel -- gp_scalar_linear_fourier (SSFM linear half-step)
#
# Full-grid kernel: the skeleton is
# emitted with halo=0 / ch=0, so `row_stride` = N_c and `stage_stride` = N2,
# and the body derives the row/col indices from the linear padded index.
#
# Binds: in_wf_plus/minus -> fft_plus/minus (forward-transformed spectrum),
# out_wf_plus/minus -> wavefunction_plus/minus (spatial half-step result).

-- Input --
in_wf_plus : complex64 | complex32 & matrix
in_wf_minus : complex64 | complex32 & matrix
L_x : float64 | float32
L_y : float64 | float32
h_bar_s : float64 | float32
m_eff : float64 | float32
dt : float64 | float32
minus_i : complex64 | complex32
-- Output --
out_wf_plus : complex64 | complex32 & matrix
out_wf_minus : complex64 | complex32 & matrix
-- Kernel --
    var N_c = row_stride;
    var N2 = stage_stride;
    var N_r = stage_stride / row_stride;

    var r = i / N_c;
    var c = i % N_c;
    var row = float(r);
    var col = float(c);

    // Periodic length is N * dx (the grid spacing), not L_x/L_y.
    var k_x = 2.0 * 3.1415926535 * (col <= float(N_c / 2) ? col : -float(N_c) + col) / (float(N_c) * dx);
    var k_y = 2.0 * 3.1415926535 * (row <= float(N_r / 2) ? row : -float(N_r) + row) / (float(N_r) * dy);
    var linear = h_bar_s / 2.0 / m_eff * (k_x * k_x + k_y * k_y);

    var phase = cdiv_scalar(cmul_scalar(cmul_scalar(minus_i, linear), dt), 2.0);
    out_wf_plus[i] = cmul(cdiv_scalar(in_wf_plus[i], float(N2)), cexp(phase));
    #if PHOENIX_USE_TETM
    out_wf_minus[i] = cmul(cdiv_scalar(in_wf_minus[i], float(N2)), cexp(phase));
    #endif
