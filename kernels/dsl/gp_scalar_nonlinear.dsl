# PHOENIX DSL kernel -- gp_scalar_nonlinear (SSFM nonlinear full-step)
#
# Op-for-op mirror of `gp_scalar_nonlinear` in
# include/kernel/kernel_gp_compute.cuh. Full-grid kernel (halo=0 / ch=0 baked).
# Binds: in_wf_plus/minus -> fft buffers (spectrum), in_rv_plus/minus ->
# reservoir_plus/minus (current reservoir), out_wf_plus/minus ->
# wavefunction_plus/minus (spatial result), out_rv_plus/minus ->
# buffer_reservoir_plus/minus (advanced reservoir, read by the independent step).

-- Input --
in_wf_plus : complex64 | complex32 & matrix
in_wf_minus : complex64 | complex32 & matrix
in_rv_plus : complex64 | complex32 & matrix
in_rv_minus : complex64 | complex32 & matrix
potential_plus : float64 | float32 | float16 & matrix
potential_minus : float64 | float32 | float16 & matrix
potential_amp : complex64 | complex32 & matrix
pump_plus : float64 | float32 | float16 & matrix
pump_minus : float64 | float32 | float16 & matrix
pump_amp : complex64 | complex32 & matrix
random_number : complex64 | complex32 & matrix
dt : float64 | float32
one_over_h_bar_s : float64 | float32
g_c : float64 | float32
h_bar_s : float64 | float32
gamma_c : float64 | float32
g_r : float64 | float32
R : float64 | float32
g_pm : float64 | float32
gamma_r : float64 | float32
dV : float64 | float32
stochastic_amplitude : float64 | float32
imag_unit : complex64 | complex32
minus_i_over_h_bar_s : complex64 | complex32
n_potentials : int32
n_pumps : int32
-- Output --
out_wf_plus : complex64 | complex32 & matrix
out_wf_minus : complex64 | complex32 & matrix
out_rv_plus : complex64 | complex32 & matrix
out_rv_minus : complex64 | complex32 & matrix
-- Kernel --
#if PHOENIX_USE_TETM
    var p_wf = in_wf_plus[i];
    var m_wf = in_wf_minus[i];
    var np = cabs2(p_wf);
    var nm = cabs2(m_wf);

    var p_rv = csub(p_wf, p_wf);
    var m_rv = csub(m_wf, m_wf);
    #if PHOENIX_USE_RESERVOIR
        p_rv = in_rv_plus[i];
        m_rv = in_rv_minus[i];
    #endif

    // MARK: Wavefunction Plus
    var result = cmake(g_c * np, -h_bar_s * 0.5 * gamma_c);
    for (int k = 0; k < n_potentials; ++k) {
        var potential = potential_plus[i + k * stage_stride] * potential_amp[k];
        result = cadd(result, potential);
    }
    result = cadd(result, cmul_scalar(p_rv, g_r));
    result = cadd(result, cmul(cmul_scalar(cmul_scalar(cmul_scalar(imag_unit, h_bar_s), 0.5), R), p_rv));
    var cross = cmake(g_pm * nm, 0.0 * gamma_c);
    if (stochastic_amplitude > 0.0) {
        result = csub_real(result, g_c / dV);
    }
    out_wf_plus[i] = cmul(p_wf, cexp(cmul_scalar(cmul(minus_i_over_h_bar_s, cadd(result, cross)), dt)));

    // MARK: Reservoir Plus
    #if PHOENIX_USE_RESERVOIR
        result = cneg(cmul_scalar(p_rv, gamma_r));
        result = csub(result, cmul_scalar(p_rv, R * np));
        for (int k = 0; k < n_pumps; ++k) {
            var gauss = pump_amp[k];
            result = cadd(result, cmul_scalar(gauss, pump_plus[i + k * stage_stride]));
        }
        if (stochastic_amplitude > 0.0)
            result = cadd(result, cdiv_scalar(cmul_scalar(p_rv, R), dV));
        out_rv_plus[i] = cadd(p_rv, cmul_scalar(result, dt));
    #endif

    // MARK: Wavefunction Minus
    result = cmake(g_c * nm, -h_bar_s * 0.5 * gamma_c);
    for (int k = 0; k < n_potentials; ++k) {
        var potential = potential_minus[i + k * stage_stride] * potential_amp[k];
        result = cadd(result, potential);
    }
    result = cadd(result, cmul_scalar(m_rv, g_r));
    result = cadd(result, cmul(cmul_scalar(cmul_scalar(cmul_scalar(imag_unit, h_bar_s), 0.5), R), m_rv));
    cross = cmake(g_pm * np, 0.0 * gamma_c);
    if (stochastic_amplitude > 0.0) {
        result = csub_real(result, g_c / dV);
    }
    out_wf_minus[i] = cmul(m_wf, cexp(cmul_scalar(cmul(minus_i_over_h_bar_s, cadd(result, cross)), dt)));

    // MARK: Reservoir Minus
    #if PHOENIX_USE_RESERVOIR
        result = cneg(cmul_scalar(m_rv, gamma_r));
        result = csub(result, cmul_scalar(m_rv, R * nm));
        for (int k = 0; k < n_pumps; ++k) {
            var gauss = pump_amp[k];
            result = cadd(result, cmul_scalar(gauss, pump_minus[i + k * stage_stride]));
        }
        if (stochastic_amplitude > 0.0)
            result = cadd(result, cdiv_scalar(cmul_scalar(m_rv, R), dV));
        out_rv_minus[i] = cadd(m_rv, cmul_scalar(result, dt));
    #endif
#else
    var in_wf = in_wf_plus[i];
    var in_psi_norm = cabs2(in_wf);
    var in_rv = csub(in_wf, in_wf);
    #if PHOENIX_USE_RESERVOIR
        in_rv = in_rv_plus[i];
    #endif

    // MARK: Wavefunction
    var result = cmake(g_c * in_psi_norm, -h_bar_s * 0.5 * gamma_c);
    for (int k = 0; k < n_potentials; ++k) {
        var potential = potential_plus[i + k * stage_stride] * potential_amp[k];
        result = cadd(result, potential);
    }
    result = cadd(result, cmul_scalar(in_rv, g_r));
    result = cadd(result, cmul(cmul_scalar(cmul_scalar(cmul_scalar(imag_unit, h_bar_s), 0.5), R), in_rv));
    if (stochastic_amplitude > 0.0) {
        result = csub_real(result, g_c / dV);
    }
    result = cmi_conjugate(result);
    out_wf_plus[i] = cmul(in_wf, cexp(cmul_scalar(cmul_scalar(result, one_over_h_bar_s), dt)));

    // MARK: Reservoir
    #if PHOENIX_USE_RESERVOIR
        result = cneg(cmul_scalar(in_rv, gamma_r));
        result = csub(result, cmul_scalar(in_rv, R * in_psi_norm));
        for (int k = 0; k < n_pumps; ++k) {
            var gauss = pump_amp[k];
            result = cadd(result, cmul_scalar(gauss, pump_plus[i + k * stage_stride]));
        }
        if (stochastic_amplitude > 0.0)
            result = cadd(result, cdiv_scalar(cmul_scalar(in_rv, R), dV));
        out_rv_plus[i] = cadd(in_rv, cmul_scalar(result, dt));
    #endif
#endif
