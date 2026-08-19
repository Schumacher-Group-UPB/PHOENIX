# PHOENIX DSL kernel -- gp_scalar_independent (SSFM pulse + stochastic + swap)
#
# Op-for-op mirror of `gp_scalar_independent` in
# include/kernel/kernel_gp_compute.cuh. Full-grid kernel (halo=0 / ch=0 baked).
#
# Binds (resolver decides by mode):
#   in_wf_plus/minus        -> wavefunction_plus/minus (spatial result so far)
#   in_rv_plus/minus        -> scalar: buffer_reservoir (advanced by nonlinear),
#                              tetm:   reservoir_plus/minus (current reservoir)
#   out_wf_plus/minus       -> wavefunction_plus/minus (result)
#   out_rv_plus/minus       -> reservoir_plus/minus (swap target, scalar only)

-- Input --
in_wf_plus : complex64 | complex32 & matrix
in_wf_minus : complex64 | complex32 & matrix
in_rv_plus : complex64 | complex32 & matrix
in_rv_minus : complex64 | complex32 & matrix
pulse_plus : complex64 | complex32 & matrix
pulse_minus : complex64 | complex32 & matrix
pulse_amp : complex64 | complex32 & matrix
random_number : complex64 | complex32 & matrix
dt : float64 | float32
one_over_h_bar_s : float64 | float32
minus_i_over_h_bar_s : complex64 | complex32
g_c : float64 | float32
R : float64 | float32
gamma_c : float64 | float32
dV : float64 | float32
stochastic_amplitude : float64 | float32
n_pulses : int32
-- Output --
out_wf_plus : complex64 | complex32 & matrix
out_wf_minus : complex64 | complex32 & matrix
out_rv_plus : complex64 | complex32 & matrix
out_rv_minus : complex64 | complex32 & matrix
-- Kernel --
#if PHOENIX_USE_TETM
    var result = csub(in_wf_plus[i], in_wf_plus[i]);
    for (int k = 0; k < n_pulses; ++k) {
        var pulse = pulse_plus[i + k * stage_stride];
        result = cadd(result, cmul(cmul(cmul_scalar(minus_i_over_h_bar_s, dt), pulse), pulse_amp[k]));
    }
    if (stochastic_amplitude > 0.0) {
        var in_rv = csub(in_wf_plus[i], in_wf_plus[i]);
        #if PHOENIX_USE_RESERVOIR
            in_rv = in_rv_plus[i];
        #endif
        var dw = cmul(random_number[i], csqrt(cdiv_scalar(cadd_real(cmul_scalar(in_rv, R), gamma_c), 4.0 * dV)));
        result = cadd(result, dw);
    }
    out_wf_plus[i] = cadd(in_wf_plus[i], result);

    // MARK: Minus
    result = csub(in_wf_minus[i], in_wf_minus[i]);
    for (int k = 0; k < n_pulses; ++k) {
        var pulse = pulse_minus[i + k * stage_stride];
        result = cadd(result, cmul(cmul(cmul_scalar(minus_i_over_h_bar_s, dt), pulse), pulse_amp[k]));
    }
    if (stochastic_amplitude > 0.0) {
        var in_rv = csub(in_wf_minus[i], in_wf_minus[i]);
        #if PHOENIX_USE_RESERVOIR
            in_rv = in_rv_minus[i];
        #endif
        var dw = cmul(random_number[i], csqrt(cdiv_scalar(cadd_real(cmul_scalar(in_rv, R), gamma_c), 4.0 * dV)));
        result = cadd(result, dw);
    }
    out_wf_minus[i] = cadd(in_wf_minus[i], result);
#else
    var result = csub(in_wf_plus[i], in_wf_plus[i]);
    for (int k = 0; k < n_pulses; ++k) {
        var pulse = pulse_plus[i + k * stage_stride];
        result = cadd(result, cmul(cmul_scalar(cmul_scalar(pulse, one_over_h_bar_s), dt), pulse_amp[k]));
    }
    if (stochastic_amplitude > 0.0) {
        var in_rv = csub(in_wf_plus[i], in_wf_plus[i]);
        #if PHOENIX_USE_RESERVOIR
            in_rv = out_rv_plus[i];
        #endif
        var dw = cmul(random_number[i], csqrt(cdiv_scalar(cadd_real(cmul_scalar(in_rv, R), gamma_c), 4.0 * dV)));
        result = cadd(result, dw);
    }
    out_wf_plus[i] = cadd(in_wf_plus[i], result);
    // Swap the reservoirs
    #if PHOENIX_USE_RESERVOIR
        out_rv_plus[i] = in_rv_plus[i];
    #endif
#endif
