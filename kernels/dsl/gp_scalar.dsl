# PHOENIX DSL kernel -- gp_scalar (RK physics RHS), full feature set
#
# Mirror of the AOT scalar + TE/TM branches in the retired
# include/kernel/kernel_gp_compute.cuh (`gp_scalar`), using the thrust-exact
# prelude ops. The TE/TM cross operator is a deliberate correction versus the
# AOT: hamilton_cross_plus builds J+ = delta_LT (del_x - i del_y)^2 acting on
# in_wf_minus (and hamilton_cross_minus J- = delta_LT (del_x + i del_y)^2 on
# in_wf_plus), matching the documented spin-orbit model; the AOT had the mixed
# derivative sign flipped. Feature selection is compile-time baked: the body is
# gated by #if PHOENIX_USE_* defines that the skeleton emits from
# EmitConfig.flag_defines, so the runtime 6-boolean dispatch becomes baked
# booleans at codegen.
#
# Scalar ABI (vector-loads): every unbaked scalar reads
# `arguments.<type>[index]` in the order below. `w` (RK stage abscissa) is a
# declared scalar that the caller bakes per stage; the temporal-envelope
# amplitudes (pump_amp/pump_amp_next/...) are small complex buffers bound to the
# solver's dev_*_oscillation vectors (count = groups).
#
# Matrix names bind to the solver's per-subgrid pointers at launch time:
#   in_wf_plus/minus   - current or buffer wavefunction (KInput selection)
#   in_rv_plus/minus   - current or buffer reservoir (KInput selection)
#   out_wf_plus/minus  - k_wavefunction_plus/minus slot (Index-1)
#   out_rv_plus/minus  - k_reservoir_plus/minus slot (Index-1)
#   pump/pulse/potential_* - stacked envelope snapshot buffers
#   *_amp / *_amp_next - temporal-envelope amplitude vectors
#   random_number      - per-step stochastic noise buffer

-- Input --
in_wf_plus : complex64 | complex32 & matrix
in_wf_minus : complex64 | complex32 & matrix
in_rv_plus : complex64 | complex32 & matrix
in_rv_minus : complex64 | complex32 & matrix
pump_plus : float64 | float32 | float16 & matrix
pump_minus : float64 | float32 | float16 & matrix
pulse_plus : complex64 | complex32 & matrix
pulse_minus : complex64 | complex32 & matrix
potential_plus : float64 | float32 | float16 & matrix
potential_minus : float64 | float32 | float16 & matrix
pump_amp : complex64 | complex32 & matrix
pump_amp_next : complex64 | complex32 & matrix
pulse_amp : complex64 | complex32 & matrix
pulse_amp_next : complex64 | complex32 & matrix
potential_amp : complex64 | complex32 & matrix
potential_amp_next : complex64 | complex32 & matrix
random_number : complex64 | complex32 & matrix
m_eff_scaled : float64 | float32
m2_over_dx2_p_dy2 : float64 | float32
one_over_dy2 : float64 | float32
one_over_dx2 : float64 | float32
one_over_h_bar_s : float64 | float32
g_c : float64 | float32
gamma_c : float64 | float32
g_r : float64 | float32
R : float64 | float32
gamma_r : float64 | float32
g_pm : float64 | float32
delta_LT : float64 | float32
dx : float64 | float32
dy : float64 | float32
dV : float64 | float32
stochastic_amplitude : float64 | float32
half_i : complex64 | complex32
w : float64 | float32
n_pumps : int32
n_pulses : int32
n_potentials : int32
-- Output --
out_wf_plus : complex64 | complex32 & matrix
out_wf_minus : complex64 | complex32 & matrix
out_rv_plus : complex64 | complex32 & matrix
out_rv_minus : complex64 | complex32 & matrix
-- Kernel --
#if PHOENIX_USE_TETM
    var p_wf = in_wf_plus[i];
    var m_wf = in_wf_minus[i];
    var p_wf_mi = cmi_conjugate(p_wf);
    var m_wf_mi = cmi_conjugate(m_wf);
    var np = cabs2(p_wf);
    var nm = cabs2(m_wf);

    var horizontal_plus = cmul_scalar(cadd(in_wf_plus[i + 1], in_wf_plus[i - 1]), one_over_dx2);
    var vertical_plus = cmul_scalar(cadd(in_wf_plus[i + row_stride], in_wf_plus[i - row_stride]), one_over_dy2);
    var horizontal_minus = cmul_scalar(cadd(in_wf_minus[i + 1], in_wf_minus[i - 1]), one_over_dx2);
    var vertical_minus = cmul_scalar(cadd(in_wf_minus[i + row_stride], in_wf_minus[i - row_stride]), one_over_dy2);
    var cross_scale = cdiv_scalar(cdiv_scalar(half_i, dx), dy);
    var hamilton_cross_plus = csub(
        csub(horizontal_minus, vertical_minus),
        cmul(cross_scale, csub(csub(cadd(in_wf_minus[i + row_stride + 1], in_wf_minus[i - row_stride - 1]), in_wf_minus[i + row_stride - 1]), in_wf_minus[i - row_stride + 1])));
    var hamilton_cross_minus = cadd(
        csub(horizontal_plus, vertical_plus),
        cmul(cross_scale, csub(csub(cadd(in_wf_plus[i + row_stride + 1], in_wf_plus[i - row_stride - 1]), in_wf_plus[i + row_stride - 1]), in_wf_plus[i - row_stride + 1])));
    var hamilton_regular_plus = cadd(cadd(cmul_scalar(p_wf, m2_over_dx2_p_dy2), horizontal_plus), vertical_plus);
    var hamilton_regular_minus = cadd(cadd(cmul_scalar(m_wf, m2_over_dx2_p_dy2), horizontal_minus), vertical_minus);

    // Reservoir locals: only needed when the reservoir feature is compiled in.
    // With the feature off the reservoir buffer may not even be allocated, so
    // the terms below are removed entirely rather than evaluated against an
    // exact-zero stand-in (0*x == 0 for finite x, so the result is unchanged).
    #if PHOENIX_USE_RESERVOIR
        var p_rv = in_rv_plus[i];
        var m_rv = in_rv_minus[i];
    #endif

    hamilton_regular_plus = cmi_conjugate(hamilton_regular_plus);
    hamilton_regular_minus = cmi_conjugate(hamilton_regular_minus);
    hamilton_cross_plus = cmi_conjugate(hamilton_cross_plus);
    hamilton_cross_minus = cmi_conjugate(hamilton_cross_minus);

    // MARK: Wavefunction Plus
    var result = cmul_scalar(hamilton_regular_plus, one_over_h_bar_s * m_eff_scaled);
    #if PHOENIX_USE_POTENTIAL
        [unroll]
        for (int k = 0; k < n_potentials; ++k) {
            var potential = potential_plus[i + k * stage_stride] * (potential_amp[k] * (1.0 - w) + w * potential_amp_next[k]);
            result = cadd(result, cmul(cmul_scalar(potential, one_over_h_bar_s), p_wf_mi));
        }
    #endif
    result = cadd(result, cmul_scalar(p_wf_mi, one_over_h_bar_s * g_c * np));
    #if PHOENIX_USE_RESERVOIR
        result = cadd(result, cmul(cmul_scalar(p_rv, one_over_h_bar_s * g_r), p_wf_mi));
        result = cadd(result, cmul(cmul_scalar(p_rv, 0.5 * R), p_wf));
    #endif
    result = csub(result, cmul_scalar(p_wf, 0.5 * gamma_c));
    result = cadd(result, cmul_scalar(p_wf_mi, one_over_h_bar_s * g_pm * nm));
    result = cadd(result, cmul_scalar(hamilton_cross_plus, one_over_h_bar_s * delta_LT));
    #if PHOENIX_USE_PULSE
        [unroll]
        for (int k = 0; k < n_pulses; ++k) {
            var gauss = pulse_amp[k] * (1.0 - w) + w * pulse_amp_next[k];
            result = cadd(result, cmul(cmul_scalar(pulse_plus[i + k * stage_stride], one_over_h_bar_s), gauss));
        }
    #endif
    #if PHOENIX_USE_STOCHASTIC
        result = csub(result, cdiv_scalar(cmul_scalar(p_wf_mi, one_over_h_bar_s * g_c), dV));
    #endif
    out_wf_plus[i] = result;

    // MARK: Reservoir Plus
    #if PHOENIX_USE_RESERVOIR
        result = cmul_scalar(p_rv, -(gamma_r + R * np));
        #if PHOENIX_USE_PUMP
            [unroll]
            for (int k = 0; k < n_pumps; ++k) {
                var gauss = pump_amp[k] * (1.0 - w) + w * pump_amp_next[k];
                result = cadd(result, cmul_scalar(gauss, pump_plus[i + k * stage_stride]));
            }
        #endif
        #if PHOENIX_USE_STOCHASTIC
            result = cadd(result, cdiv_scalar(cmul_scalar(p_rv, R), dV));
        #endif
        out_rv_plus[i] = result;
    #endif

    // MARK: Wavefunction Minus
    result = cmul_scalar(hamilton_regular_minus, one_over_h_bar_s * m_eff_scaled);
    #if PHOENIX_USE_POTENTIAL
        [unroll]
        for (int k = 0; k < n_potentials; ++k) {
            var potential = potential_minus[i + k * stage_stride] * (potential_amp[k] * (1.0 - w) + w * potential_amp_next[k]);
            result = cadd(result, cmul(cmul_scalar(potential, one_over_h_bar_s), m_wf_mi));
        }
    #endif
    result = cadd(result, cmul_scalar(m_wf_mi, one_over_h_bar_s * g_c * nm));
    #if PHOENIX_USE_RESERVOIR
        result = cadd(result, cmul(cmul_scalar(m_rv, one_over_h_bar_s * g_r), m_wf_mi));
        result = cadd(result, cmul(cmul_scalar(m_rv, 0.5 * R), m_wf));
    #endif
    result = csub(result, cmul_scalar(m_wf, 0.5 * gamma_c));
    result = cadd(result, cmul_scalar(m_wf_mi, one_over_h_bar_s * g_pm * np));
    result = cadd(result, cmul_scalar(hamilton_cross_minus, one_over_h_bar_s * delta_LT));
    #if PHOENIX_USE_PULSE
        [unroll]
        for (int k = 0; k < n_pulses; ++k) {
            var gauss = pulse_amp[k] * (1.0 - w) + w * pulse_amp_next[k];
            result = cadd(result, cmul(cmul_scalar(pulse_minus[i + k * stage_stride], one_over_h_bar_s), gauss));
        }
    #endif
    #if PHOENIX_USE_STOCHASTIC
        result = csub(result, cdiv_scalar(cmul_scalar(m_wf_mi, one_over_h_bar_s * g_c), dV));
    #endif
    out_wf_minus[i] = result;

    // MARK: Reservoir Minus
    #if PHOENIX_USE_RESERVOIR
        result = cmul_scalar(m_rv, -(gamma_r + R * nm));
        #if PHOENIX_USE_PUMP
            [unroll]
            for (int k = 0; k < n_pumps; ++k) {
                var gauss = pump_amp[k] * (1.0 - w) + w * pump_amp_next[k];
                result = cadd(result, cmul_scalar(gauss, pump_minus[i + k * stage_stride]));
            }
        #endif
        #if PHOENIX_USE_STOCHASTIC
            result = cadd(result, cdiv_scalar(cmul_scalar(m_rv, R), dV));
        #endif
        out_rv_minus[i] = result;
    #endif
#else
    var wf = in_wf_plus[i];
    var wf_mi = cmi_conjugate(wf);
    var norm = cabs2(wf);

    var hamilton = cmul_scalar(
        cadd(
            cadd(
                cmul_scalar(wf, m2_over_dx2_p_dy2),
                cmul_scalar(cadd(in_wf_plus[i + row_stride], in_wf_plus[i - row_stride]), one_over_dy2)),
            cmul_scalar(cadd(in_wf_plus[i + 1], in_wf_plus[i - 1]), one_over_dx2)),
        m_eff_scaled);

    var wf_plus = cmul_scalar(cmi_conjugate(hamilton), one_over_h_bar_s);
    wf_plus = cadd(wf_plus, cmul_scalar(wf_mi, one_over_h_bar_s * g_c * norm));
    wf_plus = csub(wf_plus, cmul_scalar(wf, 0.5 * gamma_c));

    #if PHOENIX_USE_RESERVOIR
        var rv = in_rv_plus[i];
        wf_plus = cadd(wf_plus, cmul(cmul_scalar(rv, one_over_h_bar_s * g_r), wf_mi));
        wf_plus = cadd(wf_plus, cmul(cmul_scalar(rv, 0.5 * R), wf));
        var rv_plus = cmul_scalar(rv, -(gamma_r + R * norm));
        #if PHOENIX_USE_PUMP
            [unroll]
            for (int k = 0; k < n_pumps; ++k) {
                var gauss = pump_amp[k] * (1.0 - w) + w * pump_amp_next[k];
                rv_plus = cadd(rv_plus, cmul_scalar(gauss, pump_plus[i + k * stage_stride]));
            }
        #endif
        #if PHOENIX_USE_STOCHASTIC
            rv_plus = cadd(rv_plus, cdiv_scalar(cmul_scalar(rv, R), dV));
        #endif
        out_rv_plus[i] = rv_plus;
    #endif

    #if PHOENIX_USE_POTENTIAL
        [unroll]
        for (int k = 0; k < n_potentials; ++k) {
            var potential = potential_plus[i + k * stage_stride] * (potential_amp[k] * (1.0 - w) + w * potential_amp_next[k]);
            wf_plus = cadd(wf_plus, cmul(cmul_scalar(potential, one_over_h_bar_s), wf_mi));
        }
    #endif

    #if PHOENIX_USE_PULSE
        [unroll]
        for (int k = 0; k < n_pulses; ++k) {
            var gauss = pulse_amp[k] * (1.0 - w) + w * pulse_amp_next[k];
            wf_plus = cadd(wf_plus, cmul(cmul_scalar(pulse_plus[i + k * stage_stride], one_over_h_bar_s), gauss));
        }
    #endif

    #if PHOENIX_USE_STOCHASTIC
        wf_plus = csub(wf_plus, cdiv_scalar(cmul_scalar(wf_mi, one_over_h_bar_s * g_c), dV));
    #endif

    out_wf_plus[i] = wf_plus;
#endif
