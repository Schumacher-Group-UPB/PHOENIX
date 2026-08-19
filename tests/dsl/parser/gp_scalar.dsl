# PHOENIX DSL kernel -- scalar GPE RHS (non-tetm, no reservoir/pulse/pump/
# potential/stochastic). Math mirrors the validated subplan-12 spike body
# (tests/dsl/spike/gp_scalar.slang) op-for-op; `var` keeps the body
# precision-flexible (fp32 on an fp32 run, fp64 on an fp64 run).
#
# Scalar declaration order matters: the arguments vector indices follow it, and
# the harness fills arguments.float32[0..6] with the 7 physics constants in
# this exact order (matching the spike's params buffer).

-- Input --
in_wf : complex64 | complex32 & matrix
m_eff_scaled : float64 | float32
m2_over_dx2_p_dy2 : float64 | float32
one_over_dy2 : float64 | float32
one_over_dx2 : float64 | float32
one_over_h_bar_s : float64 | float32
g_c : float64 | float32
gamma_c : float64 | float32
-- Output --
out_wf : complex64 | complex32 & matrix
-- Kernel --
    var in_wf_val = in_wf[i];
    var in_wf_mi = cmi_conjugate(in_wf_val);
    var in_psi_norm = cabs2(in_wf_val);

    var hamilton = cmul_scalar(
        cadd(
            cadd(
                cmul_scalar(in_wf_val, m2_over_dx2_p_dy2),
                cmul_scalar(cadd(in_wf[i + row_stride], in_wf[i - row_stride]), one_over_dy2)),
            cmul_scalar(cadd(in_wf[i + 1], in_wf[i - 1]), one_over_dx2)),
        m_eff_scaled);

    var wf_plus = cmul_scalar(cmi_conjugate(hamilton), one_over_h_bar_s);
    wf_plus = cadd(wf_plus, cmul_scalar(in_wf_mi, one_over_h_bar_s * g_c * in_psi_norm));
    wf_plus = csub(wf_plus, cmul_scalar(in_wf_val, 0.5 * gamma_c));
    out_wf[i] = wf_plus;
