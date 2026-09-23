// gp_scalar.slang — scalar GPE RHS for the NVRTC spike.
//
// ONE source of truth for the kernel body; the spike's three JIT variants
// differ ONLY through preprocessor defines passed to slangc (textual bake
// mechanism — the values are substituted into the source before compile):
//
//   vector_loads  SPIKE_M_EFF_SCALED=params[0]  ...  (physics from a device
//                                                    buffer, vector-loads)
//                 SPIKE_N_C=geom_N_c            ...  (geometry from uniform
//                                                    kernel params)
//   aot_style     SPIKE_M_EFF_SCALED=m_eff_scaled_param ... (physics as
//                                                    by-value kernel params)
//                 SPIKE_N_C=geom_N_c            ...
//   baked         SPIKE_M_EFF_SCALED=1.0f       ...  (physics as immediates)
//                 SPIKE_N_C=256                 ...  (geometry as immediates)
//
// The arithmetic mirrors the AOT scalar branch of `gp_scalar` in
// include/kernel/kernel_gp_compute.cuh (non-tetm, no reservoir/pulse/pump/
// potential/stochastic) using the prelude's thrust-exact op order, so the
// variants agree to ~1 ulp (informal correctness).
//
// All parameters (buffers + scalars) stay in the signature for every variant;
// unused ones are passed dummy values by the harness (kernel params are part
// of the emitted CUDA signature regardless of use).
//
// The complex prelude (include/dsl/prelude/complex.slang) is NOT #included
// here — slangc compiles this file together with the prelude as one TU (the
// standard harness pattern), so including it would double-declare everything.

// ---- Geometry: thread id -> padded-subgrid index (GENERATE_SUBGRID_INDEX) ----
// The defines supply N_c, N_r, halo, ch (current halo) and the padded
// subgrid_row_offset. For the spike: single subgrid, halo=1, K1 stage -> ch=0.

[shader("compute")]
[numthreads(256, 1, 1)]
void spike_gp_scalar(
    StructuredBuffer<complex<float>> in_wf,
    RWStructuredBuffer<complex<float>> out_wf,
    StructuredBuffer<float> params,
    uniform int geom_N_c, uniform int geom_N_r, uniform int geom_halo, uniform int geom_ch, uniform int geom_row_offset,
    uniform float m_eff_scaled_param, uniform float m2_over_dx2_p_dy2_param, uniform float one_over_dy2_param,
    uniform float one_over_dx2_param, uniform float one_over_h_bar_s_param, uniform float g_c_param, uniform float gamma_c_param,
    uint3 tid : SV_DispatchThreadID)
{
    int N_c = SPIKE_N_C;
    int N_r = SPIKE_N_R;
    int halo = SPIKE_HALO;
    int ch = SPIKE_CH;
    int row_offset = SPIKE_ROW_OFFSET;

    int tidx = int(tid.x);
    int domain = (N_c + 2 * ch) * (N_r + 2 * ch);
    if (tidx >= domain) return;
    int r = tidx / (N_c + 2 * ch);
    int c = tidx % (N_c + 2 * ch);
    int i = row_offset * (r + halo - ch) + (halo - ch) + c;

    float m_eff_scaled = SPIKE_M_EFF_SCALED;
    float m2_over_dx2_p_dy2 = SPIKE_M2_OVER_DX2_P_DY2;
    float one_over_dy2 = SPIKE_ONE_OVER_DY2;
    float one_over_dx2 = SPIKE_ONE_OVER_DX2;
    float one_over_h_bar_s = SPIKE_ONE_OVER_H_BAR_S;
    float g_c = SPIKE_G_C;
    float gamma_c = SPIKE_GAMMA_C;

    complex<float> in_wf_val = in_wf[i];
    complex<float> in_wf_mi = cmi_conjugate(in_wf_val);
    float in_psi_norm = cabs2(in_wf_val);

    // wf_plus = m_eff_scaled * ( m2_over_dx2_p_dy2 * in_wf
    //            + (in_wf[i+row] + in_wf[i-row]) * one_over_dy2
    //            + (in_wf[i+1]   + in_wf[i-1])   * one_over_dx2 );
    complex<float> hamilton = cmul_scalar(
        cadd(
            cadd(
                cmul_scalar(in_wf_val, m2_over_dx2_p_dy2),
                cmul_scalar(cadd(in_wf[i + row_offset], in_wf[i - row_offset]), one_over_dy2)),
            cmul_scalar(cadd(in_wf[i + 1], in_wf[i - 1]), one_over_dx2)),
        m_eff_scaled);

    // wf_plus = mi_conjugate(wf_plus) * one_over_h_bar_s;
    complex<float> wf_plus = cmul_scalar(cmi_conjugate(hamilton), one_over_h_bar_s);

    // wf_plus += one_over_h_bar_s * g_c * in_psi_norm * in_wf_mi;
    wf_plus = cadd(wf_plus, cmul_scalar(in_wf_mi, one_over_h_bar_s * g_c * in_psi_norm));

    // wf_plus -= 0.5 * gamma_c * in_wf;
    wf_plus = csub(wf_plus, cmul_scalar(in_wf_val, 0.5f * gamma_c));

    out_wf[i] = wf_plus;
}
