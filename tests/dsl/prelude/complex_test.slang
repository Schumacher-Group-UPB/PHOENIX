// complex_test.slang — accuracy + perf harness kernels for the DSL complex
// prelude (B234 subplan 11). One compute entry point per op per precision,
// reading/writing complex values through StructuredBuffer/RWStructuredBuffer
// (lowered to typed pointers by the CUDA target; entry names are stable
// extern "C" call points for complex_test_main.cu).
//
// Compiled by slangc together with include/dsl/prelude/complex.slang (one
// translation unit), once to CUDA C++ (nvcc-compiled into the harness) and
// once to SPIR-V (build-time compile check).

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_add_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<complex<float>> b,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    complex<float> cb = b[tid.x];
    out[tid.x] = cadd(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_add_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<complex<double>> b,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    complex<double> cb = b[tid.x];
    out[tid.x] = cadd(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_sub_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<complex<float>> b,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    complex<float> cb = b[tid.x];
    out[tid.x] = csub(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_sub_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<complex<double>> b,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    complex<double> cb = b[tid.x];
    out[tid.x] = csub(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_mul_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<complex<float>> b,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    complex<float> cb = b[tid.x];
    out[tid.x] = cmul(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_mul_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<complex<double>> b,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    complex<double> cb = b[tid.x];
    out[tid.x] = cmul(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_div_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<complex<float>> b,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    complex<float> cb = b[tid.x];
    out[tid.x] = cdiv(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_div_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<complex<double>> b,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    complex<double> cb = b[tid.x];
    out[tid.x] = cdiv(ca, cb);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_mul_scalar_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<float> s,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    out[tid.x] = cmul_scalar(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_mul_scalar_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<double> s,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    out[tid.x] = cmul_scalar(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_div_scalar_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<float> s,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    out[tid.x] = cdiv_scalar(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_div_scalar_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<double> s,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    out[tid.x] = cdiv_scalar(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_add_real_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<float> s,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    out[tid.x] = cadd_real(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_add_real_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<double> s,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    out[tid.x] = cadd_real(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_add_real_l_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<float> s,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    out[tid.x] = cadd_real_l(s[tid.x], ca);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_add_real_l_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<double> s,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    out[tid.x] = cadd_real_l(s[tid.x], ca);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_sub_real_f32(StructuredBuffer<complex<float>> a, StructuredBuffer<float> s,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<float> ca = a[tid.x];
    out[tid.x] = csub_real(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_sub_real_f64(StructuredBuffer<complex<double>> a, StructuredBuffer<double> s,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    complex<double> ca = a[tid.x];
    out[tid.x] = csub_real(ca, s[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_neg_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cneg(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_neg_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cneg(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_conj_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cconj(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_conj_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cconj(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_mi_conjugate_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cmi_conjugate(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_mi_conjugate_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cmi_conjugate(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_abs2_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<float> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cabs2(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_abs2_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<double> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cabs2(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_abs_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<float> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cabs(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_abs_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<double> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cabs(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_arg_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<float> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = carg(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_arg_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<double> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = carg(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_exp_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cexp(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_exp_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = cexp(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_sqrt_f32(StructuredBuffer<complex<float>> a,
    RWStructuredBuffer<complex<float>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = csqrt(a[tid.x]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void prelude_op_sqrt_f64(StructuredBuffer<complex<double>> a,
    RWStructuredBuffer<complex<double>> out, uint3 tid : SV_DispatchThreadID)
{
    out[tid.x] = csqrt(a[tid.x]);
}
