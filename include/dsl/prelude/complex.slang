// complex.slang — PHOENIX DSL complex prelude.
//
// The single complex type used by all DSL/Slang kernels. Written as a generic
// struct over Slang's IFloat interface so one source covers fp32 and fp64;
// arithmetic (mul/div/conj/...) is generic, transcendentals (exp/sqrt/arg/abs)
// are overloaded per precision because Slang's math builtins are only
// resolvable on concrete scalar types.
//
// Operation semantics mirror thrust::complex:
//   - mul/div use thrust's exact op ordering so results agree to the last ulp.
//   - exp/sqrt are the standard formulas (thrust uses scaled FreeBSD variants;
//     those differ only in overflow edge cases — outside the physics range).
// No Slang/CUDA/SPIR-V runtime dependency: this header is valid Slang and
// compiles to CUDA C++ and SPIR-V via slangc.

struct complex<T> where T : IFloat
{
    // Storage as a 2-lane vector, not two loose scalars. A complex element then
    // loads/stores as ONE vectorized access (float2 / double2 on CUDA, vec2 in
    // SPIR-V) instead of two scalar accesses, which halves the load/store
    // instruction count on every complex buffer. The layout is unchanged
    // ({re, im} == {v.x, v.y}), and the arithmetic below still works on the
    // scalar lanes, so the emitted math is identical.
    //
    // `r` / `i` stay the field spelling used throughout the prelude and bodies;
    // they are zero-storage properties over the lanes.
    vector<T, 2> v;

    property T r
    {
        get { return v.x; }
        set { v.x = newValue; }
    }

    property T i
    {
        get { return v.y; }
        set { v.y = newValue; }
    }

    __init()
    {
        v.x = T(0);
        v.y = T(0);
    }

    __init(T r_, T i_)
    {
        v.x = r_;
        v.y = i_;
    }

    __init(T s)
    {
        v.x = s;
        v.y = T(0);
    }
}

// ---- Component access (parity with Math::real/imag) ----

T creal<T>(complex<T> z) where T : IFloat
{
    return z.r;
}

T cimag<T>(complex<T> z) where T : IFloat
{
    return z.i;
}

// Construct a complex value from its two components. Generic so the body can
// build complex values without naming a concrete precision (`cmake(re, im)`
// infers T from its arguments). Parity with `Type::complex{ re, im }`.
complex<T> cmake<T>(T re, T im) where T : IFloat
{
    return complex<T>(re, im);
}

// ---- Arithmetic (generic; thrust-exact op order) ----

complex<T> cadd<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return complex<T>(a.r + b.r, a.i + b.i);
}

complex<T> csub<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return complex<T>(a.r - b.r, a.i - b.i);
}

complex<T> cmul<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return complex<T>(a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r);
}

complex<T> cdiv<T>(complex<T> a, complex<T> b) where T : IFloat
{
    // thrust's scaled (Smith) division: avoids overflow/underflow of the
    // unscaled (a.r*b.r + a.i*b.i) denominator. Same op order as thrust.
    // (Slang's generic `abs` does not resolve on the IFloat constraint, so the
    // magnitudes are taken with an explicit branch.)
    T br = b.r < T(0) ? -b.r : b.r;
    T bi = b.i < T(0) ? -b.i : b.i;
    T s = br + bi;
    T oos = T(1.0) / s;

    T ars = a.r * oos;
    T ais = a.i * oos;
    T brs = b.r * oos;
    T bis = b.i * oos;

    s = (brs * brs) + (bis * bis);
    oos = T(1.0) / s;

    return complex<T>((ars * brs + ais * bis) * oos, (ais * brs - ars * bis) * oos);
}

complex<T> cneg<T>(complex<T> z) where T : IFloat
{
    return complex<T>(-z.r, -z.i);
}

complex<T> cconj<T>(complex<T> z) where T : IFloat
{
    return complex<T>(z.r, -z.i);
}

// -i*z = (z.i, -z.r); the workhorse of the GPE Hamiltonian (-i/hbar * H).
complex<T> cmi_conjugate<T>(complex<T> z) where T : IFloat
{
    return complex<T>(z.i, -z.r);
}

// |z|^2 = r^2 + i^2 (parity with Math::abs2).
T cabs2<T>(complex<T> z) where T : IFloat
{
    return z.r * z.r + z.i * z.i;
}

// Element-family-agnostic |x|^2, so one DSL body can serve both a complex and
// a real instantiation of the same kernel (reduce_extrema_blocks.dsl). The two
// overloads are disjoint: the real one constrains T : IFloat, which complex<T>
// does not satisfy, so a complex argument can only select the complex one.
T abs2<T>(complex<T> z) where T : IFloat
{
    return cabs2(z);
}

T abs2<T>(T x) where T : IFloat
{
    return x * x;
}

// Element-family-agnostic Re/Im accessors, so one DSL body can select a
// real-valued reduction map for both a complex and a real instantiation
// (reduce_extrema_blocks). A real element has Re = x and Im = 0. The complex and
// real overloads are disjoint (a real T cannot satisfy complex<T>), mirroring
// abs2 above.
T reval<T>(complex<T> z) where T : IFloat
{
    return z.r;
}

T imval<T>(complex<T> z) where T : IFloat
{
    return z.i;
}

T reval<T>(T x) where T : IFloat
{
    return x;
}

T imval<T>(T x) where T : IFloat
{
    return T(0);
}

// ---- Scalars mixed with complex (kernels use real * complex heavily) ----

complex<T> cmul_scalar<T>(complex<T> z, T s) where T : IFloat
{
    return complex<T>(z.r * s, z.i * s);
}

complex<T> cdiv_scalar<T>(complex<T> z, T s) where T : IFloat
{
    return complex<T>(z.r / s, z.i / s);
}

// ---- Real/complex mixing (summation dw term; thrust parity:
// `complex += real` adds to the real part only) ----

complex<T> cadd_real<T>(complex<T> z, T s) where T : IFloat
{
    return complex<T>(z.r + s, z.i);
}

complex<T> cadd_real_l<T>(T s, complex<T> z) where T : IFloat
{
    return complex<T>(z.r + s, z.i);
}

complex<T> csub_real<T>(complex<T> z, T s) where T : IFloat
{
    return complex<T>(z.r - s, z.i);
}

// ---- Transcendentals (per-precision; Slang needs concrete scalar builtins) ----

// |z| (parity with Math::abs on complex; solver_cache min/max extraction).
float cabs(complex<float> z)
{
    return sqrt(cabs2(z));
}

double cabs(complex<double> z)
{
    return sqrt(cabs2(z));
}

// ---------------------------------------------------------------------------
// Portable fp64 elementary functions.
//
// GLSL.std.450 defines Sin, Cos, Tan, Exp, Log, Pow, Atan, Atan2, Cosh and the other
// transcendental instructions for 16- and 32-bit floats only. Slang still lowers a double
// argument to them on the SPIR-V target, and the Vulkan driver then returns undefined values
// (garbage phases, NaN) or crashes in pipeline creation. The phx_* overloads below are the
// double-precision implementations used on that target; every other target, and every float
// argument (scalar, vector or integer), calls the native function, so their results are unchanged. skeleton.cpp maps
// sin, cos, tan, exp, log, pow, cosh and atan2 onto these names for Vulkan kernels.
//
// Accuracy is about 1e-15 relative (a few ulp). Valid ranges: sin, cos and tan need
// |x| < 1.6e6 (Cody-Waite reduction with a four-part pi/2 whose multiples are exact up to
// n = 2^20); exp saturates to 0 / +inf outside [-745, 709.78]; log handles denormals; pow(x, y)
// is exp(y log|x|), so its relative error grows with |y log x| and a negative base needs an
// integer exponent (otherwise NaN).
// ---------------------------------------------------------------------------

// pi in the working precision. A bare `3.14159` is a fp32 literal in Slang whatever the surrounding type is,
// and IFloat only converts from float, so `T(3.14159265358979lf)` rounds through fp32 as well. pi is therefore
// the exact sum of three floats: the sum is pi to double precision when T is double, and the correctly
// rounded fp32 value when T is float (the two small terms are below half an ulp).
T phx_pi<T>() where T : IFloat
{
    return T(3.14159274f) + T(-8.74227766e-08f) + T(-3.55271368e-15f);
}

// Non-double arguments. Each overload is an exact match for its argument type and forwards to the
// native function, so the remap of sin & co. to phx_* never changes what a float, half, vector or
// integer argument compiled to before (an int argument would otherwise be ambiguous between the
// float and double overloads). Integers convert to float exactly as the native call does.
#define PHX_UNARY_NATIVE(F) \
    float phx_##F(float x) { return F(x); } \
    half phx_##F(half x) { return F(x); } \
    float2 phx_##F(float2 x) { return F(x); } \
    float3 phx_##F(float3 x) { return F(x); } \
    float4 phx_##F(float4 x) { return F(x); } \
    half2 phx_##F(half2 x) { return F(x); } \
    half3 phx_##F(half3 x) { return F(x); } \
    half4 phx_##F(half4 x) { return F(x); } \
    float phx_##F(int x) { return F(float(x)); } \
    float phx_##F(uint x) { return F(float(x)); }
#define PHX_BINARY_NATIVE(F) \
    float phx_##F(float x, float y) { return F(x, y); } \
    half phx_##F(half x, half y) { return F(x, y); } \
    float2 phx_##F(float2 x, float2 y) { return F(x, y); } \
    float3 phx_##F(float3 x, float3 y) { return F(x, y); } \
    float4 phx_##F(float4 x, float4 y) { return F(x, y); } \
    half2 phx_##F(half2 x, half2 y) { return F(x, y); } \
    half3 phx_##F(half3 x, half3 y) { return F(x, y); } \
    half4 phx_##F(half4 x, half4 y) { return F(x, y); } \
    float phx_##F(int x, int y) { return F(float(x), float(y)); } \
    float phx_##F(uint x, uint y) { return F(float(x), float(y)); }
PHX_UNARY_NATIVE(sin)
PHX_UNARY_NATIVE(cos)
PHX_UNARY_NATIVE(tan)
PHX_UNARY_NATIVE(exp)
PHX_UNARY_NATIVE(log)
PHX_UNARY_NATIVE(cosh)
PHX_BINARY_NATIVE(pow)
PHX_BINARY_NATIVE(atan2)

double phx_exp2i_f64(int k)
{
    return asdouble(0u, uint(k + 1023) << 20);
}

double phx_exp_soft(double x)
{
    if (!(x == x))
        return x;
    if (x > 709.782712893384lf)
        return asdouble(0u, 0x7FF00000u);
    if (x < -745.2lf)
        return 0.0lf;
    const double kd = floor(x * 1.4426950408889634074lf + 0.5lf);
    const double r = (x - kd * 6.93147180369123816490e-01lf) - kd * 1.90821492927058770002e-10lf;
    const double p = fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(1.6059043836821614599e-10lf, r, 2.0876756987868098979e-9lf), r, 2.5052108385441718775e-8lf), r, 2.7557319223985890653e-7lf), r, 2.7557319223985890653e-6lf), r, 2.4801587301587301587e-5lf), r, 1.9841269841269841270e-4lf), r, 1.3888888888888888889e-3lf), r, 8.3333333333333333333e-3lf), r, 4.1666666666666666667e-2lf), r, 1.6666666666666666667e-1lf), r, 5.0000000000000000000e-1lf), r, 1.0000000000000000000e0lf), r, 1.0000000000000000000e0lf);
    const int k = int(kd);
    const int k1 = k / 2;
    return p * phx_exp2i_f64(k1) * phx_exp2i_f64(k - k1);
}

double phx_log_soft(double x)
{
    if (!(x == x) || x < 0.0lf)
        return asdouble(0u, 0x7FF80000u);
    if (x == 0.0lf)
        return -asdouble(0u, 0x7FF00000u);
    uint lo;
    uint hi;
    double xs = x;
    int e0 = 0;
    asuint(xs, lo, hi);
    if (hi < 0x00100000u)
    {
        xs = x * 18014398509481984.0lf;
        e0 = -54;
        asuint(xs, lo, hi);
    }
    if (hi >= 0x7FF00000u)
        return x;
    int e = int(hi >> 20) - 1023;
    hi = (hi & 0x000FFFFFu) | 0x3FF00000u;
    double m = asdouble(lo, hi);
    if (m > 1.4142135623730951lf)
    {
        m = m * 0.5lf;
        e = e + 1;
    }
    const double s = (m - 1.0lf) / (m + 1.0lf);
    const double s2 = s * s;
    const double lm = s * 2.0lf + s * s2 * (fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(4.0000000000000000000e-2lf, s2, 4.3478260869565217391e-2lf), s2, 4.7619047619047619048e-2lf), s2, 5.2631578947368421053e-2lf), s2, 5.8823529411764705882e-2lf), s2, 6.6666666666666666667e-2lf), s2, 7.6923076923076923077e-2lf), s2, 9.0909090909090909091e-2lf), s2, 1.1111111111111111111e-1lf), s2, 1.4285714285714285714e-1lf), s2, 2.0000000000000000000e-1lf), s2, 3.3333333333333333333e-1lf)) * 2.0lf;
    const double ed = double(e + e0);
    return ed * 6.93147180369123816490e-01lf + (ed * 1.90821492927058770002e-10lf + lm);
}

double phx_sin_kernel(double r)
{
    const double r2 = r * r;
    return r + r * r2 * (fma(fma(fma(fma(fma(fma(fma(fma(-8.2206352466243297170e-18lf, r2, 2.8114572543455207632e-15lf), r2, -7.6471637318198164759e-13lf), r2, 1.6059043836821614599e-10lf), r2, -2.5052108385441718775e-8lf), r2, 2.7557319223985890653e-6lf), r2, -1.9841269841269841270e-4lf), r2, 8.3333333333333333333e-3lf), r2, -1.6666666666666666667e-1lf));
}

double phx_cos_kernel(double r)
{
    const double r2 = r * r;
    return 1.0lf + r2 * (fma(fma(fma(fma(fma(fma(fma(fma(-1.5619206968586226462e-16lf, r2, 4.7794773323873852974e-14lf), r2, -1.1470745597729724714e-11lf), r2, 2.0876756987868098979e-9lf), r2, -2.7557319223985890653e-7lf), r2, 2.4801587301587301587e-5lf), r2, -1.3888888888888888889e-3lf), r2, 4.1666666666666666667e-2lf), r2, -5.0000000000000000000e-1lf));
}

// Reduces x to r in [-pi/4, pi/4] and returns the quadrant n & 3. Each step is an explicit fma: a
// compiler may otherwise fold the constant parts back into one rounded pi/2 and lose the extra bits.
double phx_reduce_pio2(double x, out int quadrant)
{
    const double nd = floor(x * 0.63661977236758134308lf + 0.5lf);
    double r = fma(-nd, 1.57079632673412561417e+00lf, x);
    r = fma(-nd, 6.07710050630396597660e-11lf, r);
    r = fma(-nd, 2.02226624871116645580e-21lf, r);
    r = fma(-nd, 8.47842766036889956997e-32lf, r);
    quadrant = int(nd) & 3;
    return r;
}

double phx_sin_soft(double x)
{
    int q;
    const double r = phx_reduce_pio2(x, q);
    const double v = (q & 1) == 0 ? phx_sin_kernel(r) : phx_cos_kernel(r);
    return q >= 2 ? -v : v;
}

double phx_cos_soft(double x)
{
    int q;
    const double r = phx_reduce_pio2(x, q);
    const double v = (q & 1) == 0 ? phx_cos_kernel(r) : phx_sin_kernel(r);
    return (q == 1 || q == 2) ? -v : v;
}

// atan of t in [0, 1].
double phx_atan_unit(double t)
{
    double u = t;
    double offset = 0.0lf;
    double offset_lo = 0.0lf;
    if (t > 0.41421356237309504880lf)
    {
        u = (t - 1.0lf) / (t + 1.0lf);
        offset = 7.85398163397448278999e-01lf;
        offset_lo = 3.06161699786838301793e-17lf;
    }
    const double v = u / (1.0lf + sqrt(1.0lf + u * u));
    const double v2 = v * v;
    const double a = v + v * v2 * (fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(4.0000000000000000000e-2lf, v2, -4.3478260869565217391e-2lf), v2, 4.7619047619047619048e-2lf), v2, -5.2631578947368421053e-2lf), v2, 5.8823529411764705882e-2lf), v2, -6.6666666666666666667e-2lf), v2, 7.6923076923076923077e-2lf), v2, -9.0909090909090909091e-2lf), v2, 1.1111111111111111111e-1lf), v2, -1.4285714285714285714e-1lf), v2, 2.0000000000000000000e-1lf), v2, -3.3333333333333333333e-1lf));
    return offset + (a * 2.0lf + offset_lo);
}

double phx_atan2_soft(double y, double x)
{
    const double ay = abs(y);
    const double ax = abs(x);
    const double hi = max(ax, ay);
    if (hi == 0.0lf)
        return x < 0.0lf ? 3.14159265358979311600lf : 0.0lf;
    double r = phx_atan_unit(min(ax, ay) / hi);
    if (ay > ax)
        r = (1.57079632679489655800lf - r) + 6.12323399573676603587e-17lf;
    if (x < 0.0lf)
        r = (3.14159265358979311600lf - r) + 1.22464679914735317723e-16lf;
    return y < 0.0lf ? -r : r;
}

double phx_sin(double x)
{
    __target_switch
    {
    case spirv:
        return phx_sin_soft(x);
    default:
        return sin(x);
    }
}

double phx_cos(double x)
{
    __target_switch
    {
    case spirv:
        return phx_cos_soft(x);
    default:
        return cos(x);
    }
}

double phx_tan(double x)
{
    __target_switch
    {
    case spirv:
        return phx_sin_soft(x) / phx_cos_soft(x);
    default:
        return tan(x);
    }
}

double phx_exp(double x)
{
    __target_switch
    {
    case spirv:
        return phx_exp_soft(x);
    default:
        return exp(x);
    }
}

double phx_log(double x)
{
    __target_switch
    {
    case spirv:
        return phx_log_soft(x);
    default:
        return log(x);
    }
}

double phx_cosh(double x)
{
    __target_switch
    {
    case spirv:
        {
            const double e = phx_exp_soft(abs(x));
            return 0.5lf * (e + 1.0lf / e);
        }
    default:
        return cosh(x);
    }
}

double phx_pow(double x, double y)
{
    __target_switch
    {
    case spirv:
        {
            if (y == 0.0lf)
                return 1.0lf;
            if (x == 0.0lf)
                return y > 0.0lf ? 0.0lf : asdouble(0u, 0x7FF00000u);
            const double yi = floor(y);
            const bool integer_y = yi == y;
            if (x < 0.0lf && !integer_y)
                return asdouble(0u, 0x7FF80000u);
            const double mag = phx_exp_soft(y * phx_log_soft(abs(x)));
            const bool odd_y = integer_y && abs(y) < 9007199254740992.0lf && y - 2.0lf * floor(0.5lf * y) == 1.0lf;
            return (x < 0.0lf && odd_y) ? -mag : mag;
        }
    default:
        return pow(x, y);
    }
}

double phx_atan2(double y, double x)
{
    __target_switch
    {
    case spirv:
        return phx_atan2_soft(y, x);
    default:
        return atan2(y, x);
    }
}

// Double vectors go through the portable scalar functions element by element.
#define PHX_UNARY_DOUBLE_VEC(F) \
    double2 phx_##F(double2 x) { return double2(phx_##F(x.x), phx_##F(x.y)); } \
    double3 phx_##F(double3 x) { return double3(phx_##F(x.x), phx_##F(x.y), phx_##F(x.z)); } \
    double4 phx_##F(double4 x) { return double4(phx_##F(x.x), phx_##F(x.y), phx_##F(x.z), phx_##F(x.w)); }
#define PHX_BINARY_DOUBLE_VEC(F) \
    double2 phx_##F(double2 x, double2 y) { return double2(phx_##F(x.x, y.x), phx_##F(x.y, y.y)); } \
    double3 phx_##F(double3 x, double3 y) { return double3(phx_##F(x.x, y.x), phx_##F(x.y, y.y), phx_##F(x.z, y.z)); } \
    double4 phx_##F(double4 x, double4 y) { return double4(phx_##F(x.x, y.x), phx_##F(x.y, y.y), phx_##F(x.z, y.z), phx_##F(x.w, y.w)); }
PHX_UNARY_DOUBLE_VEC(sin)
PHX_UNARY_DOUBLE_VEC(cos)
PHX_UNARY_DOUBLE_VEC(tan)
PHX_UNARY_DOUBLE_VEC(exp)
PHX_UNARY_DOUBLE_VEC(log)
PHX_UNARY_DOUBLE_VEC(cosh)
PHX_BINARY_DOUBLE_VEC(pow)
PHX_BINARY_DOUBLE_VEC(atan2)

// arg(z) = atan2(i, r) (parity with Math::arg).
float carg(complex<float> z)
{
    return phx_atan2(z.i, z.r);
}

double carg(complex<double> z)
{
    return phx_atan2(z.i, z.r);
}

// Principal branch sqrt over the full plane (matches std::complex/thrust for
// normal inputs; zero guarded so the 0.5*i/t branch stays finite).
complex<float> csqrt(complex<float> z)
{
    if (z.r == 0.0f && z.i == 0.0f)
        return complex<float>(0.0f, 0.0f);
    float m = cabs(z);
    if (z.r >= 0.0f)
    {
        float t = sqrt(0.5f * (m + z.r));
        return complex<float>(t, 0.5f * z.i / t);
    }
    else
    {
        float u = (z.i < 0.0f ? -1.0f : 1.0f) * sqrt(0.5f * (m - z.r));
        return complex<float>(0.5f * z.i / u, u);
    }
}

complex<double> csqrt(complex<double> z)
{
    if (z.r == 0.0 && z.i == 0.0)
        return complex<double>(0.0, 0.0);
    double m = cabs(z);
    if (z.r >= 0.0)
    {
        double t = sqrt(0.5 * (m + z.r));
        return complex<double>(t, 0.5 * z.i / t);
    }
    else
    {
        double u = (z.i < 0.0lf ? -1.0lf : 1.0lf) * sqrt(0.5lf * (m - z.r));
        return complex<double>(0.5lf * z.i / u, u);
    }
}

complex<float> cexp(complex<float> z)
{
    float e = exp(z.r);
    return complex<float>(e * cos(z.i), e * sin(z.i));
}

complex<double> cexp(complex<double> z)
{
    double e = phx_exp(z.r);
    return complex<double>(e * phx_cos(z.i), e * phx_sin(z.i));
}

// ---- Operators (ergonomic layer over the named ops; generic per Slang's
// generic-operator syntax `operator op<T>(...) where T : IFloat`) ----

complex<T> operator+<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return cadd(a, b);
}

complex<T> operator-<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return csub(a, b);
}

complex<T> operator*<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return cmul(a, b);
}

complex<T> operator/<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return cdiv(a, b);
}

complex<T> operator-<T>(complex<T> z) where T : IFloat
{
    return cneg(z);
}

complex<T> operator*<T>(complex<T> z, T s) where T : IFloat
{
    return cmul_scalar(z, s);
}

complex<T> operator*<T>(T s, complex<T> z) where T : IFloat
{
    return cmul_scalar(z, s);
}

complex<T> operator/<T>(complex<T> z, T s) where T : IFloat
{
    return cdiv_scalar(z, s);
}

complex<T> operator+<T>(complex<T> a, T s) where T : IFloat
{
    return cadd_real(a, s);
}

complex<T> operator+<T>(T s, complex<T> a) where T : IFloat
{
    return cadd_real_l(s, a);
}

complex<T> operator-<T>(complex<T> a, T s) where T : IFloat
{
    return csub_real(a, s);
}

bool operator==<T>(complex<T> a, complex<T> b) where T : IFloat
{
    return a.r == b.r && a.i == b.i;
}
