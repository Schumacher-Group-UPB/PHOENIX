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

// arg(z) = atan2(i, r) (parity with Math::arg).
float carg(complex<float> z)
{
    return atan2(z.i, z.r);
}

double carg(complex<double> z)
{
    return atan2(z.i, z.r);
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
    double e = exp(z.r);
    return complex<double>(e * cos(z.i), e * sin(z.i));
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
