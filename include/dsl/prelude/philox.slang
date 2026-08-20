// philox.slang — PHOENIX DSL RNG prelude (B234 subplan 16, D-15).
//
// Counter-based Philox4x32-10 noise helpers: the single DSL source used by the
// stochastic solver kernels (rng_gaussian / rng_uniform / noise_convolve /
// noise_scale). The host + device side reuses the C++ core in
// include/kernel/philox.cuh — the two are separate-language mirrors (the DSL
// keeps its own copy, exactly like complex.slang). The (key, counter) mapping
// is defined here and in philox.cuh together, so identical seeds give an
// identical noise stream on every backend.
//
// Every scalar helper is per-precision (float/double), like complex.slang's
// transcendentals: Slang's math builtins only resolve on concrete scalar types
// and the DSL bodies are precision-agnostic. The precision is pinned by the
// first argument (the amplitude scalars the kernel declares as
// `float64 | float32`), so a kernel body never names a concrete type.

namespace Rng
{
    // ---- Philox4x32-10 (Salmon et al. 2011, Random123 layout) ----

    struct PhiloxCounter { uint c0; uint c1; uint c2; uint c3; }
    struct PhiloxKey { uint k0; uint k1; }

    // 64-bit multiply-high: returns the low 32 bits, writes the high 32 bits.
    uint philox_mulhilo(uint a, uint b, out uint hi)
    {
        uint64_t r = uint64_t(a) * uint64_t(b);
        hi = uint(r >> 32);
        return uint(r);
    }

    // 10-round Philox4x32 permutation (Random123 reference layout: the high
    // word of each 64-bit product is XORed into the *other* pair).
    PhiloxCounter philox4x32_10(PhiloxCounter ctr, PhiloxKey key)
    {
        const uint W0 = 0x9E3779B9u;
        const uint W1 = 0xBB67AE85u;
        const uint M0 = 0xD2511F53u;
        const uint M1 = 0xCD9E8D57u;
        for (int r = 0; r < 10; ++r)
        {
            uint hi0, hi1;
            const uint lo0 = philox_mulhilo(M0, ctr.c0, hi0);
            const uint lo1 = philox_mulhilo(M1, ctr.c2, hi1);
            ctr = PhiloxCounter(hi1 ^ ctr.c1 ^ key.k0, lo1, hi0 ^ ctr.c3 ^ key.k1, lo0);
            key.k0 += W0;
            key.k1 += W1;
        }
        return ctr;
    }

    // ---- Uniform / Gaussian noise, per channel, scaled by the amplitudes ----

    // Box-Muller pair from the two counter words, scaled per channel
    // (parity with philox.cuh's gaussian_pair: z0 = r cos t, z1 = r sin t).
    complex<float> gaussian_scaled(float real_amp, float imag_amp, uint w0, uint w1)
    {
        const float u0 = float((w0 >> 8) + 1u) / float(16777216.0);
        const float u1 = float((w1 >> 8) + 1u) / float(16777216.0);
        const float r = sqrt(-2.0f * log(u0));
        const float t = 6.283185307179586476925286766559f * u1;
        return complex<float>(r * cos(t) * real_amp, r * sin(t) * imag_amp);
    }

    complex<double> gaussian_scaled(double real_amp, double imag_amp, uint w0, uint w1)
    {
        const double u0 = double((w0 >> 8) + 1u) / double(16777216.0);
        const double u1 = double((w1 >> 8) + 1u) / double(16777216.0);
        const double r = sqrt(-2.0 * log(u0));
        const double t = 6.283185307179586476925286766559 * u1;
        return complex<double>(r * cos(t) * real_amp, r * sin(t) * imag_amp);
    }

    // Uniform in [-amp, +amp] per channel (parity with philox.cuh's
    // uniform_signed: 2*u - 1).
    complex<float> uniform_scaled(float real_amp, float imag_amp, uint w0, uint w1)
    {
        const float u0 = 2.0f * (float((w0 >> 8) + 1u) / float(16777216.0)) - 1.0f;
        const float u1 = 2.0f * (float((w1 >> 8) + 1u) / float(16777216.0)) - 1.0f;
        return complex<float>(u0 * real_amp, u1 * imag_amp);
    }

    complex<double> uniform_scaled(double real_amp, double imag_amp, uint w0, uint w1)
    {
        const double u0 = 2.0 * (double((w0 >> 8) + 1u) / double(16777216.0)) - 1.0;
        const double u1 = 2.0 * (double((w1 >> 8) + 1u) / double(16777216.0)) - 1.0;
        return complex<double>(u0 * real_amp, u1 * imag_amp);
    }

    // ---- Separable Gaussian correlation helpers ----

    // Radius (pixels) of the 1-D Gaussian kernel: max(1, ceil(3*sigma)).
    int gaussianKernelRadius(float sigma)
    {
        return max(1, int(ceil(3.0f * sigma)));
    }

    int gaussianKernelRadius(double sigma)
    {
        return max(1, int(ceil(3.0 * sigma)));
    }

    // Unnormalized 1-D Gaussian weight at offset k (standard deviation sigma
    // in pixels). Identical formula to philox.cuh so every correlated-noise
    // path (host RNG, device convolve, analytic gain) agrees.
    float gaussianKernelWeight(float sigma, int k)
    {
        return exp(-0.5f * float(k) * float(k) / (sigma * sigma));
    }

    double gaussianKernelWeight(double sigma, int k)
    {
        return exp(-0.5 * double(k) * double(k) / (sigma * sigma));
    }

    // Analytic RMS gain of the normalized separable kernel (per channel).
    float gaussianKernelGain(float sigma)
    {
        const int r = gaussianKernelRadius(sigma);
        float sum = 0.0f;
        float sumsq = 0.0f;
        for (int k = -r; k <= r; ++k)
        {
            const float w = gaussianKernelWeight(sigma, k);
            sum += w;
            sumsq += w * w;
        }
        return sqrt(sumsq) / sum;
    }

    double gaussianKernelGain(double sigma)
    {
        const int r = gaussianKernelRadius(sigma);
        double sum = 0.0;
        double sumsq = 0.0;
        for (int k = -r; k <= r; ++k)
        {
            const double w = gaussianKernelWeight(sigma, k);
            sum += w;
            sumsq += w * w;
        }
        return sqrt(sumsq) / sum;
    }
}
