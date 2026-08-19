// complex_test_main.cu — CUDA comparison harness for the DSL complex prelude
// (B234 subplan 11, D-45). Runs the Slang-emitted prelude kernels (compiled to
// CUDA C++ by slangc and nvcc in this same target) against thrust::complex
// reference kernels computing the same expressions, and prints:
//   - a correctness diff table (exact-match count, max ulp, max rel err)
//   - a timing table (median µs/launch, prelude vs thrust)
// Informal check per D-51/D-45: reports numbers, enforces no gate.
//
// ABI note: the Slang kernels are emitted as `extern "C" __global__` with
// compiler-generated struct names for `complex<float>/<double>`. Those structs
// are plain {r, i} PODs, layout-identical to float2/double2, and buffer
// parameters are passed as `StructuredBuffer<T>` wrappers
//   struct StructuredBuffer { T* data; size_t count; }
// by value. The harness mirrors that layout (16 bytes) so cudaLaunchKernel
// passes ABI-identical arguments.

#include <cuda_runtime.h>
#include <thrust/complex.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

// Mirror of Slang's emitted StructuredBuffer<T> parameter layout.
struct SlangBuffer {
    const void* data;
    size_t count;
};

// ============================================================================
// Slang-emitted kernel declarations (extern "C" __global__, original names)
// ============================================================================

extern "C" __global__ void prelude_op_add_f32(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_add_f64(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_sub_f32(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_sub_f64(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_mul_f32(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_mul_f64(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_div_f32(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_div_f64(SlangBuffer a, SlangBuffer b, SlangBuffer out);
extern "C" __global__ void prelude_op_mul_scalar_f32(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_mul_scalar_f64(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_div_scalar_f32(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_div_scalar_f64(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_add_real_f32(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_add_real_f64(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_add_real_l_f32(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_add_real_l_f64(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_sub_real_f32(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_sub_real_f64(SlangBuffer a, SlangBuffer s, SlangBuffer out);
extern "C" __global__ void prelude_op_neg_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_neg_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_conj_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_conj_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_mi_conjugate_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_mi_conjugate_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_abs2_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_abs2_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_abs_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_abs_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_arg_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_arg_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_exp_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_exp_f64(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_sqrt_f32(SlangBuffer a, SlangBuffer out);
extern "C" __global__ void prelude_op_sqrt_f64(SlangBuffer a, SlangBuffer out);

// ============================================================================
// thrust::complex reference kernels (the current Type::complex semantics)
// ============================================================================

template <typename R>
__global__ void ref_add(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] + b[i];
}
template <typename R>
__global__ void ref_sub(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] - b[i];
}
template <typename R>
__global__ void ref_mul(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] * b[i];
}
template <typename R>
__global__ void ref_div(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] / b[i];
}
template <typename R>
__global__ void ref_mul_scalar(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] * s[i];
}
template <typename R>
__global__ void ref_div_scalar(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] / s[i];
}
template <typename R>
__global__ void ref_add_real(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] + s[i]; // thrust complex += real adds to the real part
}
template <typename R>
__global__ void ref_add_real_l(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = s[i] + a[i];
}
template <typename R>
__global__ void ref_sub_real(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] - s[i];
}
template <typename R>
__global__ void ref_neg(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = -a[i];
}
template <typename R>
__global__ void ref_conj(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::conj(a[i]);
}
template <typename R>
__global__ void ref_mi_conjugate(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::complex<R>(a[i].imag(), -a[i].real()); // -i*z
}
template <typename R>
__global__ void ref_abs2(const thrust::complex<R>* a, R* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i].real() * a[i].real() + a[i].imag() * a[i].imag();
}
template <typename R>
__global__ void ref_abs(const thrust::complex<R>* a, R* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::abs(a[i]);
}
template <typename R>
__global__ void ref_arg(const thrust::complex<R>* a, R* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::arg(a[i]);
}
template <typename R>
__global__ void ref_exp(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::exp(a[i]);
}
template <typename R>
__global__ void ref_sqrt(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::sqrt(a[i]);
}

// ============================================================================
// ulp helpers
// ============================================================================

static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

// ulp distance between two finite floats; handles ordering of sign-magnitude.
static double ulp_dist_f32(float x, float y) {
    if (x == y) return 0.0;
    if (std::isnan(x) || std::isnan(y)) return (std::isnan(x) && std::isnan(y)) ? 0.0 : 1e9;
    if (std::isinf(x) || std::isinf(y)) return (x == y) ? 0.0 : 1e9;
    int64_t ux = f2u(x), uy = f2u(y);
    if (ux & 0x80000000u) ux = -(int64_t)(ux & 0x7FFFFFFFu);
    if (uy & 0x80000000u) uy = -(int64_t)(uy & 0x7FFFFFFFu);
    return (double)std::abs(ux - uy);
}
static double ulp_dist_f64(double x, double y) {
    if (x == y) return 0.0;
    if (std::isnan(x) || std::isnan(y)) return (std::isnan(x) && std::isnan(y)) ? 0.0 : 1e12;
    if (std::isinf(x) || std::isinf(y)) return (x == y) ? 0.0 : 1e12;
    int64_t ux = (int64_t)(d2u(x) & 0x7FFFFFFFFFFFFFFFull);
    int64_t uy = (int64_t)(d2u(y) & 0x7FFFFFFFFFFFFFFFull);
    if (d2u(x) & 0x8000000000000000ull) ux = -ux;
    if (d2u(y) & 0x8000000000000000ull) uy = -uy;
    return (double)std::abs(ux - uy);
}

// ============================================================================
// op table + runner
// ============================================================================

enum Kind { KBinaryCC, KUnaryCC, KUnaryCR, KScalarCC };

struct Op {
    const char* name;
    Kind kind;
    bool is64;
    const void* slang;   // prelude kernel
    const void* ref;     // thrust kernel
};

// Explicit table — one row per op; ref kernels instantiated for the precision.
static const Op kOps[] = {
    { "add",  KBinaryCC, false, (const void*)&prelude_op_add_f32, (const void*)&ref_add<float> },
    { "sub",  KBinaryCC, false, (const void*)&prelude_op_sub_f32, (const void*)&ref_sub<float> },
    { "mul",  KBinaryCC, false, (const void*)&prelude_op_mul_f32, (const void*)&ref_mul<float> },
    { "div",  KBinaryCC, false, (const void*)&prelude_op_div_f32, (const void*)&ref_div<float> },
    { "mul_scalar", KScalarCC, false, (const void*)&prelude_op_mul_scalar_f32, (const void*)&ref_mul_scalar<float> },
    { "div_scalar", KScalarCC, false, (const void*)&prelude_op_div_scalar_f32, (const void*)&ref_div_scalar<float> },
    { "add_real", KScalarCC, false, (const void*)&prelude_op_add_real_f32, (const void*)&ref_add_real<float> },
    { "add_real_l", KScalarCC, false, (const void*)&prelude_op_add_real_l_f32, (const void*)&ref_add_real_l<float> },
    { "sub_real", KScalarCC, false, (const void*)&prelude_op_sub_real_f32, (const void*)&ref_sub_real<float> },
    { "neg",  KUnaryCC, false, (const void*)&prelude_op_neg_f32, (const void*)&ref_neg<float> },
    { "conj", KUnaryCC, false, (const void*)&prelude_op_conj_f32, (const void*)&ref_conj<float> },
    { "mi_conjugate", KUnaryCC, false, (const void*)&prelude_op_mi_conjugate_f32, (const void*)&ref_mi_conjugate<float> },
    { "abs2", KUnaryCR, false, (const void*)&prelude_op_abs2_f32, (const void*)&ref_abs2<float> },
    { "abs",  KUnaryCR, false, (const void*)&prelude_op_abs_f32,  (const void*)&ref_abs<float> },
    { "arg",  KUnaryCR, false, (const void*)&prelude_op_arg_f32,  (const void*)&ref_arg<float> },
    { "exp",  KUnaryCC, false, (const void*)&prelude_op_exp_f32,  (const void*)&ref_exp<float> },
    { "sqrt", KUnaryCC, false, (const void*)&prelude_op_sqrt_f32, (const void*)&ref_sqrt<float> },

    { "add",  KBinaryCC, true, (const void*)&prelude_op_add_f64, (const void*)&ref_add<double> },
    { "sub",  KBinaryCC, true, (const void*)&prelude_op_sub_f64, (const void*)&ref_sub<double> },
    { "mul",  KBinaryCC, true, (const void*)&prelude_op_mul_f64, (const void*)&ref_mul<double> },
    { "div",  KBinaryCC, true, (const void*)&prelude_op_div_f64, (const void*)&ref_div<double> },
    { "mul_scalar", KScalarCC, true, (const void*)&prelude_op_mul_scalar_f64, (const void*)&ref_mul_scalar<double> },
    { "div_scalar", KScalarCC, true, (const void*)&prelude_op_div_scalar_f64, (const void*)&ref_div_scalar<double> },
    { "add_real", KScalarCC, true, (const void*)&prelude_op_add_real_f64, (const void*)&ref_add_real<double> },
    { "add_real_l", KScalarCC, true, (const void*)&prelude_op_add_real_l_f64, (const void*)&ref_add_real_l<double> },
    { "sub_real", KScalarCC, true, (const void*)&prelude_op_sub_real_f64, (const void*)&ref_sub_real<double> },
    { "neg",  KUnaryCC, true, (const void*)&prelude_op_neg_f64, (const void*)&ref_neg<double> },
    { "conj", KUnaryCC, true, (const void*)&prelude_op_conj_f64, (const void*)&ref_conj<double> },
    { "mi_conjugate", KUnaryCC, true, (const void*)&prelude_op_mi_conjugate_f64, (const void*)&ref_mi_conjugate<double> },
    { "abs2", KUnaryCR, true, (const void*)&prelude_op_abs2_f64, (const void*)&ref_abs2<double> },
    { "abs",  KUnaryCR, true, (const void*)&prelude_op_abs_f64,  (const void*)&ref_abs<double> },
    { "arg",  KUnaryCR, true, (const void*)&prelude_op_arg_f64,  (const void*)&ref_arg<double> },
    { "exp",  KUnaryCC, true, (const void*)&prelude_op_exp_f64,  (const void*)&ref_exp<double> },
    { "sqrt", KUnaryCC, true, (const void*)&prelude_op_sqrt_f64, (const void*)&ref_sqrt<double> },
};
static const int kOpCount = int(sizeof(kOps) / sizeof(kOps[0]));

// --- deterministic input generation (edge cases + pseudo-random) ---

template <typename R>
static void genInputs(std::vector<thrust::complex<R>>& a, std::vector<thrust::complex<R>>& b,
                      std::vector<R>& s, int n) {
    a.resize(n);
    b.resize(n);
    s.resize(n);
    thrust::complex<R> edge[] = {
        thrust::complex<R>(R(0), R(0)),
        thrust::complex<R>(R(1), R(0)),
        thrust::complex<R>(R(-1), R(0)),
        thrust::complex<R>(R(0), R(1)),
        thrust::complex<R>(R(0), R(-1)),
        thrust::complex<R>(R(1), R(1)),
        thrust::complex<R>(R(1), R(-1)),
        thrust::complex<R>(R(-1), R(1)),
        thrust::complex<R>(R(-1), R(-1)),
        thrust::complex<R>(R(0.5), R(0.5)),
        thrust::complex<R>(R(-0.5), R(0.5)),
        thrust::complex<R>(R(1e-6), R(1e-6)),
        thrust::complex<R>(R(1e3), R(1e3)),
        thrust::complex<R>(R(0.001), R(-1000)),
    };
    const int nEdge = int(sizeof(edge) / sizeof(edge[0]));
    std::srand(1234);
    for (int i = 0; i < n; ++i) {
        if (i < nEdge) {
            a[i] = edge[i];
            b[i] = edge[(i * 7 + 3) % nEdge];
        } else {
            // random in [-5, 5] for both components
            R re = R((std::rand() % 20001) / 2000.0 - 5.0);
            R im = R((std::rand() % 20001) / 2000.0 - 5.0);
            a[i] = thrust::complex<R>(re, im);
            re = R((std::rand() % 20001) / 2000.0 - 5.0);
            im = R((std::rand() % 20001) / 2000.0 - 5.0);
            b[i] = thrust::complex<R>(re, im);
        }
        s[i] = R((std::rand() % 4001) / 4000.0 + 0.0001) * (i % 2 ? R(-1) : R(1)); // |s| in (1e-4, 1+1e-4)
    }
    // avoid pure-zero denominators in the division rows (thrust would produce inf/nan too,
    // but keeping the denominator off zero keeps the ulp comparison meaningful)
    for (int i = 0; i < n; ++i)
        if (b[i] == thrust::complex<R>(R(0), R(0)))
            b[i] = thrust::complex<R>(R(0.5), R(0.5));
}

// --- launchers (ABI: pointer-only args) ---

static void launchKernel(const void* fn, int grid, int block, void* args[]) {
    cudaLaunchKernel(fn, grid, block, args, 0, nullptr);
}

// run one op; fills correct/ulp + timing for prelude and thrust paths
template <typename R>
static void runOp(const Op& op, int n, int reps) {
    using C = thrust::complex<R>;
    std::vector<C> ha, hb;
    std::vector<R> hs;
    genInputs(ha, hb, hs, n);

    C *da = nullptr, *db = nullptr, *dout = nullptr;
    R *ds = nullptr, *doutr = nullptr;
    cudaMalloc(&da, sizeof(C) * n);
    cudaMalloc(&db, sizeof(C) * n);
    cudaMalloc(&dout, sizeof(C) * n);
    cudaMalloc(&ds, sizeof(R) * n);
    cudaMalloc(&doutr, sizeof(R) * n);
    cudaMemcpy(da, ha.data(), sizeof(C) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(db, hb.data(), sizeof(C) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, hs.data(), sizeof(R) * n, cudaMemcpyHostToDevice);

    const int block = 256;
    const int grid = (n + block - 1) / block;

    // build the arg arrays. The prelude kernels expect SlangBuffer{ptr,count}
    // wrappers (emitted StructuredBuffer<T> layout); the thrust reference
    // kernels take the raw device pointers.
    SlangBuffer sba{ da, (size_t)n };
    SlangBuffer sbb{ db, (size_t)n };
    SlangBuffer sbs{ ds, (size_t)n };
    SlangBuffer sbout{ dout, (size_t)n };
    SlangBuffer sboutr{ doutr, (size_t)n };
    void* argsCC[] = { &sba, &sbb, &sbout };
    void* argsC[] = { &sba, &sbout };
    void* argsCR[] = { &sba, &sboutr };
    void* argsScalar[] = { &sba, &sbs, &sbout };

    auto argsFor = [&](Kind k) -> void** {
        switch (k) {
            case KBinaryCC: return argsCC;
            case KUnaryCC: return argsC;
            case KUnaryCR: return argsCR;
            case KScalarCC: return argsScalar;
        }
        return argsCC;
    };

    // correctness: run the prelude kernel into dout/doutr and the thrust
    // reference into separate drefC/drefR buffers, then compare elementwise.
    C *drefC = nullptr;
    R *drefR = nullptr;
    cudaMalloc(&drefC, sizeof(C) * n);
    cudaMalloc(&drefR, sizeof(R) * n);
    void* argsRefCC[] = { &da, &db, &drefC };
    void* argsRefC[] = { &da, &drefC };
    void* argsRefCR[] = { &da, &drefR };
    void* argsRefScalar[] = { &da, &ds, &drefC };
    auto argsRefFor = [&](Kind k) -> void** {
        switch (k) {
            case KBinaryCC: return argsRefCC;
            case KUnaryCC: return argsRefC;
            case KUnaryCR: return argsRefCR;
            case KScalarCC: return argsRefScalar;
        }
        return argsRefCC;
    };

    // warmup
    for (int i = 0; i < 10; ++i) {
        launchKernel(op.slang, grid, block, argsFor(op.kind));
        launchKernel(op.ref, grid, block, argsRefFor(op.kind));
    }
    cudaDeviceSynchronize();

    launchKernel(op.slang, grid, block, argsFor(op.kind));      // slang -> dout
    launchKernel(op.ref, grid, block, argsRefFor(op.kind));     // thrust -> dref
    cudaDeviceSynchronize();

    std::vector<C> outC(n), refC(n);
    std::vector<R> outR(n), refR(n);
    int exact = 0;
    double maxUlp = 0.0, maxRel = 0.0;
    const bool realOut = (op.kind == KUnaryCR);

    if (realOut) {
        cudaMemcpy(outR.data(), doutr, sizeof(R) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(refR.data(), drefR, sizeof(R) * n, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            if (outR[i] == refR[i]) { ++exact; continue; }
            double u = std::is_same<R, float>::value ? ulp_dist_f32(outR[i], refR[i]) : ulp_dist_f64(outR[i], refR[i]);
            maxUlp = std::max(maxUlp, u);
            double denom = std::max(std::abs((double)refR[i]), std::numeric_limits<double>::min());
            maxRel = std::max(maxRel, std::abs((double)outR[i] - (double)refR[i]) / denom);
        }
    } else {
        cudaMemcpy(outC.data(), dout, sizeof(C) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(refC.data(), drefC, sizeof(C) * n, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            if (outC[i].real() == refC[i].real() && outC[i].imag() == refC[i].imag()) { ++exact; continue; }
            double ur = std::is_same<R, float>::value ? ulp_dist_f32(outC[i].real(), refC[i].real()) : ulp_dist_f64(outC[i].real(), refC[i].real());
            double ui = std::is_same<R, float>::value ? ulp_dist_f32(outC[i].imag(), refC[i].imag()) : ulp_dist_f64(outC[i].imag(), refC[i].imag());
            maxUlp = std::max({ maxUlp, ur, ui });
            double denom = std::max(std::abs((double)refC[i].real()), std::abs((double)refC[i].imag()));
            denom = std::max(denom, std::numeric_limits<double>::min());
            double re = std::abs((double)outC[i].real() - (double)refC[i].real()) / denom;
            double im = std::abs((double)outC[i].imag() - (double)refC[i].imag()) / denom;
            maxRel = std::max({ maxRel, re, im });
        }
    }

    // timing: median of reps launches per path
    auto timeIt = [&](const void* fn, void** args) {
        cudaEvent_t s, e;
        cudaEventCreate(&s);
        cudaEventCreate(&e);
        std::vector<float> us(reps);
        for (int r = 0; r < reps; ++r) {
            cudaEventRecord(s);
            launchKernel(fn, grid, block, args);
            cudaEventRecord(e);
            cudaEventSynchronize(e);
            cudaEventElapsedTime(&us[r], s, e);
        }
        std::sort(us.begin(), us.end());
        cudaEventDestroy(s);
        cudaEventDestroy(e);
        return (double)us[reps / 2] * 1000.0; // ms -> us
    };
    double slangUs = timeIt(op.slang, argsFor(op.kind));
    double refUs = timeIt(op.ref, argsRefFor(op.kind));

    const char* prec = op.is64 ? "f64" : "f32";
    printf("%-14s %-4s exact=%6d/%6d  maxUlp=%10.3f  maxRel=%9.2e   slang=%9.3f us  thrust=%9.3f us  ratio=%6.3f\n",
           op.name, prec, exact, n, maxUlp, maxRel, slangUs, refUs,
           refUs > 0.0 ? slangUs / refUs : 0.0);

    cudaFree(da); cudaFree(db); cudaFree(dout); cudaFree(ds); cudaFree(doutr);
    cudaFree(drefC); cudaFree(drefR);
}

int main(int argc, char** argv) {
    int n = 65536;
    int reps = 200;
    if (argc > 1) n = std::atoi(argv[1]);
    if (argc > 2) reps = std::atoi(argv[2]);
    if (n <= 0) n = 65536;
    if (reps <= 0) reps = 200;
    const int block = 256;
    n = ((n + block - 1) / block) * block; // kernels index tid.x with no bounds check

    int dev = 0;
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    printf("PHOENIX DSL complex prelude harness\n");
    printf("device: %s  (CC %d.%d)\n", prop.name, prop.major, prop.minor);
    printf("elements=%d  timing reps=%d (median us/launch)\n\n", n, reps);
    printf("%-14s %-4s %-22s %-10s %-10s   %-14s %-14s %-6s\n",
           "op", "prec", "agreement", "maxUlp", "maxRel", "slang", "thrust", "ratio");
    printf("---------------------------------------------------------------------------------------------\n");

    for (int i = 0; i < kOpCount; ++i) {
        if (kOps[i].is64)
            runOp<double>(kOps[i], n, reps);
        else
            runOp<float>(kOps[i], n, reps);
    }
    printf("\nDone. Correctness = last-ulp agreement (informal, D-51); perf = median launch time.\n");
    return 0;
}
