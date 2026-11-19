/**
 * @file complex_test_main.cu
 * @brief Compares the DSL complex prelude against thrust::complex on the device.
 *
 * Prints an agreement table (exact matches, max ulp, max relative error) and a
 * launch timing table; it enforces no gate.
 */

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

/** @brief Slang's emitted @c StructuredBuffer<T> parameter layout. */
struct SlangBuffer {
    const void* data;
    size_t count;
};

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

template <typename R>
/**
 * @brief Reference addition: @c a + b componentwise.
 * @param[in] a [const thrust::complex<R>*] First operand per element.
 * @param[in] b [const thrust::complex<R>*] Second operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_add(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] + b[i];
}
template <typename R>
/**
 * @brief Reference subtraction: @c a - b.
 * @param[in] a [const thrust::complex<R>*] First operand per element.
 * @param[in] b [const thrust::complex<R>*] Second operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_sub(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] - b[i];
}
template <typename R>
/**
 * @brief Reference multiplication: @c a * b.
 * @param[in] a [const thrust::complex<R>*] First operand per element.
 * @param[in] b [const thrust::complex<R>*] Second operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_mul(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] * b[i];
}
template <typename R>
/**
 * @brief Reference division: @c a / b.
 * @param[in] a [const thrust::complex<R>*] First operand per element.
 * @param[in] b [const thrust::complex<R>*] Second operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_div(const thrust::complex<R>* a, const thrust::complex<R>* b, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] / b[i];
}
template <typename R>
/**
 * @brief Reference scaling by a real buffer: @c a * s.
 * @param[in] a [const thrust::complex<R>*] Complex operand per element.
 * @param[in] s [const R*] Real operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_mul_scalar(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] * s[i];
}
template <typename R>
/**
 * @brief Reference division by a real buffer: @c a / s.
 * @param[in] a [const thrust::complex<R>*] Complex operand per element.
 * @param[in] s [const R*] Real operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_div_scalar(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] / s[i];
}
template <typename R>
/**
 * @brief Reference complex plus real, added to the real part.
 * @param[in] a [const thrust::complex<R>*] Complex operand per element.
 * @param[in] s [const R*] Real operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_add_real(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] + s[i];
}
template <typename R>
/**
 * @brief Reference real plus complex, in that operand order.
 * @param[in] a [const thrust::complex<R>*] Complex operand per element.
 * @param[in] s [const R*] Real operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_add_real_l(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = s[i] + a[i];
}
template <typename R>
/**
 * @brief Reference complex minus real.
 * @param[in] a [const thrust::complex<R>*] Complex operand per element.
 * @param[in] s [const R*] Real operand per element.
 * @param[out] out [thrust::complex<R>*] Result per element.
 */
__global__ void ref_sub_real(const thrust::complex<R>* a, const R* s, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i] - s[i];
}
template <typename R>
/**
 * @brief Reference negation.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [thrust::complex<R>*] Complex result per element.
 */
__global__ void ref_neg(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = -a[i];
}
template <typename R>
/**
 * @brief Reference conjugate.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [thrust::complex<R>*] Complex result per element.
 */
__global__ void ref_conj(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::conj(a[i]);
}
template <typename R>
/**
 * @brief Reference multiply by -i: @c (im, -re).
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [thrust::complex<R>*] Complex result per element.
 */
__global__ void ref_mi_conjugate(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::complex<R>(a[i].imag(), -a[i].real());
}
template <typename R>
/**
 * @brief Reference squared magnitude, written to a real buffer.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [R*] Real result per element.
 */
__global__ void ref_abs2(const thrust::complex<R>* a, R* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = a[i].real() * a[i].real() + a[i].imag() * a[i].imag();
}
template <typename R>
/**
 * @brief Reference magnitude, written to a real buffer.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [R*] Real result per element.
 */
__global__ void ref_abs(const thrust::complex<R>* a, R* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::abs(a[i]);
}
template <typename R>
/**
 * @brief Reference argument, written to a real buffer.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [R*] Real result per element.
 */
__global__ void ref_arg(const thrust::complex<R>* a, R* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::arg(a[i]);
}
template <typename R>
/**
 * @brief Reference complex exponential.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [thrust::complex<R>*] Complex result per element.
 */
__global__ void ref_exp(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::exp(a[i]);
}
template <typename R>
/**
 * @brief Reference complex square root.
 * @param[in] a [const thrust::complex<R>*] Operand per element.
 * @param[out] out [thrust::complex<R>*] Complex result per element.
 */
__global__ void ref_sqrt(const thrust::complex<R>* a, thrust::complex<R>* out) {
    int i = threadIdx.x + blockIdx.x * blockDim.x;
    out[i] = thrust::sqrt(a[i]);
}

/**
 * @brief Reinterprets a float's bits as an unsigned integer.
 * @param[in] f [float] Value to reinterpret.
  * @return [uint32_t] The bit pattern of @p f.
 */
static uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
/**
 * @brief Reinterprets a double's bits as an unsigned integer.
 * @param[in] d [double] Value to reinterpret.
  * @return [uint64_t] The bit pattern of @p d.
 */
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, 8); return u; }

/**
 * @brief ULP distance between two finite floats, ordered by sign-magnitude.
 * @param[in] x [float] First value.
 * @param[in] y [float] Second value.
  * @return [double] Distance in units in the last place; 0 for equal values and 1e9 when exactly one value is non-finite.
 */
static double ulp_dist_f32(float x, float y) {
    if (x == y) return 0.0;
    if (std::isnan(x) || std::isnan(y)) return (std::isnan(x) && std::isnan(y)) ? 0.0 : 1e9;
    if (std::isinf(x) || std::isinf(y)) return (x == y) ? 0.0 : 1e9;
    int64_t ux = f2u(x), uy = f2u(y);
    if (ux & 0x80000000u) ux = -(int64_t)(ux & 0x7FFFFFFFu);
    if (uy & 0x80000000u) uy = -(int64_t)(uy & 0x7FFFFFFFu);
    return (double)std::abs(ux - uy);
}
/**
 * @brief ULP distance between two finite doubles.
 * @param[in] x [double] First value.
 * @param[in] y [double] Second value.
  * @return [double] Distance in units in the last place; 0 for equal values and 1e9 when exactly one value is non-finite.
 */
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

/// @brief Argument shape of one op row: binary, unary, unary-to-real or scalar.
enum Kind { KBinaryCC, KUnaryCC, KUnaryCR, KScalarCC };

/** @brief One prelude op paired with the thrust kernel it is compared against. */
struct Op {
    const char* name;
    Kind kind;
    bool is64;
    const void* slang;   ///< prelude kernel
    const void* ref;     ///< thrust reference kernel
};

/**
 * @brief One row per op and precision, pairing the prelude kernel with its reference.
 */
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

template <typename R>
/**
 * @brief Fills edge cases and pseudo-random values, avoiding zero denominators.
 * @param[out] a [std::vector<thrust::complex<R>>&] Receives the first complex operand.
 * @param[out] b [std::vector<thrust::complex<R>>&] Receives the second complex operand; never zero.
 * @param[out] s [std::vector<R>&] Receives the real operand.
 * @param[in] n [int] Number of elements.
 */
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
            R re = R((std::rand() % 20001) / 2000.0 - 5.0);
            R im = R((std::rand() % 20001) / 2000.0 - 5.0);
            a[i] = thrust::complex<R>(re, im);
            re = R((std::rand() % 20001) / 2000.0 - 5.0);
            im = R((std::rand() % 20001) / 2000.0 - 5.0);
            b[i] = thrust::complex<R>(re, im);
        }
        s[i] = R((std::rand() % 4001) / 4000.0 + 0.0001) * (i % 2 ? R(-1) : R(1));
    }
    for (int i = 0; i < n; ++i)
        if (b[i] == thrust::complex<R>(R(0), R(0)))
            b[i] = thrust::complex<R>(R(0.5), R(0.5));
}

/**
 * @brief Launches @p fn with the given grid and block, without checking the error.
 * @param[in] fn [const void*] Kernel function pointer.
 * @param[in] grid [int] Number of blocks.
 * @param[in] block [int] Threads per block.
 * @param[in] args [void*[]] Kernel argument pointer array.
 */
static void launchKernel(const void* fn, int grid, int block, void* args[]) {
    cudaLaunchKernel(fn, grid, block, args, 0, nullptr);
}

template <typename R>
/**
 * @brief Runs one op on both paths and prints its agreement and timing.
 * @param[in] op [const Op&] Op pairing the prelude kernel with its reference.
 * @param[in] n [int] Number of elements.
 * @param[in] reps [int] Timed repetitions.
 */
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

    for (int i = 0; i < 10; ++i) {
        launchKernel(op.slang, grid, block, argsFor(op.kind));
        launchKernel(op.ref, grid, block, argsRefFor(op.kind));
    }
    cudaDeviceSynchronize();

    launchKernel(op.slang, grid, block, argsFor(op.kind));
    launchKernel(op.ref, grid, block, argsRefFor(op.kind));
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
        return (double)us[reps / 2] * 1000.0;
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

/**
 * @brief Runs every op row and prints the agreement and timing tables.
 * @param[in] argc [int] Number of command-line tokens, including the program name.
 * @param[in,out] argv [char**] Command-line tokens; argv[0] is the program name.
  * @return [int] Always 0; agreement is reported, not gated.
 * @note The element count is rounded up to the block size, because the kernels index
 * tid.x without a bounds check.
 */
int main(int argc, char** argv) {
    int n = 65536;
    int reps = 200;
    if (argc > 1) n = std::atoi(argv[1]);
    if (argc > 2) reps = std::atoi(argv[2]);
    if (n <= 0) n = 65536;
    if (reps <= 0) reps = 200;
    const int block = 256;
    n = ((n + block - 1) / block) * block;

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
    printf("\nDone. Correctness = last-ulp agreement (informal); perf = median launch time.\n");
    return 0;
}
