#pragma once

// B234 subplan 13 / D-18: the "solver -> summation kernel" generator. Given a
// Butcher tableau (weights) and the RK wiring flags, produce a DslSource whose
// weights are declared as scalar params (baked by the caller with precision-
// correct literals via `baked_weights`). The result runs through the normal
// emitter pipeline, so the summation kernel gets the same skeleton, Arguments
// ABI and bake machinery as a hand-written kernel. AOT shape mirrored:
// kernel_summation.cuh `runge_sum_to_input_k` / `runge_add_to_input_k` /
// `runge_sum_to_error`.
//
// Flavors:
//   SumToInput   out[i] = in[i] + dt * sum(w_k * k[i + k*stage_stride])
//   AddToInput   io[i]  +=     dt * sum(...)        (io readwrite, in-place)
//   Error        rk_error[i] =[+=] abs2(dt * sum(...))
// `complex_dt` applies the step as -i*dt (cmi_conjugate(dt * res) — bitwise the
// thrust `complex(0, -dt) * res` the AOT uses). `include_dw` adds the
// stochastic noise term (non-reservoir: sqrt(gamma_c/(4*dV)); reservoir:
// sqrt((R*reservoir_plus + gamma_c)/(4*dV))). The dw term and the real/complex
// mixing it needs use the prelude ops added in subplan 13.

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

enum class SummationMode { SumToInput, AddToInput, Error };

struct SummationOptions {
    std::vector<double> weights;   // Butcher coefficients; w_k multiplies K-stage k
    SummationMode mode = SummationMode::SumToInput;
    bool complex_dt = false;
    bool include_dw = false;
    bool include_reservoir = false;
    bool reset = true;             // Error mode only: overwrite (true) or accumulate (false)
    // Declared type range for the K-stage/in/out buffers (complex or real).
    // Scalar params (dt, weights, dw coefficients) are derived from this via
    // the real-projected types so buffer and scalars always resolve to the
    // same precision under any ceiling (prelude ops require matching T).
    std::vector<VectorType> buffer_types = { VectorType::Complex32, VectorType::Complex64 };
};

struct SummationSpec {
    DslSource source;                                  // metadata + body (weights named w0..wN-1)
    std::map<std::string, std::string> baked_weights;  // wN -> "1.6666666666666667e-01lf" (merge into EmitConfig.bake_set)
};

// Build the summation kernel source. Throws std::runtime_error on empty
// weights / buffer_types.
SummationSpec emitSummationSource( const SummationOptions& opts );

} // namespace PHOENIX::DSL
