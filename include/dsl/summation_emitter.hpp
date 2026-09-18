#pragma once

// The "solver -> summation kernel" generator. Given a Butcher tableau (weights)
// and the RK wiring flags, produce a DslSource whose weights are declared as
// scalar params (baked by the caller with precision-correct literals via
// `baked_weights`). The result runs through the normal emitter pipeline, so the
// summation kernel gets the same skeleton, Arguments ABI and bake machinery as
// a hand-written kernel.
//
// Flavors:
//   SumToInput   out[i] = in[i] + dt * sum(w_k * k[i + k*stage_stride])
//   AddToInput   io[i]  +=     dt * sum(...)        (io readwrite, in-place)
//   Error        rk_error[i] =[+=] abs2(dt * sum(...))
// `complex_dt` applies the step as -i*dt (cmi_conjugate(dt * res) — bitwise the
// thrust `complex(0, -dt) * res` the AOT uses).
//
// C1 subplan 07: equation-specific non-RK terms are no longer hard-coded here.
// The system document's `-- Summation Hook --` (a verbatim DSL fragment using
// `in()`/`out()` accessors) is injected after the weighted K-sum / dt update.
// The GP Langevin term that used to live in `dwTerm()` is now that hook; the
// emitter knows nothing about stochastic noise, reservoirs or GP names.

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

enum class SummationMode { SumToInput, AddToInput, Error };

// Elements each thread processes in a summation kernel. The summation kernels
// are pure element-wise (no neighbours), so processing several elements per
// thread is free of any boundary subtlety: the body maps a flat domain index to
// `i` itself and the arithmetic per element is unchanged, so the result is
// bit-identical. 2 is the chosen width (the launch is halved, the per-element
// index cost is amortized, and each thread has two independent memory streams).
//
// Both the emitter (which bakes PHOENIX_EPT and emits the loop) and the
// dispatcher (which sizes the launch) read this one constant, so the two can
// never disagree.
inline constexpr int kSummationElementsPerThread = 2;

// One extra matrix or scalar the summation hook references, already resolved to
// its emitted binding name (`in(n)` -> "in_n"; a bare `dW` stays "dW").
struct SummationHookBinding {
    std::string name;
    std::vector<VectorType> types; // highest-first
};

struct SummationOptions {
    std::vector<double> weights;   // Butcher coefficients; w_k multiplies K-stage k
    SummationMode mode = SummationMode::SumToInput;
    bool complex_dt = false;
    bool reset = true;             // Error mode only: overwrite (true) or accumulate (false)
    // Elements per thread (see kSummationElementsPerThread). 1 keeps the classic
    // one-element body; >1 emits the flat-index loop over the vectorized prologue.
    int elements_per_thread = 1;
    // Declared type range for the K-stage/in/out buffers (complex or real).
    // Scalar params (dt, weights, dw coefficients) are derived from this via
    // the real-projected types so buffer and scalars always resolve to the
    // same precision under any ceiling (prelude ops require matching T).
    std::vector<VectorType> buffer_types = { VectorType::Complex32, VectorType::Complex64 };

    // ---- C1 subplan 07: system summation hook ----
    //
    // A verbatim DSL fragment appended after the dt update. It uses `in()`/
    // `out()` accessors against state matrices plus bare auxiliary names.
    // `hook_target` is the state component this kernel writes: statements that
    // assign `out(<target>)` are selected, and that accessor is bound to the
    // kernel's own output (`out` for SumToInput, `io` for AddToInput);
    // `in(<target>)` binds to the kernel's input and `in(<other>)` to an extra
    // `in_<other>` input. Empty `hook_body` = no hook (pre-change behaviour).
    //
    // The body may carry `#if`/`#else`/`#endif` directives (e.g. the GP hook
    // gates the reservoir read and the whole term on the baked feature flags);
    // selection preserves the directive structure. `hook_inputs`/`hook_scalars`
    // are the extra bindings the hook references, already resolved and typed.
    std::string hook_body;
    std::string hook_target;
    std::vector<SummationHookBinding> hook_inputs;
    std::vector<SummationHookBinding> hook_scalars;
};

struct SummationSpec {
    DslSource source;                                  // metadata + body (weights named w0..wN-1)
    std::map<std::string, std::string> baked_weights;  // wN -> "1.6666666666666667e-01lf" (merge into EmitConfig.bake_set)
};

// Build the summation kernel source. Throws std::runtime_error on empty
// weights / buffer_types.
SummationSpec emitSummationSource( const SummationOptions& opts );

} // namespace PHOENIX::DSL
