#pragma once

/**
 * @file summation_emitter.hpp
 * @brief The "solver -> summation kernel" generator.
 *
 * Produces a DslSource from a Butcher tableau and the RK wiring flags, with the
 * weights declared as scalar params the caller bakes. The result runs through the
 * normal emitter pipeline, so the summation kernel gets the same skeleton,
 * Arguments ABI and bake machinery as a hand-written one.
 *
 * Flavors:
 *   SumToInput   out[i] = in[i] + dt * sum(w_k * k[i + k*stage_stride])
 *   AddToInput   io[i]  +=     dt * sum(...)        (io readwrite, in-place)
 *   Error        rk_error[i] = cabs2(dt * sum(...)), or accumulated onto rk_error[i] unless `reset`
 * `complex_dt` applies the step as -i*dt (cmi_conjugate(dt * res)).
 *
 * Equation-specific non-RK terms come from the system document's
 * `-- Summation Hook --`, injected after the weighted K-sum and dt update; this
 * emitter knows nothing about stochastic noise, reservoirs or GP names.
 */

#include <map>
#include <string>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Which update the summation kernel performs.
 */
enum class SummationMode { SumToInput, AddToInput, Error };

inline constexpr int kSummationElementsPerThread = 2; ///< Elements each thread processes in a summation kernel. The kernels are pure element-wise, so processing several elements per thread has no boundary subtlety: the body maps a flat domain index to `i` itself and the arithmetic per element is unchanged, so the result is bit-identical. The emitter (which bakes PHOENIX_EPT and emits the loop) and the dispatcher (which sizes the launch) both read this constant, so the two can never disagree.

/**
 * @brief One extra matrix or scalar the summation hook references.
 *
 * Already resolved to its emitted binding name (`in(n)` -> "in_n"; a bare `dW`
 * stays "dW").
 */
struct SummationHookBinding {
    std::string name;              ///< emitted binding name.
    std::vector<VectorType> types; ///< accepted types, highest first.
};

/**
 * @brief Options for emitSummationSource().
 */
struct SummationOptions {
    std::vector<double> weights;   ///< Butcher coefficients; w_k multiplies K-stage k
    SummationMode mode = SummationMode::SumToInput; ///< which update the kernel performs.
    bool complex_dt = false;       ///< apply the step as -i*dt.
    bool reset = true;             ///< Error mode only: overwrite (true) or accumulate (false)
    int elements_per_thread = 1; ///< Elements per thread (see kSummationElementsPerThread). 1 keeps the classic one-element body; >1 emits the flat-index loop over the vectorized prologue.
    std::vector<VectorType> buffer_types = { VectorType::Complex32, VectorType::Complex64 }; ///< Declared type range for the K-stage/in/out buffers (complex or real). Scalar params (dt, weights, dw coefficients) are derived from this via the real-projected types so buffer and scalars always resolve to the same precision under any ceiling (prelude ops require matching T).

    std::string hook_body; ///< A verbatim DSL fragment appended after the dt update. It uses `in()`/`out()` accessors against state matrices plus bare auxiliary names. `hook_target` is the state component this kernel writes: statements assigning `out(<target>)` are selected, and that accessor is bound to the kernel's own output (`out` for SumToInput, `io` for AddToInput); `in(<target>)` binds to the kernel's input and `in(<other>)` to an extra `in_<other>` input. Empty `hook_body` means no hook. The body may carry `#if`/`#else`/`#endif` directives, and the selection preserves their structure. `hook_inputs`/`hook_scalars` are the extra bindings the hook references, already resolved and typed.
    std::string hook_target;       ///< state component the hook writes.
    std::vector<SummationHookBinding> hook_inputs;  ///< extra matrix bindings the hook references.
    std::vector<SummationHookBinding> hook_scalars; ///< extra scalar bindings the hook references.
};

/**
 * @brief The generated summation kernel source plus its baked weight literals.
 */
struct SummationSpec {
    DslSource source;                                 ///< metadata + body (weights named w0..wN-1)
    std::map<std::string, std::string> baked_weights; ///< wN -> literal (merge into EmitConfig.bake_set)
};

/**
 * @brief Builds the summation kernel source for @p opts.
 * @param[in] opts [const SummationOptions&] Weights, update mode, precision types and optional hook.
 * @throws std::runtime_error When @p opts has no weights or no buffer types, or the hook writes an output other than its target.
 * @return [SummationSpec] The generated source and the weight literals to bake.
 * @note The hook's extra matrices and scalars are declared as inputs only when the hook
 *       contributes to this kernel, so an untouched component carries no extra signature.
 */
SummationSpec emitSummationSource( const SummationOptions& opts );

/**
 * @brief Selects the summation-hook statements that assign `out(<target>)`,
 *        preserving their `#if`/`#else`/`#endif` structure.
 *
 * The same selection rules the summation emitter applies internally, so a
 * generator that inlines the hook into another kernel (the fused RK emitter)
 * slices it identically. Empty when nothing assigns @p target.
 * @param[in] body [const std::string&] Hook body, possibly spanning several outputs.
 * @param[in] target [const std::string&] State component whose `out(<target>)` statements are kept.
 * @return [std::string] The kept statements with their preprocessor structure, or empty when none assign @p target.
 */
std::string sliceSummationHook( const std::string& body, const std::string& target );

}
