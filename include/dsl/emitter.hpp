#pragma once

/**
 * @file emitter.hpp
 * @brief Kernel emitter: DSL source text to a complete `DslKernel`.
 *
 * Owns the resolve, substitute and skeleton stages and the text debug report.
 */

#include <map>
#include <string>

#include "dsl/kernel_format.hpp"
#include "dsl/skeleton.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Emits a kernel from an already-parsed metadata model.
 * Envelope injection rewrites `<slot>[...]` reads and runs before binding resolution,
 * because it changes the body the bindings are resolved against; an empty `env_slots`
 * leaves the output byte-identical to the cached path. With `cfg.stage_time` the time
 * scalar `t` is then rewritten to the stage time `(t + w * dt)`, after the injection so the
 * envelope calls it created are covered too (see applyStageTime()). Usage analysis then merges the
 * backend target defines with the feature flags, so it sees the same branch the
 * compiler will.
 * @param[in] src [const DslSource&] Parsed DSL metadata and body; must not be empty.
 * @param[in] cfg [const EmitConfig&] Emission configuration: kernel name, ceiling, geometry, bake set, flags.
 * @param[in] backend [SkeletonBackend] Codegen target; only CUDA is implemented.
 * @throws std::runtime_error When @p src is empty, when `cfg.kernel_name` is empty, or when binding resolution or envelope injection rejects the source.
 * @return [DslKernel] The emitted kernel: Slang source plus its binding and param records.
 */
DslKernel emitKernel( const DslSource& src, const EmitConfig& cfg,
                      SkeletonBackend backend = SkeletonBackend::CUDA );

/**
 * @brief Emits a kernel from raw DSL source text, parsing it first.
 * @param[in] source_text [const std::string&] DSL source text including its metadata header.
 * @param[in] name [const std::string&] Logical name used in parse error messages; the entry point name
 *        comes from `cfg.kernel_name`.
 * @param[in] cfg [const EmitConfig&] Emission configuration: kernel name, ceiling, geometry, bake set, flags; its type aliases are used while parsing.
 * @param[in] backend [SkeletonBackend] Codegen target; only CUDA is implemented.
 * @return [DslKernel] The emitted kernel; throws as the parsed-source overload does, plus parse errors.
 */
DslKernel emitKernel( const std::string& source_text, const std::string& name,
                      const EmitConfig& cfg, SkeletonBackend backend = SkeletonBackend::CUDA );

/**
 * @brief Renders the text debug report for an emitted kernel.
 *
 * Holds the precision profile, each name's declared, selected and vector index
 * or baked literal, the bake set, and the emitted source pre-compilation.
 * @param[in] kernel [const DslKernel&] Kernel previously returned by emitKernel().
 * @return [std::string] Multi-line text report.
 */
std::string debugReport( const DslKernel& kernel );

/**
 * @brief Rewrites @p body with its `#if` / `#elif` / `#else` / `#endif` blocks resolved.
 * This cannot be left to the downstream compiler: the flags are emitted as
 * `#define PHOENIX_USE_* 0|1`, so disabled text is still present in the emitted source
 * and only disappears inside slangc/NVRTC, while usage analysis has to know what the
 * kernel really touches. Only a bare symbol condition per branch is supported — no
 * expressions — which is all the bodies use and what makes the backend-specialised
 * `#if ... #elif ... #else` sections work.
 * @param[in] body [const std::string&] Kernel body possibly containing preprocessor blocks.
 * @param[in] flags [const std::map<std::string, std::string>&] Baked flag values; an unknown symbol reads as false.
 * @return [std::string] The body containing only the branches that survive.
 */
std::string resolveFlagBlocks( const std::string& body,
                               const std::map<std::string, std::string>& flags );

/**
 * @brief Whether @p body references @p token with the baked `#if` blocks
 *        resolved against @p flags.
 * Unknown flag symbols read as false, per C preprocessor semantics, and matching
 * is whole-identifier so `in_psi` does not match `in_psi_plus`. The fused emitter
 * uses this to decide which state components are active.
 * @param[in] body [const std::string&] Kernel body text.
 * @param[in] flags [const std::map<std::string, std::string>&] Baked feature flag values; an unset or "0" or empty flag reads as false.
 * @param[in] token [const std::string&] Identifier to look for.
 * @return [bool] True when @p token appears as a whole identifier in a live branch of @p body.
 */
bool bodyMentions( const std::string& body, const std::map<std::string, std::string>& flags,
                   const std::string& token );

}
