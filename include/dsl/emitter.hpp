#pragma once

/**
 * @file emitter.hpp
 * @brief Kernel emitter: parse -> resolve/substitute -> skeleton -> a complete
 *        `DslKernel` (emitted Slang source plus the introspectable binding/param
 *        records the JIT launcher and DeviceArguments consume), and the text
 *        debug report.
 */

#include <string>

#include "dsl/kernel_format.hpp"
#include "dsl/skeleton.hpp"
#include "dsl/substitution.hpp"

namespace PHOENIX::DSL {

/**
 * @brief Emit a kernel from an already-parsed metadata model.
 * @param src      parsed DSL metadata (see parseDslSource()).
 * @param cfg      emission configuration (kernel name, ceiling, geometry, bake set, flags).
 * @param backend  codegen target; only CUDA is implemented.
 * @return the emitted kernel: Slang source plus its binding/param records.
 */
DslKernel emitKernel( const DslSource& src, const EmitConfig& cfg,
                      SkeletonBackend backend = SkeletonBackend::CUDA );

/**
 * @brief Emit a kernel from raw DSL source text, parsing it first.
 * @param source_text  the DSL kernel text.
 * @param name         logical name used in parse error messages.
 * @param cfg          emission configuration; the kernel entry name comes from `cfg.kernel_name`.
 * @param backend      codegen target; only CUDA is implemented.
 */
DslKernel emitKernel( const std::string& source_text, const std::string& name,
                      const EmitConfig& cfg, SkeletonBackend backend = SkeletonBackend::CUDA );

/**
 * @brief Render the text debug report for an emitted kernel.
 *
 * Contains the precision profile, each name's declared -> selected -> vector
 * index or baked literal, the bake set and the full emitted source
 * pre-compilation.
 */
std::string debugReport( const DslKernel& kernel );

/**
 * @brief Whether a body references @p token once the baked `#if` blocks are
 *        resolved against @p flags.
 *
 * The usage analysis emitKernel() runs internally, exposed for generators that
 * must know which declarations a body really touches under the baked flags —
 * notably the fused emitter, which decides from this which state components
 * need groupshared tiles. Unknown flag symbols are false (C preprocessor
 * semantics); the token match is whole-identifier (so `in_psi` does not match
 * `in_psi_plus`).
 */
bool bodyMentions( const std::string& body, const std::map<std::string, std::string>& flags,
                   const std::string& token );

} // namespace PHOENIX::DSL
