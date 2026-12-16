#pragma once

/**
 * @file kernel_debug_dump.hpp
 * @brief The `--jit debug` dumps of generated kernels: Slang source, the backend intermediate and assembly.
 *
 * Backend-neutral: the backend renders the intermediate and the assembly text, this class only
 * decides whether a kernel is selected and writes the files.
 */

#include <atomic>
#include <string>
#include <vector>

#include "backend/kernel_key.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX {

class Solver;

/**
 * @brief One backend-assembly artifact produced at compile time for
 * `--jit debug asm`: the file extension (".ptx", ".sass", ".spvasm") and the
 * text to write. Built by the backend, which owns the disassembler.
 */
struct KernelAsmArtifact {
    std::string ext;  ///< file extension, including the leading dot
    std::string text; ///< the assembly text
};

/**
 * @brief Writes the `--jit debug` dump files for the kernels that match the debug filter.
 *
 * The dumps are called on the compile path only, so each distinct kernel is dumped at most once.
 * `.slang` and `index.txt` are written per distinct kernel either way, but the backend
 * intermediate (`.cu`) and the assembly (`.ptx`, `.sass`, `.spvasm`) exist only when the kernel is
 * actually compiled; warnWarmCacheOnce() tells the user so instead of silently producing a
 * partial dump.
 */
class KernelDebugDump {
   public:
    /**
     * @brief Binds the dumper to the solver whose DebugConfig and output path it reads.
     * @param[in,out] solver [Solver&] The solver owning the system parameters; must outlive the dumper.
     */
    explicit KernelDebugDump( Solver& solver );

    /**
     * @brief Writes `<dir>/<family>_<stage>_<entry>_<hash>.slang` and an index.txt line back to the cache key.
     * The stem keys on the codegen identity AND the emitted-source hash, because a cached and a
     * device-inline variant of one slot share a cache key but emit different source, and both must be
     * dumped without overwriting. The source is written with no added header so the file is
     * byte-identical to what slangc is handed. Nothing is written when the kernel is not selected.
     * @param[in] key [const KernelKey&] The codegen identity of the kernel.
     * @param[in] key_str [const std::string&] The string recorded next to the file name in index.txt.
     * @param[in] meta [const DSL::DslKernel&] The emitted kernel whose source is written.
     */
    void dumpSource( const KernelKey& key, const std::string& key_str, const DSL::DslKernel& meta ) const;

    /**
     * @brief Writes the backend's low-level intermediate, which is what the device compiler sees.
     * On CUDA that is slangc's CUDA C++ translation; the CLI keyword stays `cuda` and the file is
     * written verbatim, so the extension follows that case. The stem matches dumpSource(), so the
     * .cu sits beside the .slang it came from.
     * @param[in] key [const KernelKey&] The codegen identity of the kernel.
     * @param[in] meta [const DSL::DslKernel&] The emitted kernel the intermediate came from.
     * @param[in] aux_source [const std::string&] The intermediate text; empty produces nothing.
     */
    void dumpCuda( const KernelKey& key, const DSL::DslKernel& meta, const std::string& aux_source ) const;

    /**
     * @brief Dumps the backend assembly (`--jit debug asm`): one file per artifact.
     * The backend renders the text (it owns the disassembler); this only writes it. Empty
     * artifacts, and every artifact on a disk-cache hit where no compile happened, produce nothing.
     * @param[in] key [const KernelKey&] The codegen identity of the kernel.
     * @param[in] meta [const DSL::DslKernel&] The emitted kernel the assembly came from.
     * @param[in] artifacts [const std::vector<KernelAsmArtifact>&] The rendered assembly files.
     */
    void dumpAsm( const KernelKey& key, const DSL::DslKernel& meta,
                  const std::vector<KernelAsmArtifact>& artifacts ) const;

    /**
     * @brief Warns once per run that a debug dump was suppressed by a JIT disk-cache hit.
     * The warning names the workaround instead of silently producing a partial dump or forcing a
     * recompile.
     */
    void warnWarmCacheOnce() const;

   private:
    /**
     * @brief The directory the dumps are written to.
     * @return [std::string] The `--jit debug` path with a trailing separator appended when it has none,
     *         or `<output>/debug/kernels/` when none was given.
     */
    std::string directory() const;

    /**
     * @brief Whether this kernel matches the `--jit debug` glob filter.
     * The filter is matched against the family name as well as the generated entry name, which
     * carries a content hash the user cannot predict.
     * @param[in] key [const KernelKey&] The codegen identity of the kernel.
     * @param[in] meta [const DSL::DslKernel&] The emitted kernel, for its entry name.
     * @return [bool] False when kernel dumping is off.
     */
    bool selects( const KernelKey& key, const DSL::DslKernel& meta ) const;

    Solver& solver_; ///< The solver whose system parameters carry the debug configuration.
    mutable std::atomic<bool> warned_{ false }; ///< One-shot latch for warnWarmCacheOnce().
};

}
