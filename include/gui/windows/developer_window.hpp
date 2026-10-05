#pragma once

/**
 * @file developer_window.hpp
 * @brief "Developer" window: JIT/autotune/debug config and structural parameters.
 */

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>

#include "gui/core/window_frame.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

/**
 * @brief "Developer" window: the GUI surface for the three run-mode configs —
 *        JitConfig (--jit), AutotuneConfig (--autotune) and DebugConfig
 *        (--jit debug kernels) — plus a read-only view of the six STRUCTURAL
 *        parameters (--N --L --solver --boundary -tetm -dense), which the
 *        Parameters window filters out because they cannot be applied to a
 *        running solver at all.
 *
 * Three different kinds of control live here and they are NOT interchangeable:
 *
 *   1. Live, safe under ScopedSolverPause alone: the JIT stall policy and every
 *      AutotuneConfig field. Only the solver thread reads them.
 *   2. Live, but additionally needing a plan re-record: DebugConfig::dump_kernels
 *      (ScopedSolverPause + Dispatcher::invalidate()).
 *   3. Not live at all: JitConfig::workers/cache_dir/prewarm/no_cache/
 *      always_recompile are consumed once, when the KernelRuntime is
 *      constructed. They are rendered DISABLED with a [restart] badge rather
 *      than as controls that silently do nothing, and their values ride the
 *      staged runstring on the Structural tab.
 *
 * A fourth hazard is specific to this window: DebugConfig::filter and
 * DebugConfig::path are std::strings read by a COMPILE WORKER thread, which
 * ScopedSolverPause does not park. Those two inputs are gated on
 * KernelRuntime::compileQueueIdle().
 */
class DeveloperWindow {
   public:
    bool open = false; ///< whether the window is open

    /** @brief Render the Developer window body. */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body), in display order.
     *
     * The single source of truth: render() draws them via tabBar(), and
     * buildWindowTable() reads the labels from the same call, so every tab is
     * automatically a screenshot candidate.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

   private:
    /** @brief Render the JIT tab. */
    void renderJitTab( GuiContext& ctx );
    /** @brief Render the Autotune tab. */
    void renderAutotuneTab( GuiContext& ctx );
    /** @brief Render the Debug tab. */
    void renderDebugTab( GuiContext& ctx );
    /** @brief Render the Structural tab. */
    void renderStructuralTab( GuiContext& ctx );
    /** @brief Render the File I/O tab. */
    void renderFileIoTab( GuiContext& ctx );
    /** @brief Render the Screenshot tab. */
    void renderScreenshotTab( GuiContext& ctx );

    /**
     * @brief Debug tab: edit buffers, seeded once from the live config. They are the
     *        GUI's own copies; the commit into sys.jit.debug.* happens only while the
     *        compile queue is idle (see the class comment).
     */
    char debug_filter_[128] = {};   ///< kernel filter glob edit buffer
    char debug_path_[512]   = {};   ///< debug output path edit buffer
    bool debug_synced_      = false; ///< whether the buffers were seeded
    std::string debug_status_;      ///< debug tab status line

    /** @brief Autotune tab. */
    char autotune_path_[512] = {};   ///< autotune report path edit buffer
    bool autotune_synced_    = false; ///< whether the buffer was seeded
    int  new_block_size_     = 256;  ///< "add block size" spinner

    /**
     * @brief Structural tab: the staging map itself lives in the SetupModel owned by
     *        GuiApp and reached through GuiContext, so this tab and the Setup window
     *        edit the same values. Nothing staged is ever applied to the running
     *        solver; it only feeds the generated runstring.
     *
     *        Backing store for the read-only InputTextMultiline showing that runstring.
     */
    std::vector<char> runstring_buf_;
    std::string       runstring_cache_;

    /**
     * @brief Screenshot tab: feedback from the last "Capture all" click (overwritten on
     *        the next one).
     */
    std::string screenshot_status_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
