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
 * JitConfig (--jit), AutotuneConfig (--autotune) and DebugConfig (--jit debug kernels)
 * — plus a read-only view of the six STRUCTURAL parameters (--N --L --solver
 * --boundary -tetm -dense), which the Parameters window filters out.
 *
 * Three kinds of control live here and they are NOT interchangeable:
 *
 *   1. Live under ScopedSolverPause alone: the JIT stall policy and every
 *      AutotuneConfig field, which only the solver thread reads.
 *   2. Live, but additionally needing a plan re-record: DebugConfig::dump_kernels
 *      (ScopedSolverPause + Dispatcher::invalidate()).
 *   3. Not live at all: JitConfig::workers/cache_dir/prewarm/no_cache/
 *      always_recompile are consumed once, when the KernelRuntime is constructed.
 *      They are rendered DISABLED with a [restart] badge, and their values ride the
 *      staged runstring on the Structural tab.
 * @warning DebugConfig::filter and ::path are std::strings read by a COMPILE WORKER
 * thread, which ScopedSolverPause does not park. Those two inputs are gated on
 * KernelRuntime::compileQueueIdle().
 */
class DeveloperWindow {
   public:
    bool open = false; ///< whether the window is open

    /**
     * @brief Draws the tab bar of the developer window.
     * The ImGui id stays "Developer##dev" because users' imgui.ini dock layouts
     * reference it.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void render( GuiContext& ctx );

    /**
     * @brief The window's tabs (label + body), in display order. The single source of
     * truth: render() draws them via tabBar(), and buildWindowTable() reads the labels
     * from the same call, so every tab is automatically a screenshot candidate.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     * @return [std::vector<TabPage>] Tab pages in display order.
     */
    std::vector<TabPage> tabs( GuiContext& ctx );

   private:
    /**
     * @brief Draws the JIT stall policy, the reporting toggle and the fixed settings.
     * The segment labels follow JitConfig::Stall's order (No, Always, After), which is
     * why the index casts straight to the enum. The startup-only fields are consumed
     * once in KernelRuntime's constructor, so they are shown disabled with a restart
     * badge instead of being offered as working controls. `verbose` is deliberately
     * not gated like the debug strings: a torn read only mislabels one compile's log
     * line, and pausing the solver would not park the compile workers anyway.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderJitTab( GuiContext& ctx );
    /**
     * @brief Draws the autotune sweep settings, the report path and the shape in force.
     * Settings apply to the next run: the sweep runs during solver initialization,
     * before the first step. There is no "Run now" because the tuner picks the subgrid
     * layout as well as the block size, and every matrix is already allocated against
     * the current layout, so applying one mid-run would be a re-allocation rather than
     * a plan re-record.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderAutotuneTab( GuiContext& ctx );
    /**
     * @brief Draws the dump switches, the filter/path editors and the dump actions.
     * Dumping happens on the compile path, once per distinct kernel, so a run whose
     * kernels are all cached produces no files until something forces a fresh build
     * (a `-bake` edit, a new feature flag, a geometry change). The three dump bools are
     * read by the compile workers as well, and a torn read can only make one compile
     * dump or not dump; the two strings are a real tear, so they are gated on the
     * runtime's own compileQueueIdle() answer. Enabling dumping re-records the plan,
     * since the gate sits on the compile path.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderDebugTab( GuiContext& ctx );
    /**
     * @brief Draws the read-only live values against the staged runstring values.
     * The staging map is shared with the Setup window, so a value staged here is what
     * the next Launch uses and vice versa. The live column comes from the descriptor's
     * own renderer, the same one `--help` prints, so the two cannot disagree. The
     * runstring is composed by substituting structural lines into the live runstring
     * rather than by editing a copy of SystemParameters, which keeps toRunstring() the
     * single serializer and leaves the live system untouched.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderStructuralTab( GuiContext& ctx );
    /**
     * @brief Draws the async matrix read pool and the frame-cache budget.
     * The read pool is GUI-side state the solver never touches, so these edits need no
     * solver pause. The thread count only takes effect while the pool is unspawned,
     * since it is fixed once the History viewer asks for its first frame.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderFileIoTab( GuiContext& ctx );
    /**
     * @brief Draws the "capture every window and tab" action and its status line.
     * The capture runs off the GUI frame (offscreen frame-to-texture) so the writes
     * happen at the frame boundary; the set of windows and tabs is the dispatch table,
     * not a list kept here, and closed windows are opened for the shot and closed
     * again afterwards.
     * @param[in,out] ctx [GuiContext&] GUI context shared by all windows.
     */
    void renderScreenshotTab( GuiContext& ctx );

    char debug_filter_[128] = {};   ///< Debug tab edit buffers, seeded once from the live config. @note These are the GUI's own copies; the commit into sys.jit.debug.* happens only while the compile queue is idle (see the class comment).
    char debug_path_[512]   = {};   ///< debug output path edit buffer
    bool debug_synced_      = false; ///< whether the buffers were seeded
    std::string debug_status_;      ///< debug tab status line

    char autotune_path_[512] = {};   ///< autotune report path edit buffer
    bool autotune_synced_    = false; ///< whether the buffer was seeded
    int  new_block_size_     = 256;  ///< "add block size" spinner

    std::vector<char> runstring_buf_; ///< Structural tab: the staging map itself lives in the SetupModel owned by GuiApp and reached through GuiContext, so this tab and the Setup window edit the same values. @note Nothing staged is ever applied to the running solver; it only feeds the generated runstring. These members back the read-only InputTextMultiline.
    std::string       runstring_cache_; ///< Text last generated for the runstring buffer; the buffer is refilled only when the text changes.

    std::string screenshot_status_; ///< Screenshot tab: feedback from the last "Capture all" click.
};

}

#endif
