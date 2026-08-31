#pragma once

#ifdef SFML_RENDER

#include <map>
#include <string>
#include <vector>

namespace PHOENIX::Gui {

struct GuiContext;

// "Developer" window: the GUI surface for the three run-mode configs that had
// none — JitConfig (--jit), AutotuneConfig (--autotune) and DebugConfig
// (--debug kernels) — plus a read-only view of the six STRUCTURAL parameters
// (--N --L --subgrids --boundary -tetm -dense), which the Parameters window
// filters out because they cannot be applied to a running solver at all.
//
// Three different kinds of control live here and they are NOT interchangeable:
//
//   1. Live, safe under ScopedSolverPause alone: the JIT stall policy and every
//      AutotuneConfig field. Only the solver thread reads them.
//   2. Live, but additionally needing a plan re-record: DebugConfig::dump_kernels
//      (ScopedSolverPause + Dispatcher::invalidate()).
//   3. Not live at all: JitConfig::workers/cache_dir/prewarm/no_cache/
//      always_recompile are consumed once, when the KernelRuntime is
//      constructed. They are rendered DISABLED with a [restart] badge rather
//      than as controls that silently do nothing, and their values ride the
//      staged runstring on the Structural tab.
//
// A fourth hazard is specific to this window: DebugConfig::filter and
// DebugConfig::path are std::strings read by a COMPILE WORKER thread, which
// ScopedSolverPause does not park. Those two inputs are gated on
// KernelRuntime::compileQueueIdle().
class DeveloperWindow {
   public:
    bool open = false;

    void render( GuiContext& ctx );

   private:
    void renderJitTab( GuiContext& ctx );
    void renderAutotuneTab( GuiContext& ctx );
    void renderDebugTab( GuiContext& ctx );
    void renderStructuralTab( GuiContext& ctx );
    void renderFileIoTab( GuiContext& ctx );
    void renderScreenshotTab( GuiContext& ctx );

    // ---- Debug tab ---------------------------------------------------- //
    // Edit buffers, seeded once from the live config. They are the GUI's own
    // copies; the commit into sys.debug.* happens only while the compile queue
    // is idle (see the class comment).
    char debug_filter_[128] = {};
    char debug_path_[512]   = {};
    bool debug_synced_      = false;
    std::string debug_status_;

    // ---- Autotune tab ------------------------------------------------- //
    char autotune_path_[512] = {};
    bool autotune_synced_    = false;
    int  new_block_size_     = 256; // "add block size" spinner

    // ---- Structural tab ----------------------------------------------- //
    // The staging map itself now lives in the SetupModel owned by GuiApp and
    // reached through GuiContext, so this tab and the Setup window edit the same
    // values. Nothing staged is ever applied to the running solver; it only
    // feeds the generated runstring.
    //
    // Backing store for the read-only InputTextMultiline showing that runstring.
    std::vector<char> runstring_buf_;
    std::string       runstring_cache_;

    // ---- Screenshot tab ------------------------------------------------- //
    // Feedback from the last "Capture all" click (overwritten on the next one).
    std::string screenshot_status_;
};

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
