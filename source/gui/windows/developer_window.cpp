#ifdef SFML_RENDER

#include "gui/windows/developer_window.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>
#include "imgui.h"
#include "nfd.h"
#include "backend/dispatcher.hpp"
#include "backend/kernel_runtime.hpp"
#include "dsl/jit_cache.hpp"
#include "solver/solver.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_dispatch.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Marks a control whose value cannot take effect in this process. Used for the
// six structural parameters and for the JitConfig fields that the KernelRuntime
// consumes once, in its constructor.
void restartBadge() {
    ImGui::SameLine();
    ImGui::TextColored( Theme::warning(), "[restart]" );
}

// NFD folder picker into a fixed char buffer. Returns true when the user picked
// one.
bool pickFolderInto( char* buf, size_t cap ) {
    nfdchar_t* out = nullptr;
    if ( NFD_PickFolder( &out, nullptr ) != NFD_OKAY ) return false;
    std::strncpy( buf, out, cap - 1 );
    buf[cap - 1] = '\0';
    NFD_FreePath( out );
    return true;
}

// Best-effort "reveal this directory in the OS file browser". Deliberately not
// promoted to a shared widget: this is the only place in the GUI that wants it,
// and it is a convenience — a failure is silent and costs nothing.
void openInFileBrowser( const std::string& dir ) {
    if ( dir.empty() ) return;
#if defined( _WIN32 )
    const std::string cmd = "start \"\" \"" + dir + "\"";
#elif defined( __APPLE__ )
    const std::string cmd = "open \"" + dir + "\"";
#else
    const std::string cmd = "xdg-open \"" + dir + "\"";
#endif
    std::system( cmd.c_str() );
}

// Where --debug kernels writes. Mirrors KernelRuntime::debugDumpDir(), which is
// private; if that convention ever changes, this is the one place to follow it.
std::string debugDumpDirFor( SystemParameters& sys ) {
    return sys.jit.debug.path.empty() ? sys.filehandler.outputPath + "debug/kernels/" : sys.jit.debug.path;
}

} // namespace

void DeveloperWindow::render( GuiContext& ctx ) {
    if ( !open ) return;

    ImGui::SetNextWindowSize( ImVec2( 760, 600 ), ImGuiCond_FirstUseEver );
    // Users' imgui.ini dock layouts reference this window ID, so it stays
    // "Developer##dev" whatever the contents.
    if ( !beginWindow( ctx, "Developer##dev", &open ) ) {
        endWindow();
        return;
    }

    tabBar( ctx, "##dev_tabs", tabs( ctx ) );

    endWindow();
}

std::vector<TabPage> DeveloperWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "JIT",        [this]( GuiContext& c ) { renderJitTab( c ); } },
        { "Autotune",   [this]( GuiContext& c ) { renderAutotuneTab( c ); } },
        { "Debug",      [this]( GuiContext& c ) { renderDebugTab( c ); } },
        { "Structural", [this]( GuiContext& c ) { renderStructuralTab( c ); } },
        { "File I/O",   [this]( GuiContext& c ) { renderFileIoTab( c ); } },
        { "Screenshot", [this]( GuiContext& c ) { renderScreenshotTab( c ); } },
    };
}

void DeveloperWindow::renderJitTab( GuiContext& ctx ) {
    auto& sys = ctx.system();
    auto& jit = sys.jit;

    ImGui::TextDisabled( "What the solver does while a kernel recompiles." );
    attachTooltip( "Recompiles during a run only happen with -bake: a baked value edit changes the\n"
                   "emitted source, so the kernel it was baked into must be rebuilt. The first\n"
                   "compile of a kernel has no previous variant and always blocks, in every mode." );

    // --- group bodies -------------------------------------------------------
    auto body_stall = [&]() {
        // JitConfig::Stall is { No, Always, After } in that order, which is the
        // order these labels are in — the cast below relies on it.
        {
            // The segment labels carry their own "##" ids rather than relying on the
            // bare words being unique.
            static const SegmentItem kStallItems[] = { { "No##jit_stall_no", Theme::accent() },
                                                       { "Always##jit_stall_always", Theme::accent() },
                                                       { "After##jit_stall_after", Theme::accent() } };
            int idx = (int)jit.stall;
            if ( segmentedSingle( "##jit_stall", kStallItems, 3, idx ) ) {
                // Read by the solver thread only (compileKernel / installReadyKernels),
                // so parking the solver is the whole requirement here.
                ScopedSolverPause pause( ctx.solver_ctl );
                jit.stall = (JitConfig::Stall)idx;
            }
        }
        attachTooltip( "No     - default: keep stepping on the old variant, swap in when ready\n"
                       "Always - block until the new kernel is ready; no step ever runs stale constants\n"
                       "After  - run the old variant for at most <ps> of SIMULATION time, then block" );

        {
            const bool after = ( jit.stall == JitConfig::Stall::After );
            ScopedDisabled lock( !after );
            float sf = (float)jit.stall_for;
            if ( inlineFloat( "stall for [ps]", "##jit_stallfor", &sf, 140.f, "%.3f" ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                jit.stall_for = (Type::real)std::clamp( sf, 0.f, 10000.f );
            }
        }
        attachTooltip( "Simulation time, not wall clock: a compile queued at t0 keeps running on its\n"
                       "stale fallback until t >= t0 + this, after which the solver waits for it.\n"
                       "0 behaves as 'Always'." );
    };

    auto body_report = [&]() {
        // jit.verbose is a bool read from BOTH the solver thread and the compile
        // workers. ScopedSolverPause does not park the workers, so this write is
        // not fully synchronized — but a torn bool read only mislabels one
        // compile's log line, which is why it is not gated the way the debug
        // STRINGS below are.
        bool verbose = jit.verbose;
        if ( labeledSwitch( "verbose", verbose, "##jit_verbose" ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            jit.verbose = verbose;
        }
        attachTooltip( "Per-compile wall-clock timing, cache hit/miss, and stall reporting." );
    };

    auto body_fixed = [&]() {
        // Everything below is consumed exactly once, in KernelRuntime's constructor
        // (workers spawned, JitCache created / bypass set / skipped, prewarm queued).
        // Flipping it now would change nothing at all, so it is shown disabled with
        // a [restart] badge instead of being offered as a working control. The
        // values ride the Structural tab's runstring, which is how they are carried
        // into the next run.
        ImGui::TextDisabled( "Consumed once when the kernel runtime is built. Change them in the" );
        ImGui::TextDisabled( "Structural tab's runstring and relaunch." );

        {
            ScopedDisabled lock( true ); // fixed at startup
            bool always_recompile = jit.always_recompile;
            (void)labeledSwitch( "alwaysrecompile", always_recompile, "##jit_ar" );
            restartBadge();

            bool no_cache = jit.no_cache;
            (void)labeledSwitch( "nocache", no_cache, "##jit_nc" );
            restartBadge();

            bool prewarm = jit.prewarm;
            (void)labeledSwitch( "prewarm", prewarm, "##jit_pw" );
            restartBadge();

            int workers = jit.workers;
            ImGui::SetNextItemWidth( 100.f );
            ImGui::InputInt( "workers##jit_w", &workers, 0, 0 );
            restartBadge();

            char cache_buf[512];
            std::strncpy( cache_buf, jit.cache_dir.c_str(), sizeof( cache_buf ) - 1 );
            cache_buf[sizeof( cache_buf ) - 1] = '\0';
            ImGui::SetNextItemWidth( -120.f );
            ImGui::InputText( "cache dir##jit_cd", cache_buf, sizeof( cache_buf ) );
            restartBadge();
        }
    };

    auto body_status = [&]() {
        // The status figures come from the live dispatcher's KernelRuntime, which
        // only exists alongside a solver.
        if ( !ctx.hasSolver() ) {
            ImGui::TextDisabled( "PTX cache: no solver running" );
            ImGui::TextDisabled( "Compile queue: no solver running" );
        } else {
            auto& runtime = ctx.solver().dispatcher().kernels();
            if ( DSL::JitCache* cache = runtime.cache() )
                ImGui::Text( "PTX cache: %s", cache->dir().c_str() );
            else
                ImGui::TextDisabled( "PTX cache: disabled (--jit nocache)" );
            attachTooltip( "The resolved disk-cache directory: the --jit cache <dir> override, else\n"
                           "PHOENIX_CACHE_DIR, else the platform default under the user cache." );

            // The only compile-state figure that can be read safely from the GUI
            // thread: it is taken under the runtime's own async mutex. A count of
            // compiled kernels would mean reading a std::map the solver thread
            // mutates, so it is deliberately not shown.
            const bool idle = runtime.compileQueueIdle();
            if ( idle )
                ImGui::TextDisabled( "Compile queue: idle" );
            else
                ImGui::TextColored( Theme::warning(), "Compile queue: busy" );
        }
    };

    ImGui::SeparatorText( "Stall policy" );
    body_stall();

    ImGui::SeparatorText( "Reporting" );
    body_report();

    ImGui::SeparatorText( "Fixed at startup" );
    body_fixed();

    ImGui::SeparatorText( "Status" );
    body_status();
}

void DeveloperWindow::renderAutotuneTab( GuiContext& ctx ) {
    auto& sys = ctx.system();
    auto& at  = sys.autotune;

    if ( !autotune_synced_ ) {
        std::strncpy( autotune_path_, at.path.c_str(), sizeof( autotune_path_ ) - 1 );
        autotune_path_[sizeof( autotune_path_ ) - 1] = '\0';
        autotune_synced_ = true;
    }

    ImGui::TextDisabled( "Launch-shape autotuning. These settings apply to the NEXT run." );
    attachTooltip( "The sweep runs during solver initialization, before the first step: it picks a\n"
                   "block size and a subgrid layout, times a per-step proxy, and caches the winner\n"
                   "in the JIT disk cache keyed by device, driver, precision, grid and feature\n"
                   "flags. There is deliberately no 'Run now' button here - see the note at the\n"
                   "bottom of this tab." );

    // --- group bodies -------------------------------------------------------
    auto body_sweep = [&]() {
        // Every AutotuneConfig field is read by the solver thread only (during
        // initialization and by the tuner it drives), so ScopedSolverPause alone is
        // the full requirement for all of these.
        {
            bool enabled = at.enabled;
            if ( labeledSwitch( "enabled", enabled, "##at_en" ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                at.enabled = enabled;
            }
            attachTooltip( "Tuning is OFF by default. Enabling it here changes the runstring this run\n"
                           "would be saved as; the sweep itself happens at the start of a run." );

            ImGui::SameLine();
            bool force = at.force;
            if ( labeledSwitch( "force", force, "##at_force" ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                at.force = force;
            }
            attachTooltip( "Ignore any cached result, re-run the sweep, and overwrite the cache entry.\n"
                           "For re-tuning after a driver or hardware change, or when the machine was\n"
                           "busy during the run that produced the cached value. Implies enabled." );
        }

        {
            int warmup = at.warmup;
            if ( inlineInt( "warmup", "##at_warmup", &warmup, 0, std::numeric_limits<int>::max(), 100.f ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                at.warmup = std::max( 0, warmup );
            }
            attachTooltip( "Launches discarded before timing, per kernel (default 10). Covers module\n"
                           "and pipeline load plus the clock ramp." );

            ImGui::SameLine();
            int reps = at.reps;
            if ( inlineInt( "reps", "##at_reps", &reps, 1, 100000, 100.f ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                at.reps = std::clamp( reps, 1, 100000 );
            }
            attachTooltip( "Timed launches per candidate; the median wins (default 30)." );
        }
    };

    auto body_report = [&]() {
        ImGui::SetNextItemWidth( -180.f );
        if ( ImGui::InputText( "##at_path", autotune_path_, sizeof( autotune_path_ ) ) ) {
            ScopedSolverPause pause( ctx.solver_ctl );
            at.path = autotune_path_;
        }
        attachTooltip( "Directory for the human-readable autotune.txt report.\n"
                       "Empty = the run's --path, so the report lands next to the data it describes." );
        ImGui::SameLine();
        if ( ghostButton( "Browse...##at_path_pick" ) ) {
            if ( pickFolderInto( autotune_path_, sizeof( autotune_path_ ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                at.path = autotune_path_;
            }
        }
    };

    auto body_block = [&]() {
        attachTooltip( "The block sizes the sweep tries (default 128 256 512 1024)." );
        {
            int remove_at = -1;
            for ( size_t i = 0; i < at.block_sizes.size(); ++i ) {
                ImGui::PushID( (int)i );
                ImGui::Text( "%u", (unsigned)at.block_sizes[i] );
                ImGui::SameLine();
                if ( dangerButton( ICON_XMARK "##at_rm" ) ) remove_at = (int)i;
                ImGui::PopID();
                if ( i + 1 < at.block_sizes.size() ) ImGui::SameLine( 0.f, 16.f );
            }
            if ( remove_at >= 0 && at.block_sizes.size() > 1 ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                at.block_sizes.erase( at.block_sizes.begin() + remove_at );
            } else if ( remove_at >= 0 ) {
                // An empty candidate list would make the sweep have nothing to pick.
                ImGui::TextColored( Theme::danger(), "At least one candidate is required." );
            }

            (void)inlineInt( "", "##at_new_bs", &new_block_size_, 1, 1024, 110.f );
            new_block_size_ = std::clamp( new_block_size_, 1, 1024 );
            ImGui::SameLine();
            if ( ghostButton( "Add##at_add_bs" ) ) {
                const auto v = (Type::uint32)new_block_size_;
                if ( std::find( at.block_sizes.begin(), at.block_sizes.end(), v ) == at.block_sizes.end() ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    at.block_sizes.push_back( v );
                    std::sort( at.block_sizes.begin(), at.block_sizes.end() );
                }
            }
        }
    };

    auto body_shape = [&]() {
        ImGui::TextDisabled( "Read-only: this is what the running solver uses." );
        if ( ImGui::BeginTable( "##at_current", 3,
                                ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp ) ) {
            ImGui::TableSetupColumn( "setting" );
            ImGui::TableSetupColumn( "value" );
            ImGui::TableSetupColumn( "source" );
            ImGui::TableHeadersRow();

            ImGui::TableNextRow();
            if ( ImGui::TableSetColumnIndex( 0 ) ) ImGui::TextUnformatted( "Block size" );
            if ( ImGui::TableSetColumnIndex( 1 ) ) ImGui::Text( "%u", (unsigned)sys.block_size );
            if ( ImGui::TableSetColumnIndex( 2 ) )
                ImGui::TextUnformatted( sys.block_size_explicit ? "--solver blocksize (frozen)" : "default / tuned" );

            ImGui::TableNextRow();
            if ( ImGui::TableSetColumnIndex( 0 ) ) ImGui::TextUnformatted( "Subgrids" );
            if ( ImGui::TableSetColumnIndex( 1 ) )
                ImGui::Text( "%u x %u", (unsigned)sys.p.subgrids_columns, (unsigned)sys.p.subgrids_rows );
            if ( ImGui::TableSetColumnIndex( 2 ) )
                ImGui::TextUnformatted( sys.subgrids_explicit ? "--solver subgrid (frozen)" : "default / tuned" );

            ImGui::TableNextRow();
            if ( ImGui::TableSetColumnIndex( 0 ) ) ImGui::TextUnformatted( "Fused tile" );
            if ( ImGui::TableSetColumnIndex( 1 ) )
                ImGui::Text( sys.fused_tile_explicit ? "%u x %u" : "auto",
                             (unsigned)sys.fused_tile_c, (unsigned)sys.fused_tile_r );
            if ( ImGui::TableSetColumnIndex( 2 ) )
                ImGui::TextUnformatted( sys.fused_tile_explicit ? "--solver tile (frozen)" : "fit probe / tuned" );

            ImGui::EndTable();
        }
        attachTooltip( "'frozen' means the value was given explicitly on the command line, so the\n"
                       "tuner will never override that axis." );
    };

    ImGui::SeparatorText( "Sweep" );
    body_sweep();

    ImGui::SeparatorText( "Report path" );
    body_report();

    ImGui::SeparatorText( "Candidate block sizes" );
    body_block();

    ImGui::SeparatorText( "Launch shape in force" );
    body_shape();

    ImGui::Separator();
    // Why there is no "Run now": the tuner's applyResult() writes the SUBGRID
    // LAYOUT as well as the block size. Post-initialization that is not a plan
    // re-record — every matrix is allocated against the current subgrid geometry,
    // so changing it means re-allocating the whole MatrixContainer. A button that
    // did half of that would corrupt the run.
    ImGui::TextWrapped( "Autotuning cannot be triggered from here. The tuner also chooses the subgrid "
                        "layout, and every matrix is already allocated against the current one - "
                        "applying a new layout mid-run is a re-allocation, not a plan re-record. "
                        "Enable it here, save the config, and relaunch." );
}

void DeveloperWindow::renderDebugTab( GuiContext& ctx ) {
    auto& sys = ctx.system();
    auto& dbg = sys.jit.debug;

    if ( !debug_synced_ ) {
        std::strncpy( debug_filter_, dbg.filter.c_str(), sizeof( debug_filter_ ) - 1 );
        debug_filter_[sizeof( debug_filter_ ) - 1] = '\0';
        std::strncpy( debug_path_, dbg.path.c_str(), sizeof( debug_path_ ) - 1 );
        debug_path_[sizeof( debug_path_ ) - 1] = '\0';
        debug_synced_ = true;
    }

    ImGui::TextDisabled( "Dump each generated kernel exactly as it is handed to the JIT compiler." );
    attachTooltip( "The emitted Slang source, with geometry, feature flags and baked scalars already\n"
                   "substituted, so what you read is what gets compiled." );

    // The honest caveat, stated up front rather than left for the user to
    // discover: dumping happens on the COMPILE path, once per distinct kernel.
    // A run whose kernels are all compiled (or served from the PTX disk cache)
    // reaches no dump site at all, so ticking the box below produces no files
    // until something forces a fresh compile - a -bake parameter edit, a new
    // feature flag, a geometry change. Same shape of caveat as the live-sampling
    // Enable checkbox in the benchmark window, for the same kind of reason.
    ImGui::TextColored( Theme::warning(),
                        "Dumping is a COMPILE-TIME side effect - see the note below." );

    // --- group bodies -------------------------------------------------------
    auto body_dump = [&]() {
        // The three bools are read by the compile workers as well as the solver
        // thread. ScopedSolverPause does not park the workers, so these writes are
        // not fully synchronized either - but a torn bool read can only make one
        // compile dump or not dump, which is exactly the thing being toggled. The
        // two STRINGS below are a different matter and are gated accordingly.
        {
            bool dump_kernels = dbg.dump_kernels;
            if ( toggleChip( "dump kernels##dbg_dk", dump_kernels, Theme::accent() ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.dump_kernels = dump_kernels;
                // Force the execution plan to be re-recorded so that anything the
                // new plan has to compile passes the (now enabled) dump gate. With
                // no solver there is no plan yet; the flag is honoured by the first
                // one that gets recorded.
                if ( ctx.hasSolver() )
                    ctx.solver().dispatcher().invalidate();
            }
            attachTooltip( "Write <family>_s<stage>_<entry>.slang plus an index.txt line per kernel." );

            ImGui::SameLine();
            bool dump_cuda = dbg.dump_cuda;
            if ( toggleChip( "cuda##dbg_dc", dump_cuda, Theme::accent() ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.dump_cuda = dump_cuda;
            }
            attachTooltip( "Also dump slangc's CUDA translation - what NVRTC actually compiles.\n"
                           "Skipped on a PTX disk-cache hit: there is no translation step to capture." );

            ImGui::SameLine();
            bool dump_asm = dbg.dump_asm;
            if ( toggleChip( "asm##dbg_da", dump_asm, Theme::accent() ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.dump_asm = dump_asm;
            }
            attachTooltip( "Also dump the backend assembly: PTX + SASS on CUDA (via nvdisasm), SPIR-V\n"
                           "assembly on Vulkan (via spirv-dis). Skipped on a disk-cache hit, like cuda." );

            ImGui::SameLine();
            bool to_stdout = dbg.to_stdout;
            if ( toggleChip( "stdout##dbg_so", to_stdout, Theme::accent() ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.to_stdout = to_stdout;
            }
            attachTooltip( "Also print each kernel source to the console." );
        }
    };

    // The two strings a compile worker reads.
    //
    // debugSelects() reads dbg.filter and debugDumpDir() reads dbg.path, both
    // from INSIDE the worker's compile path (workerMain -> dumpKernelCuda).
    // ScopedSolverPause parks the solver thread and nothing else, so writing
    // either while a compile is in flight is a real std::string tear - SSO
    // buffer or heap pointer swapped under a concurrent reader. Gate on the
    // runtime's own answer instead.
    // No solver means no compile workers exist to race, so the strings are
    // trivially safe to edit then.
    const bool jit_idle = !ctx.hasSolver() || ctx.solver().dispatcher().kernels().compileQueueIdle();

    auto body_filter = [&]() {
        if ( !jit_idle )
            ImGui::TextColored( Theme::warning(), "Locked while a kernel is compiling." );

        {
            ScopedDisabled lock( !jit_idle );

            ImGui::SetNextItemWidth( 200.f );
            if ( ImGui::InputText( "glob filter##dbg_filter", debug_filter_, sizeof( debug_filter_ ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.filter = debug_filter_;
            }
            attachTooltip( "Glob on kernel family or entry name (\"sum*\", \"gp_scalar*\"). Empty = all.\n\n"
                           "Editable only while no kernel is compiling: a compile worker reads this string\n"
                           "directly, and pausing the solver does not pause the workers." );

            ImGui::SetNextItemWidth( -180.f );
            if ( ImGui::InputText( "##dbg_path", debug_path_, sizeof( debug_path_ ) ) ) {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.path = debug_path_;
            }
            attachTooltip( "Output directory override. Empty = <--path>/debug/kernels/.\n\n"
                           "Same lock as the filter above, and for the same reason." );
            ImGui::SameLine();
            if ( ghostButton( "Browse...##dbg_path_pick" ) ) {
                if ( pickFolderInto( debug_path_, sizeof( debug_path_ ) ) ) {
                    ScopedSolverPause pause( ctx.solver_ctl );
                    dbg.path = debug_path_;
                }
            }
        }
    };

    auto body_actions = [&]() {
        if ( accentButton( "Dump now##dbg_dump", ImVec2( 140.f, 0.f ) ) ) {
            {
                ScopedSolverPause pause( ctx.solver_ctl );
                dbg.dump_kernels = true;
                // Re-record the plan: the dump gate sits on the COMPILE path, so
                // this only produces files for kernels the new plan has to build.
                // Nothing to re-record without a solver.
                if ( ctx.hasSolver() )
                    ctx.solver().dispatcher().invalidate();
            }
            debug_synced_ = false; // pick the checkbox state back up next frame
            debug_status_ = "Dumping enabled; writing to " + debugDumpDirFor( sys );
        }
        attachTooltip( "Turns dumping on and forces the execution plan to be re-recorded.\n\n"
                       "This does NOT re-dump kernels that are already compiled: the dump happens once\n"
                       "per distinct kernel, on the compile path. Files appear as soon as something\n"
                       "needs a fresh build - a -bake parameter edit, a feature flag turning on, a\n"
                       "geometry change - or immediately on a run that has not compiled them yet." );

        ImGui::SameLine();
        if ( ghostButton( "Open output folder##dbg_open", ImVec2( 180.f, 0.f ) ) )
            openInFileBrowser( debugDumpDirFor( sys ) );
        attachTooltip( "Opens the dump directory in the OS file browser." );

        ImGui::TextDisabled( "Output: %s", debugDumpDirFor( sys ).c_str() );
        if ( !debug_status_.empty() )
            ImGui::TextDisabled( "%s", debug_status_.c_str() );
    };

    ImGui::SeparatorText( "What to dump" );
    body_dump();

    ImGui::SeparatorText( "Filter and output path" );
    body_filter();

    ImGui::SeparatorText( "Actions" );
    body_actions();
}

void DeveloperWindow::renderStructuralTab( GuiContext& ctx ) {
    auto& sys = ctx.system();

    // The staging map is SHARED with the Setup window (GuiApp owns it), so a
    // value staged here is the value the next Launch uses, and vice versa.
    ctx.setup.ensureSeeded( sys );
    auto& staged = ctx.setup.staged;

    ImGui::TextDisabled( "Fixed at startup: these change the allocation shape or the codegen flags." );
    attachTooltip( "Grid, system size, subgrid layout and boundaries. Every matrix is\n"
                   "allocated against them and every kernel is\n"
                   "code-generated with them baked in, so nothing on this tab can be applied to a\n"
                   "running solver. Edit the staging column, then copy or save the runstring below\n"
                   "and relaunch." );

    ImGui::Separator();

    bool staged_differs = false;

    if ( ImGui::BeginTable( "##dev_structural", 4,
                            ImGuiTableFlags_RowBg | ImGuiTableFlags_Borders | ImGuiTableFlags_SizingStretchProp ) ) {
        ImGui::TableSetupColumn( "parameter" );
        ImGui::TableSetupColumn( "live value" );
        ImGui::TableSetupColumn( "", ImGuiTableColumnFlags_WidthFixed, 70.f );
        ImGui::TableSetupColumn( "staged for next run" );
        ImGui::TableHeadersRow();

        for ( const auto& d : ParameterRegistry::all() ) {
            if ( !d.structural || !d.cli_key ) continue;
            const std::string key = d.cli_key;

            ImGui::PushID( key.c_str() );
            ImGui::TableNextRow();

            if ( ImGui::TableSetColumnIndex( 0 ) ) {
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted( d.display_name );
                if ( d.tooltip && ImGui::IsItemHovered() ) ImGui::SetTooltip( "%s", d.tooltip );
                ImGui::SameLine();
                ImGui::TextDisabled( "%s", key.c_str() );
            }
            if ( ImGui::TableSetColumnIndex( 1 ) ) {
                ImGui::AlignTextToFramePadding();
                // default_fn is the descriptor's own live-value renderer, the
                // same one --help prints. Reading it here means the two can
                // never disagree about what the run is currently using.
                ImGui::TextUnformatted( d.default_fn ? d.default_fn( sys ).c_str() : "-" );
            }
            if ( ImGui::TableSetColumnIndex( 2 ) ) {
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored( Theme::warning(), "[restart]" );
            }
            if ( ImGui::TableSetColumnIndex( 3 ) ) {
                std::string& value = staged[key];
                char buf[256];
                std::strncpy( buf, value.c_str(), sizeof( buf ) - 1 );
                buf[sizeof( buf ) - 1] = '\0';
                ImGui::SetNextItemWidth( -1.f );
                if ( ImGui::InputText( "##staged", buf, sizeof( buf ) ) ) value = buf;
                if ( isStructuralFlagKey( key ) )
                    attachTooltip( "Flag: \"true\" emits it, anything else omits it." );
                else
                    attachTooltip( "Written verbatim after the flag in the runstring below." );
            }

            if ( staged[key] != stagedStructuralSeed( d, sys ) ) staged_differs = true;
            ImGui::PopID();
        }
        ImGui::EndTable();
    }

    if ( ghostButton( "Reset staging##dev_reset" ) ) ctx.setup.seedFrom( sys );
    attachTooltip( "Re-seed every staging field from the running configuration.\n"
                   "Shared with the Setup window: this resets what the next Launch would use." );

    // The runstring these settings produce.
    //
    // composeLaunchRunstring() takes the live runstring and swaps its structural
    // lines for the staged ones. Substitution rather than a copied-and-edited
    // SystemParameters on purpose: toRunstring() stays the single serializer, so
    // this box cannot drift from what a config save (or a Launch) would write,
    // and no part of the live system is touched.
    auto body_runstring = [&]() {
        const std::string out = composeLaunchRunstring( sys, staged );

        if ( out != runstring_cache_ ) {
            runstring_cache_ = out;
            runstring_buf_.assign( runstring_cache_.begin(), runstring_cache_.end() );
            runstring_buf_.push_back( '\0' );
        }

        if ( ghostButton( "Copy to Clipboard##dev_copy" ) )
            ImGui::SetClipboardText( runstring_cache_.c_str() );
        ImGui::SameLine();
        if ( accentButton( "Save as Config...##dev_save" ) ) {
            // The same modal the Project menu uses, handed the STAGED text so it
            // writes what this box shows rather than the live configuration.
            ctx.windows.projects.openSaveConfig( runstring_cache_ );
        }
        attachTooltip( "Writes this runstring to a config file. Relaunch with --config <file> to apply." );
        ImGui::SameLine();
        if ( staged_differs )
            ImGui::TextColored( Theme::warning(), "staged values differ from the running config" );
        else
            ImGui::TextDisabled( "matches the running config" );

        const float avail_y = ImGui::GetContentRegionAvail().y;
        ImGui::InputTextMultiline( "##dev_runstring", runstring_buf_.data(), runstring_buf_.size(),
                                   ImVec2( -1.f, std::max( 120.f, avail_y ) ), ImGuiInputTextFlags_ReadOnly );
    };

    ImGui::SeparatorText( "Runstring for these settings" );
    body_runstring();
}

void DeveloperWindow::renderFileIoTab( GuiContext& ctx ) {
    auto& sys = ctx.system();
    auto& fh  = sys.filehandler;

    ImGui::TextDisabled( "Async matrix reader: the pool the History viewer browses through." );
    attachTooltip( "Every frame the History viewer shows is read by a small background pool so the\n"
                   "GUI thread never blocks on a text-matrix parse. The pool is separate from the\n"
                   "WRITE workers on purpose, and spawns lazily on the first request. These knobs\n"
                   "mirror --filehandler threads <n> / --filehandler lru <size>.\n\n"
                   "The read pool is GUI-side state - the solver never touches it - so these edits\n"
                   "need no solver pause." );

    // --- group bodies -------------------------------------------------------
    auto body_pool = [&]() {
        int threads = (int)fh.readThreadCount();
        if ( inlineInt( "threads", "##fh_threads", &threads, 1, 32, 100.f ) && threads >= 1 )
            fh.setReadThreadCount( (std::size_t)std::min( threads, 32 ) );
        attachTooltip( "Read-pool worker threads (default 2). Disk and the text parser, not cores,\n"
                       "are the limit. Applies while the pool is unspawned - once the History viewer\n"
                       "has requested its first frame the count is fixed until the next launch." );
    };

    auto body_cache = [&]() {
        const std::size_t used_mb = fh.matrixCacheBytes() >> 20;
        const std::size_t lim_mb  = fh.matrixCacheLimit() >> 20;
        ImGui::TextDisabled( "in use: %zu MB / %zu MB", used_mb, lim_mb );
        ImGui::SameLine();
        if ( ghostButton( "Clear cache##fh_clear" ) ) fh.clearMatrixCache();
        attachTooltip( "Drop the cached history frames; they reload from disk on demand. Also done\n"
                       "automatically when history files are deleted." );

        int limit_mb = (int)( fh.matrixCacheLimit() >> 20 );
        if ( inlineInt( "cache limit [MB]", "##fh_lru", &limit_mb, 1, std::numeric_limits<int>::max(), 100.f ) &&
             limit_mb > 0 )
            fh.setMatrixCacheLimit( (std::size_t)limit_mb << 20 );
        attachTooltip( "Byte budget for the in-memory frame cache (default 2 GB), in MB. Plain input,\n"
                       "not a drag - this is a memory budget. Applies live; the cache is trimmed to\n"
                       "the new limit immediately." );
    };

    auto body_cli = [&]() {
        ImGui::TextWrapped( "--filehandler threads %d lru %zuM", (int)fh.readThreadCount(),
                            fh.matrixCacheLimit() >> 20 );
    };

    ImGui::SeparatorText( "Read pool" );
    body_pool();

    ImGui::SeparatorText( "Frame cache (LRU)" );
    body_cache();

    ImGui::SeparatorText( "CLI equivalent" );
    body_cli();
}

void DeveloperWindow::renderScreenshotTab( GuiContext& ctx ) {
    // The screenshot action captures EVERY window available in the current mode
    // (built from the dispatch table), transiently opening and closing each one,
    // and writes a PNG per window to the run's screenshots folder. It runs off
    // the GUI thread's frame (offscreen frame-to-texture) so the write happens at
    // the frame boundary, not here.
    const std::string dir = exportDir( ctx.system(), ExportKind::Screenshot );

    ImGui::TextDisabled( "Capture every window and every tab to a PNG in the run's screenshots folder." );
    attachTooltip( "Each window and each of its tabs is rendered offscreen (frame-to-texture) so the\n"
                   "output matches the on-screen content rather than a screen dump. Windows that are\n"
                   "currently closed are opened, captured and then closed again, so the whole UI is\n"
                   "captured in one click. The candidate list is the window registry itself." );
    ImGui::TextDisabled( "Target: %s", dir.c_str() );

    auto body_screenshot = [&]() {
        if ( accentButton( "Capture all windows and tabs##dev_shot" ) ) {
            // Consumed at the frame boundary, where the offscreen capture surface may
            // be switched in and windows transiently opened. The set of windows and
            // tabs is the dispatch table (buildWindowTable), so there is no list here.
            ctx.pending_screenshot = ScreenshotRequest{};
            screenshot_status_     = "Queued \xe2\x80\x94 capturing every window and tab at the frame boundary...";
        }
        if ( ImGui::IsItemHovered() )
            ImGui::SetTooltip( "Opens and screenshots every window and tab, then restores the previous state." );
        ImGui::SameLine();
        if ( ghostButton( "Open screenshots folder##dev_shot_open" ) )
            openInFileBrowser( dir );

        if ( !screenshot_status_.empty() )
            ImGui::TextDisabled( "%s", screenshot_status_.c_str() );
    };

    ImGui::Separator();
    body_screenshot();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER