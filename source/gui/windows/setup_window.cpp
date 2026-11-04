#ifdef SFML_RENDER

#include "gui/windows/setup_window.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "imgui.h"
#include "imspinner.h"

#include "backend/backend.hpp"
#include "compute/device.hpp"
#include "session/simulation_session.hpp"
#include "solver/solver_factory.hpp"
#include "system/definition/system_catalog.hpp"
#include "system/system_parameters.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/icons.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/layout_io.hpp"
#include "gui/core/parameter_registry.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/core/window_frame.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp" // dragOrEditInt / dragOrEditDouble
#include "gui/windows/window_registry.hpp"

namespace PHOENIX::Gui {

namespace {

// Write a registry parameter in SETUP edit context: no solver exists, so there
// is nothing to pause and nothing to mark dirty — the value is simply what the
// next launch will be built from. Everything routed through here has a setter
// (editableIn's Setup rule), so the null check is belt and braces.
void setInSetup( SystemParameters& sys, const ParameterDescriptor& d, const ParamValue& v ) {
    if ( d.set ) d.set( sys, v );
}

// Split a staged "a b" value into its two halves (empty -> both empty).
void splitPair( const std::string& v, std::string& a, std::string& b ) {
    std::istringstream iss( v );
    iss >> a >> b;
}

// --- form-row layout --------------------------------------------------------
// Every Setup form row puts its label at the tab's content-left and its control
// at column 150. segmentedSingle()/segmentedMulti() finish by placing the cursor
// at the BAR's own left edge and skip the inter-item gap, so any row drawn after
// one lands its label at column 150 (covered by that row's control) and stacks
// without vertical padding. formLabel()/formRowEnd() restore the normal flow.

/** @brief The form's left margin in window-local coordinates. */
float formLeft() { return ImGui::GetCursorStartPos().x; }

/** @brief Draw a row label at the left margin; the control follows at column 150. */
void formLabel( const char* label ) {
    ImGui::SetCursorPosX( formLeft() );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
}

/** @brief Call after a row whose last widget was a segmented bar, to restore flow. */
void formRowEnd() {
    ImGui::SetCursorPos( ImVec2( formLeft(), ImGui::GetCursorPosY() + ImGui::GetStyle().ItemSpacing.y ) );
}

/** @brief A section separator, forced back to the content-left. */
void sectionHeader( const char* label ) {
    ImGui::SetCursorPosX( formLeft() );
    ImGui::SeparatorText( label );
}

// Two integer inputs backing one two-value staged flag (--N, --L). The X/Y
// labels disambiguate the columns; `link`, when true, mirrors one axis onto the
// other so a single edit changes both. `unit` is appended to the label.
bool stagedInt2Row( const char* label, const char* unit, const char* key, const char* hint,
                    std::map<std::string, std::string>& staged, bool& link,
                    bool omit_if_zero ) {
    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    int a = 0, b = 0;
    try { a = std::stoi( a_s ); } catch ( ... ) {}
    try { b = std::stoi( b_s ); } catch ( ... ) {}

    ImGui::AlignTextToFramePadding();
    if ( unit && unit[0] ) ImGui::Text( "%s (%s)", label, unit );
    else                   ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );

    const std::string base = std::string( "##setup_" ) + key;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "X" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 90.f );
    const bool a_changed = dragOrEditInt( ( base + "_x" ).c_str(), &a, 1.f, 1, 1000000 );

    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Y" );
    ImGui::SameLine();
    ImGui::SetNextItemWidth( 90.f );
    const bool b_changed = dragOrEditInt( ( base + "_y" ).c_str(), &b, 1.f, 1, 1000000 );
    if ( hint ) attachTooltip( "%s", hint );

    bool changed = a_changed || b_changed;
    if ( a_changed || b_changed ) {
        if ( link && a_changed && !b_changed )      b = a;
        else if ( link && b_changed && !a_changed ) a = b;
        if ( omit_if_zero && a == 0 && b == 0 )
            value.clear();
        else
            value = std::to_string( a ) + " " + std::to_string( b );
    }

    ImGui::SameLine();
    if ( toggleChip( ( std::string( ICON_LINK ) + base + "_link" ).c_str(), link,
                     Theme::accent() ) ) {}
    attachTooltip( "Link X and Y: editing one mirrors the other." );
    return changed;
}

// Two combos backing one two-value staged flag (--boundary).
bool stagedCombo2Row( const char* label, const char* key, const char* hint,
                      std::map<std::string, std::string>& staged ) {
    static const char* kNames[] = { "zero", "periodic" };
    std::string& value = staged[key];
    std::string a_s, b_s;
    splitPair( value, a_s, b_s );
    int a = ( a_s == "periodic" ) ? 1 : 0;
    int b = ( b_s == "periodic" ) ? 1 : 0;

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    const std::string id_a = std::string( "##setup_" ) + key + "_a";
    const std::string id_b = std::string( "##setup_" ) + key + "_b";
    // Per-option tooltips: the hovered segment's text, not a single row hint
    // (which would only ever show for the last-drawn segment).
    (void)hint;
    const SegmentItem items[] = { { "zero", Theme::accent(), "Zero (fixed) boundary on this axis." },
                                  { "periodic", Theme::accent(), "Periodic boundary: opposite edges wrap." } };
    bool changed = false;
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "X" );
    ImGui::SameLine();
    if ( segmentedSingle( id_a.c_str(), items, 2, a ) ) changed = true;
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( "Y" );
    ImGui::SameLine();
    if ( segmentedSingle( id_b.c_str(), items, 2, b ) ) changed = true;
    if ( changed )
        value = std::string( kNames[a] ) + " " + std::string( kNames[b] );
    attachTooltip( "zero = reflecting wall, periodic = wrap. `absorber <coefficient>` is a CLI/parameter-file option; "
                   "editing these two toggles rewrites the condition as zero/periodic." );
    return changed;
}

// One staged structural FLAG ("true" emits it, anything else omits it).
void stagedFlagRow( const char* label, const char* key, const char* hint,
                    std::map<std::string, std::string>& staged ) {
    std::string& value = staged[key];
    bool         on    = ( value == "true" || value == "1" || value == "on" || value == "yes" );

    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
    const std::string id = std::string( "##setup_" ) + key;
    if ( switchControl( id.c_str(), on ) )
        value = on ? "true" : "false";
    if ( hint ) attachTooltip( "%s", hint );
}

// The `--solver` staged value is a single token string (scheme + optional
// keywords). The Setup window edits it as discrete widgets, so split it into
// its parts, render, and rebuild when anything changes.
enum class StagedBatch { Auto, Off, Fixed };

struct StagedSolver {
    std::string scheme;
    std::string mode = "sequential";
    bool        adaptive = false;
    double      tolerance = 0.0; ///< 0 = keyword absent (engine default)
    double      dt_min = 0.0, dt_max = 0.0; ///< 0 = keyword absent
    int         blocksize = 0; ///< 0 = auto (fit probe / tuner)
    int         sub_c = 0, sub_r = 0;   ///< 0 0 = auto
    int         tile_c = 0, tile_r = 0; ///< 0 0 = auto
    StagedBatch batch       = StagedBatch::Auto; ///< Auto omits the keyword (engine default)
    int         batch_steps = 16;                ///< steps per plan when Fixed
};

StagedSolver parseStagedSolver( const std::string& value ) {
    StagedSolver s;
    std::vector<std::string> tok;
    {
        std::istringstream iss( value );
        std::string w;
        while ( iss >> w ) tok.push_back( w );
    }
    std::size_t i = 0;
    if ( i < tok.size() ) s.scheme = tok[i++];
    for ( ; i < tok.size(); ++i ) {
        const std::string& t = tok[i];
        if ( t == "adaptive" ) s.adaptive = true;
        else if ( t == "tol" && i + 1 < tok.size() ) s.tolerance = std::atof( tok[++i].c_str() );
        else if ( t == "min" && i + 1 < tok.size() ) s.dt_min = std::atof( tok[++i].c_str() );
        else if ( t == "max" && i + 1 < tok.size() ) s.dt_max = std::atof( tok[++i].c_str() );
        else if ( t == "sequential" || t == "seq" ) s.mode = "sequential";
        else if ( t == "fused" ) s.mode = "fused";
        else if ( t == "auto" ) s.mode = "auto";
        else if ( t == "blocksize" && i + 1 < tok.size() ) s.blocksize = std::atoi( tok[++i].c_str() );
        else if ( t == "subgrid" && i + 2 < tok.size() ) { s.sub_c = std::atoi( tok[++i].c_str() ); s.sub_r = std::atoi( tok[++i].c_str() ); }
        else if ( t == "tile" && i + 2 < tok.size() ) { s.tile_c = std::atoi( tok[++i].c_str() ); s.tile_r = std::atoi( tok[++i].c_str() ); }
        else if ( t == "nobatch" ) s.batch = StagedBatch::Off;
        else if ( t == "batch" && i + 1 < tok.size() ) {
            const std::string arg = tok[++i];
            if ( arg == "auto" )                 s.batch = StagedBatch::Auto;
            else if ( arg == "nobatch" || arg == "off" ) s.batch = StagedBatch::Off;
            else { s.batch = StagedBatch::Fixed; s.batch_steps = std::atoi( arg.c_str() ); }
        }
    }
    return s;
}

std::string buildStagedSolver( const StagedSolver& s ) {
    std::string v = s.scheme.empty() ? "RK4" : s.scheme;
    if ( s.mode != "sequential" ) v += " " + s.mode;
    if ( s.adaptive ) {
        v += " adaptive";
        if ( s.tolerance > 0.0 ) v += " tol " + std::to_string( s.tolerance );
        if ( s.dt_min > 0.0 ) v += " min " + std::to_string( s.dt_min );
        if ( s.dt_max > 0.0 ) v += " max " + std::to_string( s.dt_max );
    }
    if ( s.blocksize > 0 ) v += " blocksize " + std::to_string( s.blocksize );
    if ( s.sub_c > 0 && s.sub_r > 0 ) v += " subgrid " + std::to_string( s.sub_c ) + " " + std::to_string( s.sub_r );
    if ( s.tile_c > 0 && s.tile_r > 0 ) v += " tile " + std::to_string( s.tile_c ) + " " + std::to_string( s.tile_r );
    if ( s.batch == StagedBatch::Off ) v += " batch nobatch";
    else if ( s.batch == StagedBatch::Fixed && s.batch_steps > 0 ) v += " batch " + std::to_string( s.batch_steps );
    return v;
}

bool solverIsAdaptive( const std::string& scheme ) {
    const auto solvers = SolverFactory::available_solvers();
    const auto it = solvers.find( scheme );
    return it != solvers.end() && it->second.is_adaptive;
}

// Solver section: scheme, execution mode, adaptive, the launch shape
// (blocksize / subgrid / fused tile) and batch, all folded into the staged
// `--solver` line. Every setting the CLI parses under --solver is editable here.
void stagedSolverSection( GuiContext& ctx ) {
    std::string& value = ctx.setup.staged["--solver"];
    StagedSolver s     = parseStagedSolver( value );
    bool changed       = false;

    auto& sys = ctx.system();

    // The values "auto" currently resolves to, used to seed the manual fields
    // when a row is flipped from auto to manual. Block size and the auto subgrid
    // survive a run (the tuner / calculateAuto write them back); the resolved
    // fused tile lives on the dispatcher, not SystemParameters, so fall back to
    // the largest fit-probe candidate clamped to the subgrid.
    const int auto_block = sys.block_size > 0 ? (int)sys.block_size : 256;
    int       auto_sub_c = (int)sys.p.subgrids_columns;
    int       auto_sub_r = (int)sys.p.subgrids_rows;
    if ( auto_sub_c <= 0 ) auto_sub_c = 1;
    if ( auto_sub_r <= 0 ) auto_sub_r = 1;
    const int base_c      = s.sub_c > 0 ? s.sub_c : auto_sub_c;
    const int base_r      = s.sub_r > 0 ? s.sub_r : auto_sub_r;
    int       auto_tile_c = std::min( 64, std::max( 1, base_c ) );
    int       auto_tile_r = std::min( 64, std::max( 1, base_r ) );
    if ( sys.fused_tile_c > 0 && sys.fused_tile_r > 0 ) {
        auto_tile_c = (int)sys.fused_tile_c;
        auto_tile_r = (int)sys.fused_tile_r;
    }

    {
        std::vector<std::string> schemes;
        for ( const auto& e : SolverFactory::available_solvers() ) schemes.push_back( e.first );
        if ( s.scheme.empty() && !schemes.empty() ) s.scheme = schemes.front();
        int sel = 0;
        for ( int i = 0; i < (int)schemes.size(); ++i )
            if ( schemes[i] == s.scheme ) { sel = i; break; }
        std::vector<const char*> items;
        for ( auto& x : schemes ) items.push_back( x.c_str() );
        formLabel( "Scheme" );
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::Combo( "##setup_solver_scheme", &sel, items.data(), (int)items.size() ) && !schemes.empty() ) {
            s.scheme = schemes[(std::size_t)sel];
            changed  = true;
        }
        attachTooltip( "Time-stepping scheme. Adaptive schemes additionally offer the 'adaptive' keyword." );
    }

    {
        static const char* kModes[] = { "sequential", "fused", "auto" };
        int mode = s.mode == "fused" ? 1 : ( s.mode == "auto" ? 2 : 0 );
        formLabel( "Execution" );
        const SegmentItem items[] = {
            { kModes[0], Theme::accent(), "Global-intermediate path: each RK stage writes a global intermediate." },
            { kModes[1], Theme::accent(), "Fused: dependent RK stages run in one tiled kernel per subgrid." },
            { kModes[2], Theme::accent(), "Auto: with --autotune, measure fused vs sequential and pick the faster." },
        };
        if ( segmentedSingle( "##setup_solver_mode", items, 3, mode ) ) {
            s.mode = kModes[mode];
            // The fused tile only exists on the fused path; drop a stale one.
            if ( s.mode == "sequential" ) { s.tile_c = 0; s.tile_r = 0; }
            changed = true;
        }
        formRowEnd();
    }

    if ( solverIsAdaptive( s.scheme ) ) {
        formLabel( "Adaptive \xCE\x94t" );
        if ( switchControl( "##setup_solver_adaptive", s.adaptive ) ) changed = true;
        attachTooltip( "Use the embedded error estimate's variable timestep." );
        if ( s.adaptive ) {
            formLabel( "Tolerance" );
            ImGui::SetNextItemWidth( 120.f );
            if ( dragOrEditDouble( "##setup_solver_tol", &s.tolerance, 1e-5f, 1e-12, 1.0, "%.1e" ) ) changed = true;
            attachTooltip( "Adaptive error tolerance (--solver ... adaptive tol). 0 = engine default 1e-4." );
            formRowEnd();
            formLabel( "Min \xCE\x94t [ps]" );
            ImGui::SetNextItemWidth( 120.f );
            if ( dragOrEditDouble( "##setup_solver_dtmin", &s.dt_min, 1e-4f, 0.0, 1e6 ) ) changed = true;
            attachTooltip( "Adaptive timestep floor (--solver ... adaptive min). 0 = engine default." );
            formRowEnd();
            formLabel( "Max \xCE\x94t [ps]" );
            ImGui::SetNextItemWidth( 120.f );
            if ( dragOrEditDouble( "##setup_solver_dtmax", &s.dt_max, 1e-2f, 0.0, 1e9 ) ) changed = true;
            attachTooltip( "Adaptive timestep ceiling (--solver ... adaptive max). 0 = engine default." );
            formRowEnd();
        }
    } else if ( s.adaptive ) {
        // The scheme was switched to a fixed-step one while adaptive stayed on.
        s.adaptive = false;
        changed    = true;
    }

    // Threads per kernel block: auto | manual, with the numeric field only for
    // manual. Switching to manual seeds the field with the value auto resolves to.
    {
        formLabel( "Threads per block" );
        const SegmentItem am_items[] = {
            { "auto", Theme::accent(), "Auto: pick the block size from a shared-memory fit probe (or --autotune)." },
            { "manual", Theme::accent(), "Manual: use the block size typed in the field." },
        };
        int am = s.blocksize > 0 ? 1 : 0;
        if ( segmentedSingle( "##setup_solver_bs_am", am_items, 2, am ) ) {
            s.blocksize = ( am == 1 ) ? auto_block : 0;
            changed     = true;
        }
        if ( am == 1 ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 120.f );
            if ( dragOrEditInt( "##setup_solver_bs", &s.blocksize, 1.f, 1, 4096 ) ) changed = true;
            attachTooltip( "Threads per kernel block." );
        } else {
            formRowEnd();
        }
    }

    // Subgrids: auto | manual; manual exposes the C x R split.
    {
        formLabel( "Subgrids" );
        const SegmentItem am_items[] = {
            { "auto", Theme::accent(), "Auto: 1x1 for fused/auto, otherwise the grid's own divisor." },
            { "manual", Theme::accent(), "Manual: split the main grid into C x R subgrids (both must divide the grid)." },
        };
        int am = ( s.sub_c > 0 && s.sub_r > 0 ) ? 1 : 0;
        if ( segmentedSingle( "##setup_solver_sg_am", am_items, 2, am ) ) {
            if ( am == 1 ) { s.sub_c = auto_sub_c; s.sub_r = auto_sub_r; }
            else           { s.sub_c = 0; s.sub_r = 0; }
            changed = true;
        }
        if ( am == 1 ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            if ( dragOrEditInt( "##setup_solver_sgc", &s.sub_c, 1.f, 1, 1024 ) ) changed = true;
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            if ( dragOrEditInt( "##setup_solver_sgr", &s.sub_r, 1.f, 1, 1024 ) ) changed = true;
            attachTooltip( "Subgrid columns C and rows R." );
        } else {
            formRowEnd();
        }
    }

    // Fused tile: only meaningful on the fused/auto path, so the whole row is
    // hidden for sequential execution.
    const bool fused_mode = ( s.mode == "fused" || s.mode == "auto" );
    if ( fused_mode ) {
        formLabel( "Fused tile" );
        const SegmentItem am_items[] = {
            { "auto", Theme::accent(), "Auto: fit probe / --autotune picks the interior tile." },
            { "manual", Theme::accent(), "Manual: interior tile (cells) of the fused kernel." },
        };
        int am = ( s.tile_c > 0 && s.tile_r > 0 ) ? 1 : 0;
        if ( segmentedSingle( "##setup_solver_tile_am", am_items, 2, am ) ) {
            if ( am == 1 ) { s.tile_c = auto_tile_c; s.tile_r = auto_tile_r; }
            else           { s.tile_c = 0; s.tile_r = 0; }
            changed = true;
        }
        if ( am == 1 ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            if ( dragOrEditInt( "##setup_solver_tc", &s.tile_c, 1.f, 1, 1024 ) ) changed = true;
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 90.f );
            if ( dragOrEditInt( "##setup_solver_tr", &s.tile_r, 1.f, 1, 1024 ) ) changed = true;
            attachTooltip( "Fused tile columns and rows (cells)." );
        } else {
            formRowEnd();
        }
    }

    // Batch: how many fixed steps fold into one recorded plan.
    {
        static const SegmentItem batch_items[] = {
            { "auto", Theme::accent(),
              "Auto: largest step count up to the cap that reaches the next output boundary." },
            { "nobatch", Theme::accent(), "No batching: one kernel submission per step." },
            { "fixed", Theme::accent(), "Fixed: fold this many steps into one recorded plan (one submission)." },
        };
        int sel = s.batch == StagedBatch::Auto ? 0 : ( s.batch == StagedBatch::Off ? 1 : 2 );
        formLabel( "Batch" );
        if ( segmentedSingle( "##setup_solver_batch", batch_items, 3, sel ) ) {
            s.batch = sel == 0 ? StagedBatch::Auto : ( sel == 1 ? StagedBatch::Off : StagedBatch::Fixed );
            if ( s.batch == StagedBatch::Fixed && s.batch_steps <= 0 ) s.batch_steps = 16;
            changed = true;
        }
        if ( s.batch == StagedBatch::Fixed ) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth( 120.f );
            if ( dragOrEditInt( "##setup_solver_batch_n", &s.batch_steps, 1.f, 1, 1000000 ) ) changed = true;
            attachTooltip( "Fixed steps folded into one recorded plan." );
        } else {
            formRowEnd();
        }
    }

    if ( changed ) value = buildStagedSolver( s );
}

} // namespace

void SetupWindow::setLaunchReport( bool ok, std::vector<std::string> errors, std::vector<std::string> warnings ) {
    report_ok_       = ok;
    report_errors_   = std::move( errors );
    report_warnings_ = std::move( warnings );
    have_report_     = true;
}

void SetupWindow::render( GuiContext& ctx ) {
    ImGui::SetNextWindowSize( ImVec2( 460, 640 ), ImGuiCond_FirstUseEver );
    ImGui::SetNextWindowPos( ImVec2( 10, 10 ), ImGuiCond_FirstUseEver );
    // Never renamed: users' imgui.ini dock layouts reference this id.
    beginWindow( ctx, "Setup##setup", nullptr );

    auto& sys = ctx.system();
    ctx.setup.ensureSeeded( sys );

    // The menu's "Load Project..." folds into this window: bring the Project tab
    // up (after a stop if the user was running). On the window's first real
    // (non-screenshot) render force Configure, so a fresh start never lands on
    // Project; a pending jump still wins. Offscreen screenshot captures force
    // their own tab, so they must not consume this one-shot.
    const bool want_project    = ctx.goto_setup_project_tab;
    ctx.goto_setup_project_tab = false;
    int force_tab              = -1;
    if ( want_project )                                          force_tab = 1;
    else if ( !tabs_initialized_ && ctx.screenshot_force_tab < 0 ) force_tab = 0;
    if ( ctx.screenshot_force_tab < 0 ) tabs_initialized_ = true;

    // A finished run's results are still on screen (frozen panels, plots,
    // tracked series). Say so, because the Setup window reappearing otherwise
    // reads like the run was discarded.
    if ( ctx.session && ctx.session->state() == SimulationSession::State::Finished ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::success() );
        ImGui::TextWrapped( "The previous run finished. Its panels, plots and tracked series are kept as "
                            "results; launching again replaces them." );
        ImGui::PopStyleColor();
        ImGui::Separator();
    }

    // Two tabs: Configure (system, workspace, grid, device, solver and launch
    // inline sections) and Project (import + additive export-at-end). The
    // Project tab can be force-selected from the menu / a boot --project import
    // via tabBar()'s force index.
    tabBar( ctx, "##setup_tabs", tabs( ctx ), force_tab );

    endWindow();
}

std::vector<TabPage> SetupWindow::tabs( GuiContext& ctx ) {
    (void)ctx;
    return {
        { "Configure", [this]( GuiContext& c ) { renderConfigureTab( c ); } },
        { "Project", [this]( GuiContext& c ) { renderProjectTab( c ); } },
    };
}

void SetupWindow::renderConfigureTab( GuiContext& ctx ) {
    // --- group bodies (moved verbatim from the former section renderers) ------
    auto body_system = [&]() {
    System::SystemCatalog& cat    = ctx.catalog;
    const std::string      active = ctx.system().system_name;

    formLabel( "System" );

    // A row of selector cards instead of a dropdown: built-ins are always
    // present and few, external files append. Each card shows the document's
    // friendly title and description (from its -- System -- section). Clicking a
    // card selects it for the NEXT launch; nothing runs until the Launch button
    // is pressed (a system switch rebuilds the session, so it must not fire from
    // the picker).
    constexpr float kCardW = 230.f;
    const float  spacing   = ImGui::GetStyle().ItemSpacing.x;
    const float  start_x   = ImGui::GetCursorPosX();
    const float  right_lim = start_x + ImGui::GetContentRegionAvail().x;
    const ImVec2 wp        = ImGui::GetWindowPos();
    float        right_edge = start_x;
    bool         first      = true;

    const auto& entries = cat.entries();
    for ( std::size_t ei = 0; ei < entries.size(); ++ei ) {
        const auto& e = entries[ei];
        if ( !first && right_edge + spacing + kCardW <= right_lim ) ImGui::SameLine();

        const bool is_active   = ( e.selection == active );
        const bool is_selected = ( e.selection == ctx.setup.selected_system ) && !is_active;
        // Loaded files are marked with a trailing "*"; built-ins stand alone.
        const std::string title = e.label + ( e.builtin ? "" : " *" );
        const std::string id    = title + "##setup_sys_" + std::to_string( ei );
        const std::string tip   = ( e.builtin ? std::string( "Built-in system" ) : ( "Loaded file: " + e.path ) ) +
                                  "\nClick to select for the next launch.";
        if ( selectCard( id.c_str(), e.description.c_str(), is_selected, is_active, Theme::accent(),
                         tip.c_str(), kCardW ) ) {
            // Clicking the active card clears any staging; clicking a different
            // one stages it. Either way the switch itself waits for Launch.
            ctx.setup.selected_system = is_active ? active : e.selection;
            ctx.setup.system_error.clear();
        }
        const ImVec2 mx = ImGui::GetItemRectMax();
        right_edge      = mx.x - wp.x;
        first           = false;
    }

    // "Load file..." rides the same wrapped row.
    {
        const float bw = ImGui::CalcTextSize( "Load file..." ).x + 2.f * ImGui::GetStyle().FramePadding.x;
        if ( !first && right_edge + spacing + bw <= right_lim ) ImGui::SameLine();
        if ( ghostButton( "Load file...##setup_system_load" ) ) {
            const std::string picked = pickSystemOpenPath( ctx.system().filehandler.workspacePath );
            if ( !picked.empty() ) {
                std::string err;
                if ( cat.addFile( picked, err ) ) {
                    ctx.setup.selected_system = picked;
                    ctx.setup.system_error.clear();
                } else {
                    ctx.setup.system_error = err;
                    ctx.notifications.push( NotificationLevel::Error, "System load failed", err );
                }
            }
        }
    }
    attachTooltip( "Load a .system file and add it to the list." );

    const std::string staged     = ctx.setup.selected_system;
    const int         staged_idx = cat.indexOf( staged );

    // `cat.addFile()` above may have reallocated the catalogue's vector, so
    // `entries` (bound before the button) must not be used past it. Re-fetch
    // through `cat.entries()` here.
    if ( staged_idx >= 0 && !cat.entries()[(std::size_t)staged_idx].valid ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::danger() );
        ImGui::TextWrapped( "%s", cat.entries()[(std::size_t)staged_idx].error.c_str() );
        ImGui::PopStyleColor();
    }
    if ( !ctx.setup.system_error.empty() ) {
        ImGui::PushStyleColor( ImGuiCol_Text, Theme::danger() );
        ImGui::TextWrapped( "%s", ctx.setup.system_error.c_str() );
        ImGui::PopStyleColor();
    }

    // Selecting a system never starts a run: the switch is applied by Launch
    // below (composeSystemSwitchRunstring). Here we only report the staged
    // choice so the row reads clearly.
    if ( staged_idx >= 0 && !staged.empty() && staged != active )
        ImGui::TextDisabled( "Selected: %s - press Launch to switch.", staged.c_str() );
    else
        ImGui::TextDisabled( "Active system: %s", active.c_str() );
    };

    auto body_workspace = [&]() {
    auto& sys = ctx.system();

    if ( !workspace_synced_ ) {
        std::strncpy( workspace_buf_, sys.filehandler.workspacePath.c_str(), sizeof( workspace_buf_ ) - 1 );
        workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
        workspace_synced_                            = true;
    }

    // Committing the edit: normalise the trailing separator the way
    // FileHandler::init does, and move BOTH paths. outputPath may legitimately
    // be moved here because no run exists yet — initializeSolver() gives the
    // launch its own <workspace>/run_NNN/ afterwards.
    const auto commit = [&]() {
        std::string p( workspace_buf_ );
        if ( p.empty() ) p = "data";
        if ( p.back() != '/' && p.back() != '\\' ) p += "/";
        sys.filehandler.workspacePath = p;
        sys.filehandler.outputPath    = p;
        std::strncpy( workspace_buf_, p.c_str(), sizeof( workspace_buf_ ) - 1 );
        workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
    };

    ImGui::SetNextItemWidth( -110.f );
    if ( ImGui::InputText( "##setup_workspace", workspace_buf_, sizeof( workspace_buf_ ),
                           ImGuiInputTextFlags_EnterReturnsTrue ) )
        commit();
    attachTooltip( "Everything this session writes lives under this folder (--path).\n"
                   "Each launch gets its own run_NNN/ subfolder; saved layouts and\n"
                   "configs stay at the workspace root." );

    ImGui::SameLine();
    if ( ghostButton( "Browse...##setup_ws", ImVec2( 100.f, 0.f ) ) ) {
        const std::string picked = pickDirectoryPath( sys.filehandler.workspacePath );
        if ( !picked.empty() ) {
            std::strncpy( workspace_buf_, picked.c_str(), sizeof( workspace_buf_ ) - 1 );
            workspace_buf_[sizeof( workspace_buf_ ) - 1] = '\0';
            commit();
        }
    }

    ImGui::TextDisabled( "Run output: %srun_NNN/", sys.filehandler.workspacePath.c_str() );
    };

    auto body_grid = [&]() {
    auto& sys    = ctx.system();
    auto& staged = ctx.setup.staged;

    const float content_right = formLeft() + ImGui::GetContentRegionAvail().x;

    stagedInt2Row( "Grid size", nullptr, "--N", "Grid points Nx Ny, e.g. 400 400.", staged,
                   grid_link_, /*omit_if_zero=*/false );
    stagedInt2Row( "System size", "\xC2\xB5m", "--L", "Physical size Lx Ly in micrometres, e.g. 40 40.",
                   staged, system_link_, /*omit_if_zero=*/false );
    stagedCombo2Row( "Boundary", "--boundary", "x and y: zero or periodic.", staged );

    // Reset: right-aligned on the boundary row, next to the settings (not on a
    // line of its own beneath the fields).
    const float bw = ImGui::CalcTextSize( ICON_ROTATE_LEFT ).x + 2.f * ImGui::GetStyle().FramePadding.x;
    ImGui::SameLine();
    ImGui::SetCursorPosX( std::max( content_right - bw, ImGui::GetCursorPosX() ) );
    if ( ghostButton( ICON_ROTATE_LEFT "##setup_reseed" ) )
        ctx.setup.seedFrom( sys );
    attachTooltip( "Reset: discard the staged edits and read these fields back from the loaded configuration." );
    };

    auto body_device = [&]() {
    auto& sys = ctx.system();

    // Precision: the DRY single-select segmented bar.
    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--precision" );
        static const char* kPrec[]    = { "fp16", "fp32", "fp64" };
        // d->tooltip is one string for the whole precision parameter, so repeat it
        // on every segment: the bar shows the hovered segment's own tooltip.
        const char*        ptip       = ( d && d->tooltip ) ? d->tooltip : nullptr;
        const SegmentItem  items[]    = { { kPrec[0], Theme::accent(), ptip },
                                          { kPrec[1], Theme::accent(), ptip },
                                          { kPrec[2], Theme::accent(), ptip } };
        const std::string  cur        = DSL::precisionCeilingName( sys.precision );
        int                sel        = 1;
        for ( int i = 0; i < 3; ++i )
            if ( cur == kPrec[i] ) { sel = i; break; }

        formLabel( "Precision" );
        if ( segmentedSingle( "##setup_precision", items, 3, sel ) && d )
            setInSetup( sys, *d, ParamValue{ std::string( kPrec[sel] ) } );
        formRowEnd();
    }

    // Backend: large colour-coded cards (cuda green, vulkan red), each showing
    // the vendor driver version the backend can report.
    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--backend" );

        formLabel( "Backend" );
        constexpr float kCardW = 175.f;
        const float  spacing    = ImGui::GetStyle().ItemSpacing.x;
        const float  start_x    = ImGui::GetCursorPosX();
        const float  right_lim  = start_x + ImGui::GetContentRegionAvail().x;
        const ImVec2 wp         = ImGui::GetWindowPos();
        float        right_edge = start_x;
        bool         first      = true;
        for ( const auto& b : BackendRegistry::all() ) {
            const std::string name( b.name );
            ImVec4            color = Theme::accent();
            if ( name == "cuda" )        color = Theme::success();
            else if ( name == "vulkan" ) color = Theme::danger();

            // Driver version inside the card; fall back to the precision set.
            std::string subtitle;
            if ( Compute::Device::count( name ) <= 0 ) {
                subtitle = "no device";
            } else {
                const auto info = Compute::Device::info( name, 0 );
                for ( const auto& dd : info.details )
                    if ( dd.first == "Driver Version" ) { subtitle = "Driver " + dd.second; break; }
                if ( subtitle.empty() ) subtitle = BackendRegistry::precisionString( b );
            }

            if ( !first && right_edge + spacing + kCardW <= right_lim ) ImGui::SameLine();

            const bool sel = ( sys.backend == name );
            if ( selectCard( ( name + "##setup_backend_" + name ).c_str(), subtitle.c_str(), sel, sel,
                             color, BackendRegistry::precisionString( b ).c_str(), kCardW ) ) {
                if ( d && !sel ) setInSetup( sys, *d, ParamValue{ name } );
            }
            const ImVec2 mx = ImGui::GetItemRectMax();
            right_edge      = mx.x - wp.x;
            first           = false;
        }
    }

    // Device: the SELECTED backend's devices, as the DRY selector.
    {
        const ParameterDescriptor* d = ParameterRegistry::findParameter( "--gpu" );
        const int                  n = Compute::Device::count( sys.backend );
        formLabel( "Device" );
        if ( n <= 0 ) {
            ImGui::TextColored( Theme::warning(), "No %s devices visible", sys.backend.c_str() );
        } else if ( d ) {
            std::vector<std::string> labels;
            std::vector<std::string> descs;
            std::vector<SegmentItem> items;
            labels.reserve( (std::size_t)n );
            descs.reserve( (std::size_t)n );
            items.reserve( (std::size_t)n );
            for ( int i = 0; i < n; ++i ) {
                const auto info = Compute::Device::info( sys.backend, i );
                labels.push_back( std::to_string( i ) + " - " + info.name );
                // Each device's own description, shown when its segment is hovered.
                descs.push_back( info.description.empty() ? info.name : info.description );
                items.push_back( SegmentItem{ labels.back().c_str(), Theme::accent(),
                                              descs.back().c_str() } );
            }
            int sel = ( sys.cuda_device >= 0 && sys.cuda_device < n ) ? sys.cuda_device : 0;
            if ( segmentedSingle( "##setup_gpu", items.data(), n, sel ) && sel != sys.cuda_device )
                setInSetup( sys, *d, ParamValue{ sel } );
            formRowEnd();
        }
    }
    };

    auto body_solver = [&]() { stagedSolverSection( ctx ); };

    auto body_launch = [&]() {
    auto& sys = ctx.system();

    (void)labeledSwitch( "Start paused", ctx.setup.start_paused, "##setup_startpaused" );
    attachTooltip( "Create the solver and stop before the first step, so pumps, envelopes and\n"
                   "views can be set up against a real grid before time advances." );

    // With a staged import the launch config is built on the imported project's
    // base (CLI>project precedence), not the boot system; otherwise it is the
    // live configuration. Either way the staged structural edits are merged in.
    // A system staged in the picker switches only when this Launch fires (the
    // picker itself never runs): composeSystemSwitchRunstring keeps the general
    // settings and drops the system-specific lines the new document may not
    // declare.
    const bool switch_system = !ctx.setup.import_staged && !ctx.setup.selected_system.empty()
                               && ctx.setup.selected_system != sys.system_name;
    const std::string runstring =
        ctx.setup.import_staged ? composeLaunchRunstringFromBase( ctx.setup.import_runstring, ctx.setup.staged )
        : switch_system ? composeSystemSwitchRunstring( sys, ctx.setup.selected_system, ctx.setup.staged )
                        : composeLaunchRunstring( sys, ctx.setup.staged );

    // Keep the editable buffer in sync with the composed configuration, unless
    // the user has edited it: edits win until the reset icon re-syncs. The
    // buffer keeps spare capacity so it can be typed into.
    const auto syncRunstring = [&]( const std::string& text ) {
        const std::size_t cap = std::max<std::size_t>( text.size() + 2048, 8192 );
        runstring_buf_.assign( cap, '\0' );
        std::copy( text.begin(), text.end(), runstring_buf_.begin() );
    };
    if ( runstring != runstring_cache_ ) {
        runstring_cache_ = runstring;
        if ( !runstring_dirty_ ) syncRunstring( runstring_cache_ );
    }
    // The exact text Launch/Validate/Copy act on: the edited box when dirty,
    // otherwise the freshly-composed configuration.
    const std::string effective =
        runstring_buf_.empty() ? runstring_cache_ : std::string( runstring_buf_.data() );

    if ( ghostButton( "Validate", ImVec2( 110.f, 0.f ) ) ) {
        // Host-side only, and it constructs nothing that survives: the candidate
        // SystemParameters prepareLaunch() builds is destroyed when `check` goes
        // out of scope. No device is touched.
        LaunchCandidate check = prepareLaunch( effective );
        setLaunchReport( check.ok(), std::move( check.errors ), std::move( check.warnings ) );
    }
    attachTooltip( "Parse and range-check this configuration without starting anything." );

    ImGui::SameLine();
    {
        // A launch now builds its session on a worker thread; the window stays
        // interactive, and Launch is disabled until the result is adopted.
        ScopedDisabled lock( ctx.launch_busy );
        if ( accentButton( ctx.launch_busy ? "Launching..." : "Launch", ImVec2( 110.f, 0.f ) ) ) {
            // Deferred on purpose: honouring it here would replace the session — and
            // therefore the SystemParameters this very render call is reading — from
            // inside the frame that is drawing it. GuiApp consumes it at the same
            // boundary it consumes pending_stop.
            ctx.pending_launch = effective;
            have_report_       = false;
        }
    }
    attachTooltip( "Validate, build a fresh session from this runstring and start it." );
    if ( ctx.launch_busy ) {
        ImGui::SameLine();
        ImGui::TextDisabled( "%s", ctx.launch_stage && *ctx.launch_stage ? ctx.launch_stage
                                                                        : "Preparing run..." );
        ImGui::SameLine();
        const ImColor spin_col( Theme::accent() );
        ImSpinner::SpinnerDots( "##launch_spin", &launch_spinner_, 4.f, 2.f, spin_col, 1.6f, 8 );
    }

    if ( have_report_ ) {
        ImGui::Separator();
        if ( report_ok_ && report_errors_.empty() )
            ImGui::TextColored( Theme::success(), "Configuration is valid." );
        for ( const auto& e : report_errors_ )
            ImGui::TextWrapped( "%s", ( "[error] " + e ).c_str() );
        for ( const auto& w : report_warnings_ )
            ImGui::TextWrapped( "%s", ( "[note] " + w ).c_str() );
    }

    ImGui::SeparatorText( "Runstring for this launch" );
    if ( runstring_dirty_ )
        ImGui::TextColored( Theme::warning(), "Edited: this exact text is what Launch will run." );
    else
        ImGui::TextDisabled( "Full configuration; edit it below, or use the Parameters window." );

    if ( ghostButton( "Copy to Clipboard##setup_copy" ) )
        ImGui::SetClipboardText( effective.c_str() );
    ImGui::SameLine();
    if ( ghostButton( "Save as Config...##setup_save" ) )
        ctx.windows.projects.openSaveConfig( effective );
    ImGui::SameLine();
    if ( ghostButton( "Parameters##setup_params" ) )
        ctx.windows.parameters.open = true;
    attachTooltip( "Open the Parameters window to edit physics, time and output." );
    ImGui::SameLine();
    if ( ghostButton( ICON_ROTATE_LEFT "##setup_runstring_reset" ) ) {
        runstring_dirty_ = false;
        runstring_cache_ = runstring;
        syncRunstring( runstring );
    }
    attachTooltip( "Reset the runstring to the configuration above." );

    const float avail_y = ImGui::GetContentRegionAvail().y;
    if ( ImGui::InputTextMultiline( "##setup_runstring", runstring_buf_.data(), runstring_buf_.size(),
                                    ImVec2( -1.f, avail_y > 80.f ? avail_y : 80.f ) ) )
        runstring_dirty_ = true;
    };

    // --- inline sections: each group renders in place, in original order -----
    sectionHeader( "System" );
    body_system();

    sectionHeader( "Workspace" );
    body_workspace();

    sectionHeader( "Grid & allocation" );
    body_grid();

    // Device, solver and launch shape are one combined block: precision, backend
    // and device sit directly above the scheme and its launch shape.
    sectionHeader( "Hardware, solver & launch shape" );
    body_device();
    body_solver();

    sectionHeader( "Launch" );
    body_launch();
}

namespace {
void setPathBuf( char* buf, std::size_t cap, const std::string& s ) {
    std::strncpy( buf, s.c_str(), cap - 1 );
    buf[cap - 1] = '\0';
}
std::string gridLabel( const PhoenixManifest& m ) {
    if ( m.N.size() < 2 ) return "";
    return std::to_string( m.N[0] ) + "\u00d7" + std::to_string( m.N[1] );
}
} // namespace

void SetupWindow::renderProjectTab( GuiContext& ctx ) {
    // --- group bodies (moved verbatim from the former section renderers) ------
    auto body_import = [&]() {
    // A staged import: show what will change, let the user Launch (or edit).
    if ( ctx.setup.import_staged ) {
        ImGui::TextColored( Theme::success(), "Import staged: %s",
                            ctx.setup.import_directive.file.c_str() );
        ImGui::TextDisabled( "The project config is the base; it is overlaid by these CLI arguments and your "
                             "edits. Edits to the grid rescale the restored matrices on Launch." );
        if ( !ctx.setup.import_diff.empty() ) {
            ImGui::SeparatorText( "What changed" );
            for ( const auto& l : ctx.setup.import_diff )
                ImGui::BulletText( "%s", l.c_str() );
        }
        if ( ghostButton( "Clear import##setup_clearimport" ) ) {
            // Clear only the staged import; keep the export-at-end and start-paused
            // settings.
            ctx.setup.import_staged       = false;
            ctx.setup.imported            = PhoenixLoadData{};
            ctx.setup.import_directive    = ProjectDirective{};
            ctx.setup.import_runstring.clear();
            ctx.setup.import_diff.clear();
            ctx.setup.import_log.clear();
            import_manifest_loaded_ = false;
            last_import_loaded_.clear();
            import_path_[0] = '\0';
        }
        return;
    }

    ImGui::InputText( "File##setup_import_path", import_path_, sizeof( import_path_ ) );
    ImGui::SameLine();
    if ( ghostButton( "Browse...##setup_import_browse" ) ) {
        const std::string p = pickProjectOpenPath( ctx.system().filehandler.workspacePath );
        if ( !p.empty() ) setPathBuf( import_path_, sizeof( import_path_ ), p );
    }
    readImportManifestIfChanged();

    if ( import_manifest_loaded_ ) {
        const auto& m = import_manifest_;
        ImGui::TextWrapped( "Profile: %s   |   Grid: %s   |   Precision: %s   |   Iterator: %s",
                            m.profile.c_str(), gridLabel( m ).c_str(), m.precision.c_str(),
                            m.iterator.c_str() );
        if ( !m.backend.empty() )
            ImGui::TextWrapped( "Backend: %s   |   Device: %s", m.backend.c_str(), m.device.c_str() );

        ImGui::SeparatorText( "Restore" );
        {
            ScopedDisabled lock( import_mode_ != 0 );
            if ( !m.matrices.empty() )
                (void)labeledSwitch( "Matrices (wavefunction / reservoir)", import_restore_matrices_,
                                     "##import_matrices" );
            if ( m.profile != "config-only" )
                (void)labeledSwitch( "Live state (time, iteration, \xCE\x94t, RNG)", import_restore_state_,
                                     "##import_state" );
        }
        if ( m.has_layout )
            (void)labeledSwitch( "Window layout", import_restore_layout_, "##import_layout" );
        if ( m.has_timeline )
            (void)labeledSwitch( "Change timeline", import_restore_timeline_, "##import_timeline" );
        if ( !m.snapshots.empty() )
            (void)labeledSwitch( "Snapshots", import_restore_snapshots_, "##import_snapshots" );

        ImGui::SeparatorText( "Mode" );
        const SegmentItem mode_items[] = { { "Resume (continue from saved state)", Theme::accent() },
                                           { "Replay from t=0", Theme::accent() } };
        (void)segmentedSingle( "##import_mode", mode_items, 2, import_mode_ );
        if ( import_mode_ != 0 ) {
            import_restore_matrices_ = false;
            import_restore_state_    = false;
        }
    } else if ( import_path_[0] ) {
        ImGui::TextColored( Theme::danger(), "%s",
                            "Pick a valid .phoenix project to review it." );
    }

    ImGui::Separator();
    {
        ScopedDisabled lock( !import_manifest_loaded_ );
        if ( ghostButton( "Import (stage)##setup_import_stage", ImVec2( 150.f, 0.f ) ) )
            raiseImport( ctx, /*run_now=*/false );
        ImGui::SameLine();
        if ( accentButton( "Import & run now##setup_import_run", ImVec2( 150.f, 0.f ) ) )
            raiseImport( ctx, /*run_now=*/true );
    }
    attachTooltip( "Import stages the project into this configuration (review the diff).\n"
                   "Import & run now also launches it — paused after the restored state." );
    };

    auto body_export = [&]() {
    auto& setup = ctx.setup;
    (void)labeledSwitch( "Export .phoenix project at end", setup.export_project, "##setup_export_project" );
    ImGui::TextDisabled( "Additive: the run still writes its workspace folder; this also writes a project." );

    {
        ScopedDisabled lock( !setup.export_project );
        if ( !export_synced_ ) {
            setPathBuf( export_buf_, sizeof( export_buf_ ), setup.export_path );
            export_synced_ = true;
        }
        ImGui::SetNextItemWidth( -1.f );
        if ( ImGui::InputText( "##setup_export_path", export_buf_, sizeof( export_buf_ ) ) )
            setup.export_path = export_buf_;
    }
    attachTooltip( "Empty = <--path>/<name>.phoenix" );
    };

    // --- inline sections: import review then the additive export-at-end ------
    ImGui::SeparatorText( "Import project" );
    body_import();

    ImGui::SeparatorText( "Export at end" );
    body_export();
}

void SetupWindow::raiseImport( GuiContext& ctx, bool run_now ) {
    if ( import_path_[0] == '\0' ) return;
    ProjectDirective d;
    d.verb    = ProjectDirective::Verb::Import;
    d.file    = import_path_;
    d.replay  = import_mode_ != 0;
    ctx.pending_setup_import = SetupImportRequest{ d, run_now,
                                                   import_restore_matrices_, import_restore_state_,
                                                   import_restore_layout_, import_restore_snapshots_,
                                                   import_restore_timeline_ };
    have_report_ = false;
}

void SetupWindow::readImportManifestIfChanged() {
    if ( std::string( import_path_ ) == last_import_loaded_ ) return;
    last_import_loaded_        = import_path_;
    import_manifest_loaded_    = false;
    if ( import_path_[0] == '\0' ) return;

    std::string err;
    if ( !PhoenixProject::readManifest( import_path_, import_manifest_, err ) ) {
        import_manifest_loaded_ = false;
        return;
    }
    import_manifest_loaded_    = true;
    import_mode_               = 0;
    import_restore_matrices_   = !import_manifest_.matrices.empty();
    import_restore_state_      = import_manifest_.profile != "config-only";
    import_restore_layout_     = import_manifest_.has_layout;
    import_restore_timeline_   = import_manifest_.has_timeline;
    import_restore_snapshots_  = !import_manifest_.snapshots.empty();
}


} // namespace PHOENIX::Gui

#endif // SFML_RENDER
