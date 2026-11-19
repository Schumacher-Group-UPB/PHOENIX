/**
 * @file setup_staged_solver.cpp
 * @brief Setup window `--solver` editor: staged value parsing, serialisation and its form rows.
 */

#ifdef SFML_RENDER

#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>
#include "imgui.h"

#include "solver/solver_factory.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"

namespace PHOENIX::Gui::setup_form {

namespace {

/**
 * @brief Batch keyword state of a staged `--solver` value.
 */
enum class StagedBatch { Auto, Off, Fixed };

/**
 * @brief `--solver` staged value split into the parts the Setup window edits.
 */
struct StagedSolver {
    std::string scheme; ///< Scheme name; the first token of the staged value.
    std::string mode = "sequential"; ///< Execution mode: sequential, fused or auto.
    bool        adaptive = false; ///< True when the adaptive keyword is present.
    double      tolerance = 0.0; ///< 0 = keyword absent (engine default)
    double      dt_min = 0.0, dt_max = 0.0; ///< 0 = keyword absent
    int         blocksize = 0; ///< 0 = auto (fit probe / tuner)
    int         sub_c = 0, sub_r = 0;   ///< 0 0 = auto
    int         tile_c = 0, tile_r = 0; ///< 0 0 = auto
    StagedBatch batch       = StagedBatch::Auto; ///< Auto omits the keyword (engine default)
    int         batch_steps = 16;                ///< steps per plan when Fixed
};

/**
 * @brief Parses a staged `--solver` token string into its parts.
 * @param[in] value [const std::string&] Staged `--solver` token string.
 * @return [StagedSolver] The parsed parts; unknown tokens are ignored.
 */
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

/**
 * @brief Rebuilds the `--solver` token string from its parts.
 * @param[in] s [const StagedSolver&] Parts to serialise.
 * @return [std::string] The staged value; an empty scheme falls back to RK4.
 */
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

/**
 * @brief True when the solver factory reports the scheme as adaptive.
 * @param[in] scheme [const std::string&] Scheme name as registered in SolverFactory.
 * @return [bool] true when the scheme exists and is adaptive.
 */
bool solverIsAdaptive( const std::string& scheme ) {
    const auto solvers = SolverFactory::available_solvers();
    const auto it = solvers.find( scheme );
    return it != solvers.end() && it->second.is_adaptive;
}

/**
 * @brief Draws the scheme combo.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @return [bool] true when the scheme changed.
 */
bool stagedSchemeRow( StagedSolver& s ) {
    bool changed = false;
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
    return changed;
}

/**
 * @brief Draws the execution-mode selector; leaving the fused modes clears the tile.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @return [bool] true when the mode changed.
 */
bool stagedModeRow( StagedSolver& s ) {
    bool changed = false;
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
        if ( s.mode == "sequential" ) { s.tile_c = 0; s.tile_r = 0; }
        changed = true;
    }
    formRowEnd();
    return changed;
}

/**
 * @brief Draws the adaptive switch and its tolerance and step-bound rows.
 * A scheme that is not adaptive forces the flag off.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @return [bool] true when any value changed.
 */
bool stagedAdaptiveRows( StagedSolver& s ) {
    bool changed = false;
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
        s.adaptive = false;
        changed    = true;
    }
    return changed;
}

/**
 * @brief Draws the threads-per-block row.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @param[in] auto_block [int] Block size the manual field is seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedBlockRow( StagedSolver& s, int auto_block ) {
    bool changed = false;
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
    return changed;
}

/**
 * @brief Draws the subgrid row.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @param[in] auto_sub_c [int] Subgrid columns the manual fields are seeded with.
 * @param[in] auto_sub_r [int] Subgrid rows the manual fields are seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedSubgridRow( StagedSolver& s, int auto_sub_c, int auto_sub_r ) {
    bool changed = false;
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
    return changed;
}

/**
 * @brief Draws the fused-tile row; shown only in the fused and auto modes.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @param[in] auto_tile_c [int] Tile columns the manual fields are seeded with.
 * @param[in] auto_tile_r [int] Tile rows the manual fields are seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedTileRow( StagedSolver& s, int auto_tile_c, int auto_tile_r ) {
    bool changed = false;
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
    return changed;
}

/**
 * @brief Draws the batch selector and, for a fixed batch, its step count.
 * @param[in,out] s [StagedSolver&] Staged solver parts; edited in place.
 * @return [bool] true when the value changed.
 */
bool stagedBatchRow( StagedSolver& s ) {
    bool changed = false;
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
    return changed;
}

}

void stagedSolverSection( GuiContext& ctx ) {
    std::string& value = ctx.setup.staged["--solver"];
    StagedSolver s     = parseStagedSolver( value );
    bool changed       = false;

    auto& sys = ctx.system();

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

    if ( stagedSchemeRow( s ) ) changed = true;
    if ( stagedModeRow( s ) ) changed = true;
    if ( stagedAdaptiveRows( s ) ) changed = true;
    if ( stagedBlockRow( s, auto_block ) ) changed = true;
    if ( stagedSubgridRow( s, auto_sub_c, auto_sub_r ) ) changed = true;
    if ( stagedTileRow( s, auto_tile_c, auto_tile_r ) ) changed = true;
    if ( stagedBatchRow( s ) ) changed = true;

    if ( changed ) value = buildStagedSolver( s );
}

}

#endif
