/**
 * @file setup_staged_solver.cpp
 * @brief Setup window `--solver` editor: staged value parsing, serialisation and its form rows.
 */

#ifdef SFML_RENDER

#include "gui/windows/detail/setup_form.hpp"

#include <algorithm>
#include <string>
#include <vector>
#include "imgui.h"

#include "dsl/stencil_emitter.hpp"
#include "solver/solver_factory.hpp"

#include "gui/core/gui_context.hpp"
#include "gui/core/launch_runstring.hpp"
#include "gui/core/theme_palette.hpp"
#include "gui/widgets/controls.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "gui/widgets/plot_controls.hpp"
#include "gui/core/layout_tokens.hpp"
#include "gui/widgets/value_format.hpp"

namespace PHOENIX::Gui::setup_form {

namespace {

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
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when the scheme changed.
 */
bool stagedSchemeRow( SystemParameters& s ) {
    bool changed = false;
    std::vector<std::string> schemes;
    for ( const auto& e : SolverFactory::available_solvers() ) schemes.push_back( e.first );
    int sel = 0;
    for ( int i = 0; i < (int)schemes.size(); ++i )
        if ( schemes[i] == s.iterator ) { sel = i; break; }
    std::vector<const char*> items;
    for ( auto& x : schemes ) items.push_back( x.c_str() );
    formLabel( "Scheme" );
    ImGui::SetNextItemWidth( -1.f );
    if ( ImGui::Combo( "##setup_solver_scheme", &sel, items.data(), (int)items.size() ) && !schemes.empty() ) {
        s.iterator = schemes[(std::size_t)sel];
        changed    = true;
    }
    attachTooltip( "Time-stepping scheme. Adaptive schemes additionally offer the 'adaptive' keyword." );
    return changed;
}

/**
 * @brief Draws the execution-mode selector; leaving the fused modes clears the tile.
 * Shows the reason underneath when the solver factory would run the requested fused mode sequentially.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when the mode changed.
 */
bool stagedModeRow( SystemParameters& s ) {
    static const ExecutionMode kModes[] = { ExecutionMode::Sequential, ExecutionMode::Fused, ExecutionMode::Auto };
    int mode = 1;
    for ( int i = 0; i < 3; ++i )
        if ( kModes[i] == s.execution_mode ) mode = i;
    formLabel( "Execution" );
    const SegmentItem items[] = {
        { "sequential", Theme::accent(), "Global-intermediate path: each RK stage writes a global intermediate." },
        { "fused", Theme::accent(), "Fused: dependent RK stages run in one tiled kernel per subgrid." },
        { "auto", Theme::accent(), "Auto: with --autotune, measure fused vs sequential and pick the faster." },
    };
    const bool changed = segmentedSingle( "##setup_solver_mode", items, 3, mode );
    if ( changed ) {
        s.execution_mode          = kModes[mode];
        s.execution_mode_explicit = true;
        if ( s.execution_mode == ExecutionMode::Sequential ) s.fused_tile_explicit = false;
    }
    formRowEnd();
    if ( s.execution_mode != ExecutionMode::Sequential ) {
        if ( const char* reason = SolverFactory::sequentialFallbackReason( s ) ) {
            formLabel( "" );
            ImGui::TextDisabled( "Runs sequential: %s", reason );
            formRowEnd();
        }
    }
    return changed;
}

/**
 * @brief Draws the adaptive switch and its tolerance and step-bound rows.
 * A scheme that is not adaptive forces the flag off. A maximum step of 0 leaves the
 * scheme's stability bound in charge.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when any value changed.
 */
bool stagedAdaptiveRows( SystemParameters& s ) {
    bool changed = false;
    if ( solverIsAdaptive( s.iterator ) ) {
        formLabel( "Adaptive \xCE\x94t" );
        if ( switchControl( "##setup_solver_adaptive", s.use_adaptive_timestep ) ) changed = true;
        attachTooltip( "Use the embedded error estimate's variable timestep." );
        if ( s.use_adaptive_timestep ) {
            double tol = (double)s.tolerance;
            formLabel( "Tolerance" );
            ImGui::SetNextItemWidth( Layout::fieldMd() );
            if ( dragOrEditDouble( "##setup_solver_tol", &tol, 1e-5f, 1e-12, 1.0, "%.1e" ) ) {
                s.tolerance = (Type::real)tol;
                changed     = true;
            }
            attachTooltip( "Adaptive error tolerance (--solver ... adaptive tol)." );
            formRowEnd();

            double dt_min = (double)s.dt_min;
            formLabel( axisLabel( "Min \xCE\x94t", Unit::Kind::Time ).c_str() );
            ImGui::SetNextItemWidth( Layout::fieldMd() );
            if ( dragOrEditDouble( "##setup_solver_dtmin", &dt_min, 1e-4f, 0.0, 1e6 ) ) {
                s.dt_min = (Type::real)dt_min;
                changed  = true;
            }
            attachTooltip( "Adaptive timestep floor (--solver ... adaptive min)." );
            formRowEnd();

            double dt_max = s.dt_max_explicit ? (double)s.dt_max : 0.0;
            formLabel( axisLabel( "Max \xCE\x94t", Unit::Kind::Time ).c_str() );
            ImGui::SetNextItemWidth( Layout::fieldMd() );
            if ( dragOrEditDouble( "##setup_solver_dtmax", &dt_max, 1e-2f, 0.0, 1e9 ) ) {
                s.dt_max_explicit = dt_max > 0.0;
                if ( s.dt_max_explicit ) s.dt_max = (Type::real)dt_max;
                changed = true;
            }
            attachTooltip( "Adaptive timestep ceiling (--solver ... adaptive max). 0 = the scheme's stability bound." );
            formRowEnd();
        }
    } else if ( s.use_adaptive_timestep ) {
        s.use_adaptive_timestep = false;
        changed                 = true;
    }
    return changed;
}

/**
 * @brief Draws the threads-per-block row.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @param[in] auto_block [int] Block size the manual field is seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedBlockRow( SystemParameters& s, int auto_block ) {
    bool changed = false;
    formLabel( "Threads per block" );
    const SegmentItem am_items[] = {
        { "auto", Theme::accent(), "Auto: pick the block size from a shared-memory fit probe (or --autotune)." },
        { "manual", Theme::accent(), "Manual: use the block size typed in the field." },
    };
    int am = s.block_size_explicit ? 1 : 0;
    if ( segmentedSingle( "##setup_solver_bs_am", am_items, 2, am ) ) {
        s.block_size_explicit = ( am == 1 );
        if ( am == 1 ) s.block_size = (Type::uint32)auto_block;
        changed = true;
    }
    if ( am == 1 ) {
        int bs = (int)s.block_size;
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldMd() );
        if ( dragOrEditInt( "##setup_solver_bs", &bs, 1.f, 1, 4096 ) ) {
            s.block_size = (Type::uint32)bs;
            changed      = true;
        }
        attachTooltip( "Threads per kernel block." );
    } else {
        formRowEnd();
    }
    return changed;
}

/**
 * @brief Draws a two-integer launch-shape row (subgrid or fused tile).
 * @param[in] label [const char*] Row label.
 * @param[in] id [const std::string&] ImGui id prefix of the widgets.
 * @param[in] auto_tip [const char*] Tooltip of the "auto" segment.
 * @param[in] manual_tip [const char*] Tooltip of the "manual" segment.
 * @param[in] field_tip [const char*] Tooltip of the value fields.
 * @param[in,out] manual [bool&] Whether the pair is set explicitly.
 * @param[in,out] c [Type::uint32&] Columns.
 * @param[in,out] r [Type::uint32&] Rows.
 * @param[in] auto_c [int] Columns the manual fields are seeded with.
 * @param[in] auto_r [int] Rows the manual fields are seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedPairRow( const char* label, const std::string& id, const char* auto_tip, const char* manual_tip,
                    const char* field_tip, bool& manual, Type::uint32& c, Type::uint32& r, int auto_c,
                    int auto_r ) {
    bool changed = false;
    formLabel( label );
    const SegmentItem am_items[] = {
        { "auto", Theme::accent(), auto_tip },
        { "manual", Theme::accent(), manual_tip },
    };
    int am = manual ? 1 : 0;
    if ( segmentedSingle( ( id + "_am" ).c_str(), am_items, 2, am ) ) {
        manual = ( am == 1 );
        if ( manual ) { c = (Type::uint32)auto_c; r = (Type::uint32)auto_r; }
        changed = true;
    }
    if ( am == 1 ) {
        int ci = (int)c, ri = (int)r;
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        if ( dragOrEditInt( ( id + "_c" ).c_str(), &ci, 1.f, 1, 1024 ) ) { c = (Type::uint32)ci; changed = true; }
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldSm() );
        if ( dragOrEditInt( ( id + "_r" ).c_str(), &ri, 1.f, 1, 1024 ) ) { r = (Type::uint32)ri; changed = true; }
        attachTooltip( "%s", field_tip );
    } else {
        formRowEnd();
    }
    return changed;
}

/**
 * @brief Draws the batch selector and, for a fixed batch, its step count.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when the value changed.
 */
bool stagedBatchRow( SystemParameters& s ) {
    bool changed = false;
    static const SegmentItem batch_items[] = {
        { "auto", Theme::accent(),
          "Auto: largest step count up to the cap that reaches the next output boundary." },
        { "nobatch", Theme::accent(), "No batching: one kernel submission per step." },
        { "fixed", Theme::accent(), "Fixed: fold this many steps into one recorded plan (one submission)." },
    };
    int sel = !s.batch_explicit ? 0 : ( s.batch_mode == BatchMode::Off ? 1 : ( s.batch_mode == BatchMode::Fixed ? 2 : 0 ) );
    formLabel( "Batch" );
    if ( segmentedSingle( "##setup_solver_batch", batch_items, 3, sel ) ) {
        s.batch_explicit = ( sel != 0 );
        s.batch_mode     = sel == 0 ? BatchMode::Auto : ( sel == 1 ? BatchMode::Off : BatchMode::Fixed );
        if ( s.batch_mode == BatchMode::Fixed && s.batch_steps == 0 ) s.batch_steps = 16;
        changed = true;
    }
    if ( s.batch_explicit && s.batch_mode == BatchMode::Fixed ) {
        int steps = (int)s.batch_steps;
        ImGui::SameLine();
        ImGui::SetNextItemWidth( Layout::fieldMd() );
        if ( dragOrEditInt( "##setup_solver_batch_n", &steps, 1.f, 1, 1000000 ) ) {
            s.batch_steps = (Type::uint32)steps;
            changed       = true;
        }
        attachTooltip( "Fixed steps folded into one recorded plan." );
    } else {
        formRowEnd();
    }
    return changed;
}

/**
 * @brief Draws the Hamiltonian stencil selector.
 * The choices are the DSL's stencil names, so a stencil added there appears here.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when the stencil changed.
 */
bool stagedStencilRow( SystemParameters& s ) {
    const auto& names = DSL::hamiltonianStencilNames();
    std::vector<SegmentItem> items;
    items.push_back( { "default", Theme::accent(), "Leave the stencil to the system (five-cell unless its body names one)." } );
    for ( const auto& n : names )
        items.push_back( { n.c_str(), Theme::accent(),
                           "Built-in 2D Laplacian for hamilton_2d / derivative_stencil_2d (--solver ... hamilton)." } );
    int sel = 0;
    if ( s.hamilton_stencil_explicit )
        for ( std::size_t i = 0; i < names.size(); ++i )
            if ( names[i] == s.hamilton_stencil ) sel = (int)i + 1;
    formLabel( "Stencil" );
    const bool changed = segmentedSingle( "##setup_solver_stencil", items.data(), (int)items.size(), sel );
    if ( changed ) {
        s.hamilton_stencil_explicit = ( sel != 0 );
        if ( sel != 0 ) s.hamilton_stencil = names[(std::size_t)sel - 1];
    }
    formRowEnd();
    return changed;
}

/**
 * @brief The values the manual launch-shape fields are seeded with when "auto" is switched to "manual".
 */
struct AutoShape {
    int block  = 256; ///< Threads per block.
    int sub_c  = 1;   ///< Subgrid columns.
    int sub_r  = 1;   ///< Subgrid rows.
    int tile_c = 1;   ///< Fused tile columns.
    int tile_r = 1;   ///< Fused tile rows.
};

/**
 * @brief Resolves what "auto" currently means for each launch-shape field.
 * @param[in] sys [const SystemParameters&] Live parameters holding the tuner's last resolved values.
 * @param[in] s [const SystemParameters&] Parsed solver clause, whose explicit subgrids bound the tile.
 * @return [AutoShape] The seed values of the manual fields.
 */
AutoShape resolveAutoShape( const SystemParameters& sys, const SystemParameters& s ) {
    AutoShape a;
    a.block = sys.block_size > 0 ? (int)sys.block_size : 256;
    a.sub_c = std::max( 1, (int)sys.p.subgrids_columns );
    a.sub_r = std::max( 1, (int)sys.p.subgrids_rows );
    const int base_c = s.subgrids_explicit ? (int)s.p.subgrids_columns : a.sub_c;
    const int base_r = s.subgrids_explicit ? (int)s.p.subgrids_rows : a.sub_r;
    a.tile_c         = std::min( 64, std::max( 1, base_c ) );
    a.tile_r         = std::min( 64, std::max( 1, base_r ) );
    if ( sys.fused_tile_c > 0 && sys.fused_tile_r > 0 ) {
        a.tile_c = (int)sys.fused_tile_c;
        a.tile_r = (int)sys.fused_tile_r;
    }
    return a;
}

/**
 * @brief Draws one part of the staged `--solver` clause and writes the clause back when it changed.
 * @param[in,out] ctx [GuiContext&] Context whose setup model holds the staged `--solver` value.
 * @param[in] draw_rows [bool (*)( SystemParameters&, const AutoShape& )] Draws the rows of one part; returns true when a value changed.
 */
void editStagedSolver( GuiContext& ctx, bool ( *draw_rows )( SystemParameters&, const AutoShape& ) ) {
    static ClauseDraft draft;

    std::string&      value = ctx.setup.staged["--solver"];
    SystemParameters& s     = stagedClauseDraft( draft, "--solver", value, &SystemParameters::parseSolverClause );

    if ( draw_rows( s, resolveAutoShape( ctx.system(), s ) ) ) {
        value      = s.toSolverClause();
        draft.text = value;
    }
}

/**
 * @brief Draws the scheme, execution-mode and adaptive-timestep rows.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when any value changed.
 */
bool drawSchemeRows( SystemParameters& s, const AutoShape& ) {
    bool changed = stagedSchemeRow( s );
    changed      = stagedModeRow( s ) || changed;
    changed      = stagedAdaptiveRows( s ) || changed;
    return changed;
}

/**
 * @brief Draws the block, subgrid, fused-tile, batch and stencil rows.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @param[in] a [const AutoShape&] Seeds of the manual fields.
 * @return [bool] true when any value changed.
 */
bool drawShapeRows( SystemParameters& s, const AutoShape& a ) {
    bool changed = stagedBlockRow( s, a.block );
    changed      = stagedPairRow( "Subgrids", "##setup_solver_sg",
                                  "Auto: 1x1 for fused/auto, otherwise the grid's own divisor.",
                                  "Manual: split the main grid into C x R subgrids (both must divide the grid).",
                                  "Subgrid columns C and rows R.", s.subgrids_explicit, s.p.subgrids_columns,
                                  s.p.subgrids_rows, a.sub_c, a.sub_r ) || changed;
    if ( s.execution_mode != ExecutionMode::Sequential )
        changed = stagedPairRow( "Fused tile", "##setup_solver_tile",
                                 "Auto: fit probe / --autotune picks the interior tile.",
                                 "Manual: interior tile (cells) of the fused kernel.",
                                 "Fused tile columns and rows (cells).", s.fused_tile_explicit, s.fused_tile_c,
                                 s.fused_tile_r, a.tile_c, a.tile_r ) || changed;
    changed = stagedBatchRow( s ) || changed;
    changed = stagedStencilRow( s ) || changed;
    return changed;
}

}

void stagedSolverSection( GuiContext& ctx ) {
    editStagedSolver( ctx, &drawSchemeRows );
}

void stagedLaunchShapeSection( GuiContext& ctx ) {
    editStagedSolver( ctx, &drawShapeRows );
}

}

#endif
