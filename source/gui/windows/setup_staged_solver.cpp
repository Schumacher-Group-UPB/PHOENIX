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
#include "gui/widgets/kit.hpp"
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
    propertyRow( "Scheme", { nullptr, RowState::Normal, "Time-stepping scheme. Adaptive schemes additionally offer the 'adaptive' keyword.", nullptr, true },
                 [&]( float w ) {
                     if ( items.empty() || !choice( "##setup_solver_scheme", items.data(), (int)items.size(), sel, w ) ) return false;
                     s.iterator = schemes[(std::size_t)sel];
                     changed    = true;
                     return true;
                 } );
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
    static const char* const   kNames[] = { "sequential", "fused", "auto" };
    int mode = 1;
    for ( int i = 0; i < 3; ++i )
        if ( kModes[i] == s.execution_mode ) mode = i;
    const bool changed = propertyRow(
        "Execution",
        { nullptr, RowState::Normal,
          "sequential: each RK stage writes a global intermediate. fused: dependent RK stages run in one tiled kernel per subgrid. auto: with --autotune, measure both and pick the faster.",
          nullptr, true },
        [&]( float w ) { return choice( "##setup_solver_mode", kNames, 3, mode, w ); } );
    if ( changed ) {
        s.execution_mode          = kModes[mode];
        s.execution_mode_explicit = true;
        if ( s.execution_mode == ExecutionMode::Sequential ) s.fused_tile_explicit = false;
    }
    if ( s.execution_mode != ExecutionMode::Sequential )
        if ( const char* reason = SolverFactory::sequentialFallbackReason( s ) ) {
            const std::string text = std::string( "Runs sequential: " ) + reason;
            callout( CalloutKind::Warning, text.c_str() );
        }
    return changed;
}

/**
 * @brief Draws a number row over a double.
 * @param[in] label [const char*] Row label.
 * @param[in] unit [const char*] Unit text or nullptr.
 * @param[in] desc [const char*] Tooltip description.
 * @param[in] id [const char*] ImGui id of the field.
 * @param[in,out] v [double&] Value.
 * @param[in] lo [double] Lower bound.
 * @param[in] hi [double] Upper bound.
 * @param[in] fmt [const char*] printf format.
 * @return [bool] true when the value changed.
 */
bool stagedNumberRow( const char* label, const char* unit, const char* desc, const char* id, double& v, double lo, double hi, const char* fmt ) {
    RowOpts o;
    o.unit = unit;
    o.desc = desc;
    return propertyRow( label, o, [&]( float w ) {
        NumberOpts n;
        n.min = lo;
        n.max = hi;
        n.fmt = fmt;
        return numberField( id, v, w, n );
    } );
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
        RowOpts o;
        o.desc = "Use the embedded error estimate's variable timestep.";
        if ( propertyRow( "Adaptive \xCE\x94t", o, [&]( float ) { return switchControl( "##setup_solver_adaptive", s.use_adaptive_timestep ); } ) ) changed = true;
        if ( s.use_adaptive_timestep ) {
            double tol = (double)s.tolerance;
            if ( stagedNumberRow( "Tolerance", nullptr, "Adaptive error tolerance (--solver ... adaptive tol).", "##setup_solver_tol", tol, 1e-12, 1.0, "%.1e" ) ) {
                s.tolerance = (Type::real)tol;
                changed     = true;
            }
            double dt_min = (double)s.dt_min;
            if ( stagedNumberRow( "Min \xCE\x94t", Unit::kPs, "Adaptive timestep floor (--solver ... adaptive min).", "##setup_solver_dtmin", dt_min, 0.0, 1e6, "%.6g" ) ) {
                s.dt_min = (Type::real)dt_min;
                changed  = true;
            }
            double dt_max = s.dt_max_explicit ? (double)s.dt_max : 0.0;
            if ( stagedNumberRow( "Max \xCE\x94t", Unit::kPs, "Adaptive timestep ceiling (--solver ... adaptive max). 0 = the scheme's stability bound.", "##setup_solver_dtmax", dt_max, 0.0, 1e9, "%.6g" ) ) {
                s.dt_max_explicit = dt_max > 0.0;
                if ( s.dt_max_explicit ) s.dt_max = (Type::real)dt_max;
                changed = true;
            }
        }
    } else if ( s.use_adaptive_timestep ) {
        s.use_adaptive_timestep = false;
        changed                 = true;
    }
    return changed;
}

/**
 * @brief Draws an auto / manual choice row followed, for manual, by an integer row.
 * @param[in] label [const char*] Row label.
 * @param[in] id [const std::string&] ImGui id prefix of the widgets.
 * @param[in] desc [const char*] Tooltip of the choice row.
 * @param[in] field_label [const char*] Label of the manual row.
 * @param[in] field_desc [const char*] Tooltip of the manual row.
 * @param[in,out] manual [bool&] Whether the value is set explicitly.
 * @param[in,out] values [Type::uint32* const*] The one or two values of the manual row.
 * @param[in] count [int] Number of values (1 or 2).
 * @param[in] seeds [const int*] Values the manual row starts from when switched to manual.
 * @return [bool] true when anything changed.
 */
bool stagedAutoManualRow( const char* label, const std::string& id, const char* desc, const char* field_label, const char* field_desc,
                          bool& manual, Type::uint32* const* values, int count, const int* seeds ) {
    bool                     changed = false;
    static const char* const kAm[]   = { "auto", "manual" };
    int                      am      = manual ? 1 : 0;
    if ( propertyRow( label, { nullptr, RowState::Normal, desc, nullptr, true },
                      [&]( float w ) { return choice( ( id + "_am" ).c_str(), kAm, 2, am, w ); } ) ) {
        manual = am == 1;
        if ( manual )
            for ( int i = 0; i < count; ++i ) *values[i] = (Type::uint32)seeds[i];
        changed = true;
    }
    if ( manual ) {
        propertyRow( field_label, { nullptr, RowState::Normal, field_desc, nullptr, true }, [&]( float w ) {
            bool        edited = false;
            const float fw     = std::max( 1.f, ( w - ( count - 1 ) * ImGui::GetStyle().ItemSpacing.x ) / (float)count );
            for ( int i = 0; i < count; ++i ) {
                int v = (int)*values[i];
                if ( i > 0 ) ImGui::SameLine();
                if ( intField( ( id + "_v" + std::to_string( i ) ).c_str(), v, fw, 1, 4096 ) ) {
                    *values[i] = (Type::uint32)v;
                    edited     = true;
                }
            }
            return edited;
        } );
    }
    return changed;
}

/**
 * @brief Draws the threads-per-block rows.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @param[in] auto_block [int] Block size the manual field is seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedBlockRow( SystemParameters& s, int auto_block ) {
    Type::uint32* values[1] = { &s.block_size };
    const int     seeds[1]  = { auto_block };
    return stagedAutoManualRow( "Threads per block", "##setup_solver_bs", "auto: pick the block size from a shared-memory fit probe (or --autotune). manual: use the typed block size.",
                                "Block size", "Threads per kernel block.", s.block_size_explicit, values, 1, seeds );
}

/**
 * @brief Draws a two-integer launch-shape row (subgrid or fused tile).
 * @param[in] label [const char*] Row label.
 * @param[in] id [const std::string&] ImGui id prefix of the widgets.
 * @param[in] auto_tip [const char*] Tooltip of the choice row.
 * @param[in] field_tip [const char*] Tooltip of the value fields.
 * @param[in,out] manual [bool&] Whether the pair is set explicitly.
 * @param[in,out] c [Type::uint32&] Columns.
 * @param[in,out] r [Type::uint32&] Rows.
 * @param[in] auto_c [int] Columns the manual fields are seeded with.
 * @param[in] auto_r [int] Rows the manual fields are seeded with.
 * @return [bool] true when the value changed.
 */
bool stagedPairRow( const char* label, const std::string& id, const char* auto_tip, const char* field_tip, bool& manual, Type::uint32& c,
                    Type::uint32& r, int auto_c, int auto_r ) {
    Type::uint32* values[2] = { &c, &r };
    const int     seeds[2]  = { auto_c, auto_r };
    const std::string field = std::string( label ) + " (C x R)";
    return stagedAutoManualRow( label, id, auto_tip, field.c_str(), field_tip, manual, values, 2, seeds );
}

/**
 * @brief Draws the batch selector and, for a fixed batch, its step count.
 * @param[in,out] s [SystemParameters&] Parsed solver clause; edited in place.
 * @return [bool] true when the value changed.
 */
bool stagedBatchRow( SystemParameters& s ) {
    bool                     changed = false;
    static const char* const kNames[] = { "auto", "nobatch", "fixed" };
    int sel = !s.batch_explicit ? 0 : ( s.batch_mode == BatchMode::Off ? 1 : ( s.batch_mode == BatchMode::Fixed ? 2 : 0 ) );
    if ( propertyRow( "Batch",
                      { nullptr, RowState::Normal,
                        "auto: largest step count up to the cap that reaches the next output boundary. nobatch: one kernel submission per step. fixed: fold a set number of steps into one recorded plan.",
                        nullptr, true },
                      [&]( float w ) { return choice( "##setup_solver_batch", kNames, 3, sel, w ); } ) ) {
        s.batch_explicit = ( sel != 0 );
        s.batch_mode     = sel == 0 ? BatchMode::Auto : ( sel == 1 ? BatchMode::Off : BatchMode::Fixed );
        if ( s.batch_mode == BatchMode::Fixed && s.batch_steps == 0 ) s.batch_steps = 16;
        changed = true;
    }
    if ( s.batch_explicit && s.batch_mode == BatchMode::Fixed ) {
        int steps = (int)s.batch_steps;
        if ( propertyRow( "Batch steps", { nullptr, RowState::Normal, "Fixed steps folded into one recorded plan." },
                          [&]( float w ) { return intField( "##setup_solver_batch_n", steps, w, 1, 1000000 ); } ) ) {
            s.batch_steps = (Type::uint32)steps;
            changed       = true;
        }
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
    const auto&              names = DSL::hamiltonianStencilNames();
    std::vector<const char*> items;
    items.push_back( "default" );
    for ( const auto& n : names ) items.push_back( n.c_str() );
    int sel = 0;
    if ( s.hamilton_stencil_explicit )
        for ( std::size_t i = 0; i < names.size(); ++i )
            if ( names[i] == s.hamilton_stencil ) sel = (int)i + 1;
    const bool changed = propertyRow( "Stencil",
                                      { nullptr, RowState::Normal,
                                        "Built-in 2D Laplacian for hamilton_2d / derivative_stencil_2d (--solver ... hamilton). default leaves it to the system (five-cell unless its body names one).",
                                        nullptr, true },
                                      [&]( float w ) { return choice( "##setup_solver_stencil", items.data(), (int)items.size(), sel, w ); } );
    if ( changed ) {
        s.hamilton_stencil_explicit = ( sel != 0 );
        if ( sel != 0 ) s.hamilton_stencil = names[(std::size_t)sel - 1];
    }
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
                                  "auto: 1x1 for fused/auto, otherwise the grid's own divisor. manual: split the main grid into C x R subgrids (both must divide the grid).",
                                  "Subgrid columns C and rows R.", s.subgrids_explicit, s.p.subgrids_columns,
                                  s.p.subgrids_rows, a.sub_c, a.sub_r ) || changed;
    if ( s.execution_mode != ExecutionMode::Sequential )
        changed = stagedPairRow( "Fused tile", "##setup_solver_tile",
                                 "auto: fit probe / --autotune picks the interior tile. manual: interior tile (cells) of the fused kernel.",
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
