#pragma once

/**
 * @file setup_form.hpp
 * @brief Private form helpers shared by the Setup window translation units.
 *
 * Layout primitives for the Configure tab rows, the staged-clause parsing shared by the
 * `--solver` and `--boundary` editors, and the declaration of the staged `--solver`
 * editor. Nothing here is part of the Setup window's public interface; use
 * `gui/windows/setup_window.hpp` instead.
 */

#ifdef SFML_RENDER

#include <optional>
#include <string>

#include "imgui.h"

#include "system/system_parameters.hpp"

namespace PHOENIX::Gui {

struct GuiContext;

}

namespace PHOENIX::Gui::setup_form {

/**
 * @brief The form's left margin in window-local coordinates.
 * @return [float] Window-local x of the content start.
 */
inline float formLeft() { return ImGui::GetCursorStartPos().x; }

/**
 * @brief Draws a row label at the left margin, with the control at column 150.
 * segmentedSingle() and segmentedMulti() finish by leaving the cursor at the bar's
 * own left edge and skipping the inter-item gap, so a row drawn straight after one
 * would put its label at column 150 and stack without padding; formRowEnd()
 * restores the flow at the end of such a row.
 * @param[in] label [const char*] Row label text.
 */
inline void formLabel( const char* label ) {
    ImGui::SetCursorPosX( formLeft() );
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( 150.f );
}

/**
 * @brief Restores the normal flow after a row whose last widget was a segmented bar.
 */
inline void formRowEnd() {
    ImGui::SetCursorPos( ImVec2( formLeft(), ImGui::GetCursorPosY() + ImGui::GetStyle().ItemSpacing.y ) );
}

/**
 * @brief A section separator, forced back to the content-left.
 * @param[in] label [const char*] Section title.
 */
inline void sectionHeader( const char* label ) {
    ImGui::SetCursorPosX( formLeft() );
    ImGui::SeparatorText( label );
}

/**
 * @brief A staged clause held as the SystemParameters the CLI parser produces.
 * Staged text is parsed by the real clause parser and written back by the matching
 * serialiser, so every keyword the CLI knows survives an edit and the GUI keeps no
 * grammar of its own. The parser logs while it runs, so the draft is reparsed only when
 * the staged text no longer matches `text`.
 */
struct ClauseDraft {
    std::optional<SystemParameters> sys;  ///< Parsed form of `text`; reset to defaults on every reparse.
    std::string                     text; ///< Staged text `sys` was parsed from or last serialised to.
};

/**
 * @brief Returns the draft's parsed clause, reparsing it when the staged text changed.
 * A clause the parser rejects (it throws) leaves the draft at its defaults.
 * @param[in,out] draft [ClauseDraft&] Draft to refresh.
 * @param[in] flag [const char*] CLI flag the clause belongs to, e.g. `--solver`.
 * @param[in] value [const std::string&] Staged text after the flag.
 * @param[in] parse [void (SystemParameters::*)(int, char**)] Clause parser that reads the flag from an argument vector.
 * @return [SystemParameters&] The parsed draft, valid until the next call with another value.
 */
SystemParameters& stagedClauseDraft( ClauseDraft& draft, const char* flag, const std::string& value,
                                     void ( SystemParameters::*parse )( int, char** ) );

/**
 * @brief Draws the scheme, mode, adaptive and launch-shape rows of `--solver`.
 * Every keyword the CLI parses under `--solver` is editable here, and the staged
 * token string is parsed and rebuilt by the CLI's own clause parser and serialiser,
 * and only rewritten when something changed. The manual fields are
 * seeded with what "auto" currently resolves to: block size and subgrid survive a
 * run because the tuner and calculateAuto write them back, while the resolved
 * fused tile lives on the dispatcher and has to fall back to the largest
 * fit-probe candidate clamped to the subgrid.
 * @param[in,out] ctx [GuiContext&] Context whose setup model holds the staged `--solver` value.
 */
void stagedSolverSection( GuiContext& ctx );

}

#endif
