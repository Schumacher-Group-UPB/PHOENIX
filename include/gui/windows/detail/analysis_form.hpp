#pragma once

/**
 * @file analysis_form.hpp
 * @brief Form-row helpers shared by the analysis windows (Topology, Observables, Mode).
 *
 * The windows' track forms put the label before its control in a fixed label column, so a form
 * reads as an aligned table instead of fields with trailing captions.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <functional>
#include <string>
#include <vector>

#include "imgui.h"

#include "gui/widgets/kit.hpp"
#include "gui/core/layout_tokens.hpp"

namespace PHOENIX::Gui::analysis_form {

/**
 * @brief Width of the label column of a form row.
 * @return [float] Width in pixels at the current font size.
 */
inline float labelColumn() { return Layout::px( 124.f ); }

/**
 * @brief Draws a row label at the left margin and moves the cursor to the control column.
 * @param[in] label [const char*] Row label text.
 */
inline void rowLabel( const char* label ) {
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted( label );
    ImGui::SameLine( labelColumn() );
}

/**
 * @brief Restores the normal flow after a row whose last widget was a segmented bar.
 * segmentedSingle() leaves the cursor at the bar's own left edge, so the next row would otherwise
 * start at the label column without a gap.
 */
inline void rowEnd() {
    ImGui::SetCursorPos( ImVec2( ImGui::GetCursorStartPos().x, ImGui::GetCursorPosY() + ImGui::GetStyle().ItemSpacing.y ) );
}

/**
 * @brief Draws one labelled form row whose control is submitted by @p control.
 * @param[in] label [const char*] Row label text.
 * @param[in] width [float] Control width in pixels; zero or less fills the remaining row width.
 * @param[in] control [const std::function<bool()>&] Submits the control and returns whether it changed.
 * @return [bool] The value returned by @p control.
 */
inline bool labeledRow( const char* label, float width, const std::function<bool()>& control ) {
    rowLabel( label );
    ImGui::SetNextItemWidth( width > 0.f ? width : -1.f );
    return control();
}

/**
 * @brief Draws one labelled combo row over a list of item names.
 * @param[in] label [const char*] Row label text.
 * @param[in] id [const char*] ImGui id of the combo.
 * @param[in] width [float] Combo width in pixels; zero or less fills the remaining row width.
 * @param[in] items [const std::vector<std::string>&] Item names; an empty list draws a disabled empty combo.
 * @param[in,out] idx [int&] Selected item index, clamped into range.
 * @return [bool] True when the selection changed.
 */
inline bool comboRow( const char* label, const char* id, float width, const std::vector<std::string>& items, int& idx ) {
    rowLabel( label );
    ImGui::SetNextItemWidth( width > 0.f ? width : -1.f );
    if ( items.empty() ) {
        idx = 0;
        if ( ImGui::BeginCombo( id, "" ) ) ImGui::EndCombo();
        return false;
    }
    idx = std::clamp( idx, 0, (int)items.size() - 1 );
    bool changed = false;
    if ( comboBegin( id, items[(std::size_t)idx].c_str() ) ) {
        for ( int i = 0; i < (int)items.size(); ++i ) {
            const bool sel = ( i == idx );
            if ( ImGui::Selectable( items[(std::size_t)i].c_str(), sel ) ) { idx = i; changed = true; }
            if ( sel ) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }
    return changed;
}

}

#endif
