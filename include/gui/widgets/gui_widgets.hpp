#pragma once

#ifdef SFML_RENDER

/**
 * @file gui_widgets.hpp
 * @brief Small shared ImGui building blocks used across all GUI windows.
 *
 * Everything returns true when the bound value changed.
 */

#include <algorithm>
#include <deque>
#include <optional>
#include <string>
#include <vector>
#include "imgui.h"
#include "core/types.hpp"
#include "system/cadence.hpp"
#include "system/parameter_registry.hpp"

namespace PHOENIX::Gui {

/** @brief Tooltip on the previous item. */
void attachTooltip( const char* fmt, ... );

/**
 * @brief Row of radio buttons; idx receives the selected entry.
 * @param disabled_mask bit i set → entry i rendered disabled.
 */
[[nodiscard]] bool radioRow( const char* const* names, int count, int& idx, unsigned disabled_mask = 0 );

/** @brief "Label" line followed by a full-width float input. */
[[nodiscard]] bool labeledFloat( const char* label, const char* id, float& v, const char* format = "%.4f" );

/** @brief "Label" line followed by a full-width int input. */
[[nodiscard]] bool labeledInt( const char* label, const char* id, int& v );

/**
 * @brief Result of cadenceEditor(): the edited cadence (valid when `changed`)
 *        plus whether the user just started interacting (`activated`, used to
 *        auto-arm a channel override).
 */
struct CadenceEdit {
    bool             changed   = false; ///< magnitude or unit changed this frame
    bool             activated = false; ///< the user just started interacting
    PHOENIX::Cadence value;             ///< the edited cadence (valid when changed)
};

/**
 * @brief Editor for a unit-aware Cadence: a drag-or-edit magnitude field
 *        (drag to change, double-click to type) and an it/ps/s combo. Never
 *        mutates @p cur; returns the edited copy so the caller commits it under
 *        ScopedSolverPause (single apply path, same as editParameterValue).
 *        When @p active the magnitude frame gets an accent border, marking an
 *        explicitly overridden channel.
 *
 *        The magnitude field is unit-aware: iterations are a whole count of at
 *        least 1, while time-based cadences are clamped to at least the current
 *        timestep (@p dt_ps, the ps magnitude used as the floor) so they can
 *        never go negative.
 */
[[nodiscard]] CadenceEdit cadenceEditor( const char* id, const PHOENIX::Cadence& cur, bool active,
                                         PHOENIX::Type::real dt_ps = 0.0 );

/**
 * @brief Editor for one registry parameter bound to a live SystemParameters. Renders the
 * widget matching the descriptor's ParamType (Real/Int/Bool/String, combo for
 * Int-with-choices). On a VALID edit returns the new value WITHOUT applying it —
 * callers commit under ScopedSolverPause via d.set (single apply path). On an
 * out-of-range edit returns nullopt and sets `invalid` (red border + tooltip;
 * the offending value is kept in a per-descriptor buffer until corrected).
 * Restart-required descriptors still return the proposed value; the caller
 * decides to show a restart prompt instead of applying.
 *
 * When @p staged is non-null the widget shows that value instead of the live one,
 * which lets the Parameters window display edits it has staged (Live Apply off)
 * without writing them to SystemParameters yet.
 *
 * @p active / @p deactivated (optional out-params) report the ImGui item gesture
 * state for the just-drawn widget, so the caller can coalesce a drag into one
 * timeline event: `active` is true while the field is being held/typed,
 * `deactivated` is true on the frame the edit is committed (Enter / release).
 */
std::optional<PHOENIX::ParamValue> editParameterValue( const PHOENIX::ParameterDescriptor& d,
                                                       PHOENIX::SystemParameters& sys,
                                                       bool& invalid,
                                                       const PHOENIX::ParamValue* staged = nullptr,
                                                       bool* active = nullptr,
                                                       bool* deactivated = nullptr );

/**
 * @brief Small toggle button tinted with base_color while active.
 * label_on may be nullptr to reuse label_off in both states.
 */
[[nodiscard]] bool toggleButton( const char* label_off, const char* label_on, bool& state, ImVec4 base_color );

/**
 * @brief Buttons that carry an action's weight, so every window styles the same verb
 * the same way: `accentButton` is a window's PRIMARY action, `dangerButton` a
 * destructive one (stop, delete, reset). Both size to their label unless a size
 * is passed; behaviour is otherwise exactly ImGui::Button.
 */
bool accentButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );
bool dangerButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief ON/OFF switch widget (drawn switch, not a checkbox). Returns true on click;
 * `v` already reflects the new state when it returns true.
 */
[[nodiscard]] bool toggleSwitch( const char* id, bool& v );

/**
 * @brief Reusable modal message box. `id` doubles as the window title (e.g.
 * "Requires Restart##params" — ImGui strips the "##" suffix). The caller opens
 * it once via ImGui::OpenPopup(id). A fixed content width keeps TextWrapped
 * from collapsing into ~6-char lines (the AlwaysAutoResize quirk). Returns true
 * when the user dismissed the box (OK / close), so the caller can drop the
 * underlying event.
 */
bool renderMessageBox( const char* id, const char* message, const char* ok_label = "OK" );

/**
 * @brief Reusable modal confirm box (OK/Cancel). Same protocol as renderMessageBox:
 * the caller opens it once via ImGui::OpenPopup(id). The caller should clear its
 * armed flag when the result is not Open.
 */
enum class ConfirmResult {
    Open,      ///< the box is still displayed.
    Confirmed, ///< the user accepted.
    Cancelled, ///< the user dismissed the box.
};

/** @brief Render a modal confirm box; see ConfirmResult. */
ConfirmResult renderConfirmBox( const char* id, const char* message );

/** @brief Full-width history-window slider labelled "Window: N" / "Window: All". */
[[nodiscard]] bool histWindowSlider( const char* id, int& value, int min_value, int max_value );

/** @brief "|.|^2 / |.| / Re / Im / arg" display-mode combo. Width must be set by caller. */
[[nodiscard]] bool displayModeCombo( const char* id, int& mode_int );

/** @brief Strip the "##id" suffix from an ImGui window title. */
std::string stripImGuiId( const std::string& title );

/** @brief "1.23e+04"-style formatting used in parameter summaries. */
std::string formatScientific( Type::real in );

/** @brief Return the last min(n, containersize) elements as a contiguous vector. */
template <typename C>
auto lastN( const C& c, size_t n ) -> std::vector<typename C::value_type> {
    const size_t total = c.size();
    const size_t w     = std::min( n, total );
    return { c.begin() + ( total - w ), c.end() };
}

/** @brief Drop the oldest element from a deque if it exceeds max_size. */
template <typename T>
void trimFront( std::deque<T>& dq, size_t max_size ) {
    while ( dq.size() > max_size ) dq.pop_front();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
