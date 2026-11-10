#pragma once

#ifdef SFML_RENDER

/**
 * @file gui_widgets.hpp
 * @brief Small shared ImGui building blocks used across all GUI windows.
 *
 * Every function returns true when the bound value changed.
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

/**
 * @brief Shows a formatted tooltip when the previous item is hovered.
 * @param[in] fmt [const char*] TODO
 */
void attachTooltip( const char* fmt, ... );

/**
 * @brief Row of radio buttons; entry @p i is disabled when bit @p i of @p disabled_mask is set.
 * @param[in] names [const char* const*] TODO
 * @param[in] count [int] TODO
 * @param[in,out] idx [int&] TODO
 * @param[in] disabled_mask [unsigned] bit i set → entry i rendered disabled.
 * @return [bool] TODO
 */
[[nodiscard]] bool radioRow( const char* const* names, int count, int& idx, unsigned disabled_mask = 0 );

/**
 * @brief "Label" line followed by the shared drag-or-edit float field, unbounded.
 * @param[in] label [const char*] TODO
 * @param[in] id [const char*] TODO
 * @param[in,out] v [float&] TODO
 * @param[in] format [const char*] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool labeledFloat( const char* label, const char* id, float& v, const char* format = "%.4f" );

/**
 * @brief "Label" line followed by the shared drag-or-edit int field.
 * @param[in] label [const char*] TODO
 * @param[in] id [const char*] TODO
 * @param[in,out] v [int&] TODO
 * @return [bool] TODO
 */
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
 * @brief Editor for a unit-aware Cadence: a drag-or-edit magnitude field and an
 * it/ps/s combo.
 *
 * Never mutates @p cur; returns the edited copy so the caller commits it under
 * ScopedSolverPause. When @p active the magnitude frame gets an accent border to mark
 * an explicitly overridden channel.
 * The magnitude is bound on the returned copy, never on the live system. Iterations are a whole
 * count of at least one, and time-based cadences are clamped to the current timestep, which also
 * keeps them positive. The accent frame needs both the colour and a border size pushed, since the
 * default theme sets no frame border.
 * @param[in] id [const char*] TODO
 * @param[in] cur [const PHOENIX::Cadence&] TODO
 * @param[in] active [bool] TODO
 * @param[in] dt_ps [PHOENIX::Type::real] TODO
 * @return [CadenceEdit] TODO
 * @note The magnitude is unit-aware: iterations are a whole count of at least 1, and
 * time-based cadences are clamped to at least @p dt_ps so they can never go negative.
 */
[[nodiscard]] CadenceEdit cadenceEditor( const char* id, const PHOENIX::Cadence& cur, bool active,
                                         PHOENIX::Type::real dt_ps = 0.0 );

/**
 * @brief Editor for one registry parameter bound to a live SystemParameters.
 *
 * Renders the widget matching the descriptor's ParamType (combo for Int-with-choices).
 * On a valid edit returns the new value WITHOUT applying it; callers commit under
 * ScopedSolverPause via d.set. On an out-of-range edit returns nullopt and sets
 * The widget is drawn without a visible label ("##name") so the caller can lay the display name
 * out first without clipping it. A staged value is shown instead of the live one, and only a valid
 * edit is returned; an out-of-range edit lands in g_param_edits and sets @p invalid. Every boolean
 * renders as the themed switch regardless of the descriptor's use_toggle.
 * @param[in] d [const PHOENIX::ParameterDescriptor&] TODO
 * @param[in,out] sys [PHOENIX::SystemParameters&] TODO
 * @param[in,out] invalid [bool&] TODO
 * @param[in] staged [const PHOENIX::ParamValue*] TODO
 * @param[in,out] active [bool*] TODO
 * @param[in,out] deactivated [bool*] TODO
 * @return [std::optional<PHOENIX::ParamValue>] TODO
 * @p invalid (red border + tooltip; the offending value is kept in a per-descriptor
 * buffer until corrected). Restart-required descriptors still return the proposed
 * value; the caller shows a restart prompt instead of applying it.
 * @p staged, when non-null, is shown instead of the live value, so the Parameters
 * window can display edits it has staged without writing them to SystemParameters.
 * @p active / @p deactivated report the ImGui item gesture state so the caller can
 * coalesce a drag into one timeline event.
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
 * @param[in] label_off [const char*] TODO
 * @param[in] label_on [const char*] TODO
 * @param[in,out] state [bool&] TODO
 * @param[in] base_color [ImVec4] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool toggleButton( const char* label_off, const char* label_on, bool& state, ImVec4 base_color );

/**
 * @brief Buttons that carry an action's weight: @p accentButton is a window's PRIMARY
 * action, @p dangerButton a destructive one (stop, delete, reset).
 *
 * Both size to their label unless a size is passed; behaviour is otherwise exactly
 * ImGui::Button.
 * @param[in] label [const char*] TODO
 * @param[in] size [const ImVec2&] TODO
 * @return [bool] TODO
 */
bool accentButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );
/**
 * @brief Buttons that carry an action's weight: @p accentButton is a window's PRIMARY
 * action, @p dangerButton a destructive one (stop, delete, reset).
 *
 * Both size to their label unless a size is passed; behaviour is otherwise exactly
 * ImGui::Button.
 * @param[in] label [const char*] TODO
 * @param[in] size [const ImVec2&] TODO
 * @return [bool] TODO
 */
bool dangerButton( const char* label, const ImVec2& size = ImVec2( 0, 0 ) );

/**
 * @brief ON/OFF switch widget (drawn switch, not a checkbox). Returns true on click;
 * `v` already reflects the new state when it returns true.
 * @param[in] id [const char*] TODO
 * @param[in,out] v [bool&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool toggleSwitch( const char* id, bool& v );

/**
 * @brief Reusable modal message box. @p id doubles as the window title (ImGui strips
 * the "##" suffix); the caller opens it once via ImGui::OpenPopup(id).
 *
 * A fixed content width keeps TextWrapped from collapsing into ~6-char lines (the
 * AlwaysAutoResize quirk). Returns true when the user dismissed the box (OK / close),
 * so the caller can drop the underlying event.
 * A fixed content width keeps TextWrapped from collapsing to a handful of characters per line
 * inside an AlwaysAutoResize modal.
 * @param[in] id [const char*] TODO
 * @param[in] message [const char*] TODO
 * @param[in] ok_label [const char*] TODO
 * @return [bool] TODO
 */
bool renderMessageBox( const char* id, const char* message, const char* ok_label = "OK" );

/**
 * @brief Reusable modal confirm box (OK/Cancel), same protocol as renderMessageBox.
 * The caller should clear its armed flag when the result is not Open.
 */
enum class ConfirmResult {
    Open,      ///< the box is still displayed.
    Confirmed, ///< the user accepted.
    Cancelled, ///< the user dismissed the box.
};

/**
 * @brief Reusable modal confirm box with OK and Cancel.
 * @param[in] id [const char*] TODO
 * @param[in] message [const char*] TODO
 * @return [ConfirmResult] TODO
 */
ConfirmResult renderConfirmBox( const char* id, const char* message );

/**
 * @brief Full-width history-window slider labelled "Window: N" / "Window: All".
 * @param[in] id [const char*] TODO
 * @param[in,out] value [int&] TODO
 * @param[in] min_value [int] TODO
 * @param[in] max_value [int] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool histWindowSlider( const char* id, int& value, int min_value, int max_value );

/**
 * @brief "|.|^2 / |.| / Re / Im / arg" display-mode combo. Width must be set by caller.
 * @param[in] id [const char*] TODO
 * @param[in,out] mode_int [int&] TODO
 * @return [bool] TODO
 */
[[nodiscard]] bool displayModeCombo( const char* id, int& mode_int );

/**
 * @brief Strip the "##id" suffix from an ImGui window title.
 * @param[in] title [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string stripImGuiId( const std::string& title );

/**
 * @brief Two-digit scientific formatting used in parameter summaries.
 * @param[in] in [Type::real] TODO
 * @return [std::string] TODO
 */
std::string formatScientific( Type::real in );

template <typename C>
/**
 * @brief The last min(n, size()) elements as a contiguous vector.
 * @tparam C TODO
 * @param[in] c [const C&] TODO
 * @param[in] n [size_t] TODO
 * @return [std::vector<typename C::value_type>] TODO
 */
auto lastN( const C& c, size_t n ) -> std::vector<typename C::value_type> {
    const size_t total = c.size();
    const size_t w     = std::min( n, total );
    return { c.begin() + ( total - w ), c.end() };
}

template <typename T>
/**
 * @brief Drops the oldest elements from a deque until it holds at most @p max_size.
 * @tparam T TODO
 * @param[in,out] dq [std::deque<T>&] TODO
 * @param[in] max_size [size_t] TODO
 */
void trimFront( std::deque<T>& dq, size_t max_size ) {
    while ( dq.size() > max_size ) dq.pop_front();
}

}

#endif
