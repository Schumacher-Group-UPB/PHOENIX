#pragma once

#ifdef SFML_RENDER

#include <algorithm>
#include <deque>
#include <string>
#include <vector>
#include "imgui.h"
#include "cuda/typedef.cuh"

namespace PHOENIX::Gui {

// Small shared ImGui building blocks used across all GUI windows.
// Everything returns true when the bound value changed.

// Tooltip on the previous item.
void attachTooltip( const char* fmt, ... );

// Row of radio buttons; idx receives the selected entry.
// disabled_mask: bit i set → entry i rendered disabled.
bool radioRow( const char* const* names, int count, int& idx, unsigned disabled_mask = 0 );

// "Label" line followed by a full-width float input.
bool labeledFloat( const char* label, const char* id, float& v, const char* format = "%.4f" );

// "Label" line followed by a full-width int input.
bool labeledInt( const char* label, const char* id, int& v );

// InputDouble bound to a Type::real (fp32 or fp64 depending on build).
bool inputReal( const char* label, Type::real& v );

// Small toggle button tinted with base_color while active.
// label_on may be nullptr to reuse label_off in both states.
bool toggleButton( const char* label_off, const char* label_on, bool& state, ImVec4 base_color );

// Full-width history-window slider labelled "Window: N" / "Window: All".
bool histWindowSlider( const char* id, int& value, int min_value, int max_value );

// "|.|^2 / |.| / Re / Im / arg" display-mode combo. Width must be set by caller.
bool displayModeCombo( const char* id, int& mode_int );

// Strip the "##id" suffix from an ImGui window title.
std::string stripImGuiId( const std::string& title );

// "1.23e+04"-style formatting used in parameter summaries.
std::string formatScientific( Type::real in );

// ---- Rolling-window utilities ----

// Return the last min(n, containersize) elements as a contiguous vector.
template <typename C>
auto lastN( const C& c, size_t n ) -> std::vector<typename C::value_type> {
    const size_t total = c.size();
    const size_t w     = std::min( n, total );
    return { c.begin() + ( total - w ), c.end() };
}

// Drop the oldest element from a deque if it exceeds max_size.
template <typename T>
void trimFront( std::deque<T>& dq, size_t max_size ) {
    while ( dq.size() > max_size ) dq.pop_front();
}

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
