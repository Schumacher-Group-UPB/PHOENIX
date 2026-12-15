#pragma once

/**
 * @file drag_step.hpp
 * @brief The value math of the drag-or-edit number fields: drag value from the press value, and the arrow step.
 *
 * Pure functions without ImGui, so the rules are unit-testable. The widgets in plot_controls.cpp and
 * kit.cpp feed them the value at the press, the horizontal mouse travel and the modifier keys.
 */

#include <algorithm>
#include <cmath>

namespace PHOENIX::Gui {

/**
 * @brief Modifier keys held during a drag. When several are held, multiples wins over decades, and decades over fine.
 */
struct DragModifiers {
    bool fine      = false; ///< Shift: a tenth of the per-pixel step.
    bool multiples = false; ///< Ctrl: snap to integer multiples of the press value.
    bool decades   = false; ///< Alt: snap to the press value times a power of ten.
};

/**
 * @brief Step used where the value gives no scale (a press value or current value of zero).
 * @param[in] fallback [double] Caller-provided step; zero selects 0.01.
 * @return [double] |fallback|, or 0.01 when it is zero.
 */
inline double dragFallbackStep( double fallback ) {
    return fallback != 0.0 ? std::fabs( fallback ) : 0.01;
}

/**
 * @brief Clamps @p v to [lo, hi] with ImGui's convention that a reversed range (lo > hi) means unbounded.
 * @param[in] v [double] Value.
 * @param[in] lo [double] Lower bound.
 * @param[in] hi [double] Upper bound.
 * @return [double] The clamped value, or @p v unchanged when lo > hi.
 */
inline double clampToBounds( double v, double lo, double hi ) {
    return lo > hi ? v : std::clamp( v, lo, hi );
}

/**
 * @brief Per-pixel step of a plain drag: 1 % of |v0|, constant for the whole drag.
 * @param[in] v0 [double] Value at the press.
 * @param[in] fallback [double] Caller-provided step, used only when @p v0 is zero (see dragFallbackStep()).
 * @param[in] integer [bool] Integer field: the step is at least 0.05, so small integers still move.
 * @return [double] Value change per pixel of horizontal travel.
 */
inline double dragStep( double v0, double fallback, bool integer ) {
    const double s = v0 != 0.0 ? 0.01 * std::fabs( v0 ) : dragFallbackStep( fallback );
    return integer ? std::max( s, 0.05 ) : s;
}

/**
 * @brief Value of a drag as a function of the press value, the travel and the modifiers, never accumulated.
 *
 * Plain: v0 + dx * dragStep() (a tenth of it with fine). Multiples: v0 + k * u with k = round(dx / snap_px)
 * and u = v0, or the fallback step when v0 is zero (at least 1 for an integer field). Decades: v0 * 10^k with
 * the same k; a zero v0 stays zero. The result is rounded for an integer field and clamped to [lo, hi]
 * (see clampToBounds(): a reversed range is unbounded).
 * @param[in] v0 [double] Value at the press.
 * @param[in] dx [double] Horizontal mouse travel since the press in pixels, positive to the right.
 * @param[in] fallback [double] Caller-provided step used when @p v0 is zero.
 * @param[in] integer [bool] Integer field: round the result and use the integer minimum steps.
 * @param[in] mods [DragModifiers] Modifier keys held now.
 * @param[in] snap_px [double] Pixels of travel per snap step for multiples and decades; must be positive.
 * @param[in] lo [double] Lower bound.
 * @param[in] hi [double] Upper bound.
 * @return [double] The value to show for this travel.
 */
inline double dragValue( double v0, double dx, double fallback, bool integer, DragModifiers mods, double snap_px,
                         double lo, double hi ) {
    const double k = std::round( dx / snap_px );
    double       v;
    if ( mods.multiples ) {
        double unit = v0;
        if ( v0 == 0.0 ) unit = integer ? std::max( dragFallbackStep( fallback ), 1.0 ) : dragFallbackStep( fallback );
        v = v0 + k * unit;
    } else if ( mods.decades ) {
        v = v0 * std::pow( 10.0, k );
    } else {
        v = v0 + dx * dragStep( v0, fallback, integer ) * ( mods.fine ? 0.1 : 1.0 );
    }
    if ( integer ) v = std::round( v );
    return clampToBounds( v, lo, hi );
}

/**
 * @brief Value after one click on a field's increment arrow.
 * @param[in] v [double] Current value.
 * @param[in] dir [int] -1 for the left (decrement) arrow, +1 for the right (increment) arrow.
 * @param[in] fallback [double] Caller-provided step used when a floating-point @p v is zero.
 * @param[in] integer [bool] Integer field: the step is 1; otherwise it is 1 % of |v|.
 * @param[in] lo [double] Lower bound.
 * @param[in] hi [double] Upper bound.
 * @return [double] The stepped value, rounded for an integer field and clamped to [lo, hi] (see clampToBounds()).
 */
inline double nudgeValue( double v, int dir, double fallback, bool integer, double lo, double hi ) {
    const double step = integer ? 1.0 : ( v != 0.0 ? 0.01 * std::fabs( v ) : dragFallbackStep( fallback ) );
    double       r    = v + ( dir < 0 ? -step : step );
    if ( integer ) r = std::round( r );
    return clampToBounds( r, lo, hi );
}

}
