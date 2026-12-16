#pragma once

#ifdef SFML_RENDER

/**
 * @file channel_table.hpp
 * @brief The `--process` channels as property rows: one row per channel with its interval and unit, plus `at` times, `exactly` and `never`.
 *
 * The rows only edit a value model. Each row reports what the user changed as a ChannelRowEdit and the
 * caller applies it: Setup writes the staged schedule, Control commits through the parameter registry so the
 * change is applied live and recorded on the timeline.
 */

#include <optional>
#include <vector>

#include "imgui.h"
#include "core/types.hpp"
#include "system/cadence.hpp"

namespace PHOENIX::Gui {

/**
 * @brief Everything one channel row shows.
 */
struct ChannelRowSpec {
    const char*                        id          = "";      ///< Unique ImGui id of the row.
    const char*                        label       = "";      ///< Channel name shown in the first column.
    const char*                        tooltip     = nullptr; ///< Hover text of the label, or null.
    PHOENIX::Cadence                   cadence;               ///< Effective cadence; `enabled` false shows the interval as off.
    PHOENIX::Cadence                   start;                 ///< Cadence a click on the "off" button starts from (the global cadence).
    bool                               overridden  = false;   ///< The channel has its own clause; false means it inherits the global cadence.
    const std::vector<PHOENIX::AtTime>* at         = nullptr; ///< Explicit times, or null for the global row, which has no `at`, `never` or inheritance.
    PHOENIX::Type::real                dt_ps       = 0.0;     ///< Current timestep in ps; lower bound of time-based intervals.
};

/**
 * @brief What the user changed in one row this frame; unset members mean "no change".
 * Apply `never` and `inherit` first, then `at`, then `cadence`.
 */
struct ChannelRowEdit {
    std::optional<PHOENIX::Cadence>              cadence;         ///< New explicit interval (always `enabled`).
    std::optional<std::vector<PHOENIX::AtTime>>  at;              ///< New `at` list; empty clears it.
    bool                                         never   = false; ///< The `never` box was switched on: no interval and no `at` times.
    bool                                         inherit = false; ///< Return to the global cadence (`never` switched off, or the context menu).
};

/**
 * @brief Draws one channel as kit property rows: label, interval value and unit, then an expandable `at` / `exactly` / `never` sub-block.
 * An inherited channel shows the global cadence dimmed; an own interval is outlined; a channel without an
 * interval shows an "off" button that adds one. Right-clicking the row opens a menu to inherit, set `never`,
 * toggle `exactly` or expand the sub-block; the sub-block is also open while the channel has `at` times. The
 * `at` field takes the `--process` grammar (`5ps 12.3ps 50% exactly`) and turns red while the text does not
 * parse; an unparsable edit is discarded on focus loss. `exactly` applies to the interval (only in ps) and to every `at` time.
 * @param[in] spec [const ChannelRowSpec&] Row model.
 * @return [ChannelRowEdit] The change made this frame.
 */
[[nodiscard]] ChannelRowEdit channelPropertyRow( const ChannelRowSpec& spec );

}

#endif
