#pragma once

#ifdef SFML_RENDER

/**
 * @file channel_table.hpp
 * @brief Compact table of the `--process` channels: one row per channel with its interval, unit, `at` times, `exactly` and `never`.
 *
 * The table only edits a value model. Each row reports what the user changed as a ChannelRowEdit and the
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
 * @brief Begins the channel table and declares its columns: channel, every, unit, at, exactly, never.
 * @param[in] id [const char*] ImGui id of the table.
 * @return [bool] True when the table is visible; endChannelTable() is required only then.
 */
[[nodiscard]] bool beginChannelTable( const char* id );

/**
 * @brief Draws one channel row.
 * An inherited channel shows the global cadence dimmed; an own interval is outlined; a channel without an
 * interval shows an "off" button that adds one. The `at` field takes the `--process` grammar (`5ps 12.3ps 50% exactly`)
 * and turns red while the text does not parse; an unparsable edit is discarded on focus loss.
 * `exactly` applies to the interval (only in ps) and to every `at` time.
 * @param[in] spec [const ChannelRowSpec&] Row model.
 * @return [ChannelRowEdit] The change made this frame.
 */
[[nodiscard]] ChannelRowEdit channelTableRow( const ChannelRowSpec& spec );

/**
 * @brief Ends the table and draws the one-line legend under it.
 */
void endChannelTable();

}

#endif
