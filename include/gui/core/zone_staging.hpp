#pragma once

#ifdef SFML_RENDER

/**
 * @file zone_staging.hpp
 * @brief The staged refinement zones: parse, validation and edit support shared by the Properties section and the 2D panel's Zone tool.
 *
 * The zone list lives in one place, the staged `--zone` value of the SetupModel (one `x<2^l> cells x0 y0 x1 y1` clause per line), which
 * composeLaunchRunstring() turns into `--zone` lines. ZoneStaging holds no copy of it that could diverge: it parses that text on every
 * change and validates the parsed list with the library (SystemParameters::applyZones(), i.e. Zones::validateZones(), the check
 * the command line runs) against the configuration the staged runstring describes: staged grid, boundaries, solver and envelopes.
 */

#include <exception>
#include <memory>
#include <string>
#include <vector>

#include "system/zone_edit.hpp"

namespace PHOENIX {
class SystemParameters;
}

namespace PHOENIX::Gui {

/**
 * @brief Finds a remembered zone in the staged list after the list was edited elsewhere.
 * @param[in] list [const std::vector<Zones::Zone>&] The staged list.
 * @param[in] hint [int] Last known index of the zone, or -1 for no selection.
 * @param[in] remembered [const Zones::Zone&] The selected zone as it was last seen.
 * @return [int] `hint` while `list[hint]` still equals the remembered zone, else the first index of an equal zone, else -1.
 */
inline int resolveZoneSelection( const std::vector<Zones::Zone>& list, int hint, const Zones::Zone& remembered ) {
    if ( hint < 0 ) return -1;
    if ( hint < static_cast<int>( list.size() ) && list[static_cast<std::size_t>( hint )] == remembered ) return hint;
    for ( std::size_t i = 0; i < list.size(); ++i )
        if ( list[i] == remembered ) return static_cast<int>( i );
    return -1;
}

/**
 * @brief Finds the zone that holds a moved zone after the same-level merge may have absorbed it.
 * @param[in] list [const std::vector<Zones::Zone>&] The list after the move (Zones::moveZone()).
 * @param[in] moved [const Zones::Zone&] The moved zone at its new position.
 * @param[in] grid [const Zones::GridSpec&] Base grid.
 * @return [int] The first index of a zone of the same level that contains `moved` (the moved zone itself unless it was absorbed), else -1.
 */
inline int findZoneHolding( const std::vector<Zones::Zone>& list, const Zones::Zone& moved, const Zones::GridSpec& grid ) {
    for ( std::size_t i = 0; i < list.size(); ++i )
        if ( list[i].level == moved.level && Zones::zoneContains( list[i], moved, grid ) ) return static_cast<int>( i );
    return -1;
}

/**
 * @brief Outcome of moving one zone: the new list, or why the move is impossible.
 */
struct ZoneMovePlan {
    std::vector<Zones::Zone> zones; ///< The validated list after the move; empty when the move is rejected.
    std::string              error; ///< The rule that rejects the move; empty when it is possible.

    /**
     * @brief Whether the move is possible.
     * @return [bool] true when `zones` holds the moved list.
     */
    bool ok() const { return error.empty(); }
};

/**
 * @brief Computes the zone list after moving a zone and the finer zones completely inside it (Zones::moveZone()), without throwing.
 * @param[in] list [const std::vector<Zones::Zone>&] The zone list.
 * @param[in] index [int] Index of the zone the user drags.
 * @param[in] dx [int] Displacement along x in base cells.
 * @param[in] dy [int] Displacement along y in base cells.
 * @param[in] grid [const Zones::GridSpec&] Base grid.
 * @param[in] rules [const Zones::ZoneRules&] Scheme-dependent rules.
 * @return [ZoneMovePlan] The moved list, or the library's rejection message (`Cannot move zone ...`) with an empty list.
 */
inline ZoneMovePlan planZoneMove( const std::vector<Zones::Zone>& list, int index, int dx, int dy, const Zones::GridSpec& grid, const Zones::ZoneRules& rules ) {
    ZoneMovePlan plan;
    try {
        plan.zones = Zones::moveZone( list, index, dx, dy, grid, rules );
    } catch ( const std::exception& e ) {
        plan.error = e.what();
        if ( plan.error.empty() ) plan.error = "The zone cannot be moved.";
    }
    return plan;
}

/**
 * @brief Parse, validation, `auto` generation and allowed regions of the staged zone list.
 */
class ZoneStaging {
   public:
    /**
     * @brief Brings the model up to date with the staged text.
     * Re-parses the staged configuration when it changed (at most every `kContextInterval` seconds), re-parses the zone text when it changed and
     * validates the list once the text has been unchanged for `kSettleSeconds` and `dragging` is false.
     * @param[in] composed [const std::string&] The launch runstring composed from the staged values, `--zone` lines included.
     * @param[in] text [const std::string&] The staged zone text (`SetupModel::staged["--zone"]`).
     * @param[in] running_text [const std::string&] The zone text of the running configuration (formatZoneLines() of its zones).
     * @param[in] now [double] Current time in seconds (ImGui time).
     * @param[in] immediate [bool] Re-parse and validate at once instead of waiting (screenshot capture).
     */
    void update( const std::string& composed, const std::string& text, const std::string& running_text, double now, bool immediate );

    bool dragging = false; ///< Set by the Zone tool while a zone is dragged: validation (a full hierarchy build) waits for the release.

    /**
     * @brief Whether the staged configuration was parsed, so grid and rules are known.
     * @return [bool] true when the zone editor can work.
     */
    bool contextOk() const { return context_ != nullptr; }

    /**
     * @brief Why the staged configuration could not be parsed.
     * @return [const std::string&] The library's message; empty while contextOk().
     */
    const std::string& contextError() const { return context_error_; }

    /**
     * @brief Base grid of the staged configuration.
     * @return [const Zones::GridSpec&] The grid; zero-sized until contextOk().
     */
    const Zones::GridSpec& grid() const { return grid_; }

    /**
     * @brief Ring width of the staged scheme in level cells.
     * @return [int] `Zones::ringWidth()` of the staged scheme.
     */
    int ring() const { return ring_; }

    /**
     * @brief Bytes one level cell holds (state components, current and step buffer).
     * @return [double] Bytes per cell, 0 until contextOk().
     */
    double bytesPerCell() const { return bytes_per_cell_; }

    /**
     * @brief The staged zones.
     * @return [const std::vector<Zones::Zone>&] The parsed text, empty when it does not parse.
     */
    const std::vector<Zones::Zone>& zones() const { return zones_; }

    /**
     * @brief The zones of the running configuration.
     * @return [const std::vector<Zones::Zone>&] The parsed running text.
     */
    const std::vector<Zones::Zone>& runningZones() const { return running_zones_; }

    /**
     * @brief Whether the staged list differs from the running one.
     * @return [bool] true when a restart would change the zones.
     */
    bool differsFromRunning() const { return zones_ != running_zones_; }

    /**
     * @brief Whether a staged zone is part of the running configuration.
     * @param[in] zone [const Zones::Zone&] Zone to look up.
     * @return [bool] true when an identical zone runs.
     */
    bool isRunning( const Zones::Zone& zone ) const;

    /**
     * @brief Whether the library result belongs to the current text.
     * @return [bool] false while a validation is pending (the text changed or a drag is in progress).
     */
    bool validated() const { return !check_pending_; }

    /**
     * @brief The library's verdict on the staged list.
     * @return [const std::string&] The error message; empty when the list is valid or not yet validated.
     */
    const std::string& error() const { return error_; }

    /**
     * @brief The zone the error names.
     * @return [int] Index into zones(), or -1 when there is no error or it concerns the list as a whole.
     */
    int errorZone() const { return error_zone_; }

    /**
     * @brief The refinement summary of the valid staged list (`SystemParameters::zoneSummary()`).
     * @return [const std::string&] Multi-line text; empty without zones or while the list is invalid or pending.
     */
    const std::string& summary() const { return summary_; }

    /**
     * @brief Size and cost of one zone: base cells, level cells, memory of its block (core plus ring) and substeps per base step.
     * @param[in] zone [const Zones::Zone&] Zone to describe.
     * @return [std::string] One line, e.g. `40 x 30 base cells = 19200 x4 cells, block 11.4 MiB, 16 steps per base step`; empty until contextOk().
     */
    std::string zoneCost( const Zones::Zone& zone ) const;

    /**
     * @brief Steps the finest refined level takes per base step.
     * @return [int] `4^L` for the finest staged level `L`; 0 without zones.
     */
    int substeps() const;

    /**
     * @brief Whether a zone of a level may be added: level 1 always, level `l` when a zone of level `l - 1` is staged.
     * @param[in] level [int] Level to test.
     * @return [bool] true when the level can hold a zone.
     */
    bool levelAvailable( int level ) const;

    /**
     * @brief The region a zone of a level may occupy, given the staged zones.
     * Cached until the staged list or configuration changes.
     * @param[in] level [int] Level of the zone to place.
     * @return [const Zones::AllowedRegion&] The region.
     */
    const Zones::AllowedRegion& allowed( int level );

    /**
     * @brief Resolves an `auto` request against the staged configuration's envelopes.
     * @param[in] request [const Zones::ZoneRequest&] The request (form Auto).
     * @param[out] result [Zones::ZoneResolution&] Zones, notes and warnings.
     * @return [bool] false when the configuration is not parsed (result untouched).
     */
    bool generate( const Zones::ZoneRequest& request, Zones::ZoneResolution& result );

    static constexpr double kContextInterval = 0.5; ///< Minimum seconds between two parses of the staged configuration.
    static constexpr double kSettleSeconds = 0.3;   ///< Seconds the zone text must stay unchanged before it is validated.

   private:
    /**
     * @brief Validates the parsed list with the library and stores verdict and summary.
     */
    void validate();

    std::string context_key_;                       ///< Staged runstring without `--zone` lines the context was parsed from.
    std::unique_ptr<SystemParameters> context_;     ///< The staged configuration without zones; owns the envelopes `auto` resolves against.
    std::string context_error_;                     ///< Why the context could not be parsed.
    double context_checked_ = -1e9;                 ///< Time of the last context parse attempt.
    Zones::GridSpec grid_;                          ///< Grid of the context.
    int ring_ = 0;                                  ///< Ring width of the context's scheme.
    double bytes_per_cell_ = 0;                     ///< Bytes per level cell of the context.

    std::string text_;                              ///< Zone text `zones_` was parsed from.
    std::string text_error_;                        ///< Why `text_` does not parse.
    std::vector<Zones::Zone> zones_;                ///< Parsed staged zones.
    std::vector<Zones::Zone> running_zones_;        ///< Parsed running zones.
    std::string running_text_;                      ///< Text `running_zones_` was parsed from.
    unsigned version_ = 0;                          ///< Counts changes of the staged list or context; keys the region cache.

    bool check_pending_ = false;                    ///< The list changed and has not been validated yet.
    double check_due_ = 0;                          ///< Time at which the pending validation runs.
    std::string error_;                             ///< Library verdict.
    int error_zone_ = -1;                           ///< Zone the verdict names.
    std::string summary_;                           ///< Library summary of the valid list.

    std::vector<std::unique_ptr<Zones::AllowedRegion>> regions_; ///< Allowed region per level (index `level - 1`), null when stale.
    unsigned regions_version_ = ~0u;                ///< `version_` the cached regions belong to.
};

}

#endif
