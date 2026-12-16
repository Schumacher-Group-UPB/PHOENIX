#pragma once

/**
 * @file launch_preview.hpp
 * @brief What a runstring would launch: its envelopes, initial randomization and the problems found in them.
 *
 * The runstring is parsed by the library (`prepareLaunch`, i.e. `SystemParameters`) and the result is
 * only read here, so the GUI keeps no grammar of its own.
 */

#ifdef SFML_RENDER

#include <string>
#include <vector>

namespace PHOENIX::Gui {

/**
 * @brief One declared envelope slot of the parsed configuration.
 */
struct SlotPreview {
    std::string name;     ///< Slot name, e.g. `pump`.
    std::string summary;  ///< One-line description of its components, or "empty".
    bool        empty = true; ///< True when the slot has no component.
};

/**
 * @brief The contents of a staged runstring that decide what a launch does.
 */
struct LaunchPreview {
    bool                     parsed = false; ///< True when the library accepted the runstring.
    std::vector<std::string> errors;         ///< Why the runstring was rejected; empty when `parsed`.
    std::vector<std::string> warnings;       ///< Library notes plus the problems found in the envelopes and the initial state.
    std::vector<SlotPreview> slots;          ///< Declared envelope slots in declaration order.
    bool                     random = false; ///< `--initRandom` is present.
    double                   random_amplitude = 0.0; ///< Amplitude of the random initial state.
    std::string              random_distribution;    ///< Distribution of the random initial state.

    /**
     * @brief Number of slots that hold at least one component.
     * @return [int] Count of non-empty slots.
     */
    int filledSlots() const;
};

/**
 * @brief Parses @p runstring with the library and summarizes what it would launch.
 * Warns about an empty pump in a system that declares one, an envelope that loads a missing file, a
 * zero initial state (no random draw, no initial-state or pulse envelope, no stochastic term) and any
 * note the library's launch checks raise. A runstring the library rejects yields `parsed == false` and the errors.
 * @param[in] runstring [const std::string&] Text a Launch would run.
 * @return [LaunchPreview] The summary.
 */
LaunchPreview previewLaunch( const std::string& runstring );

}

#endif
