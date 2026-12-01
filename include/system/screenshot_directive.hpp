#pragma once

/**
 * @file screenshot_directive.hpp
 * @brief The parsed `--screenshot` launch directive: a scripted GUI capture.
 */

#include <cstdint>
#include <string>
#include <vector>

namespace PHOENIX {

/**
 * @brief Parsed `--screenshot` keyword block.
 * Describes how the GUI is driven, not what is simulated, so SystemParameters::toRunstring()
 * never emits it.
 */
struct ScreenshotDirective {
    /**
     * @brief The condition that must hold before the capture is taken.
     */
    enum class Trigger {
        Ready, ///< The first published display mirror (the default).
        Time,  ///< Simulation time has reached `after_t`.
        Steps, ///< The iteration count has reached `after_steps`.
        End,   ///< The solver thread has finished.
    };

    bool                     enabled = false;     ///< True when `--screenshot` was given.
    std::string              dir;                 ///< Output folder; empty selects `<--path>/screenshots`.
    std::vector<std::string> windows;             ///< Window filter; empty captures every window.
    std::vector<std::string> open_windows;        ///< Windows to open before the capture (`open`), including the on-demand ones no flag shows by default.
    Trigger                  trigger = Trigger::Ready; ///< When to capture.
    double                   after_t = 0.0;       ///< Simulation time in ps for Trigger::Time.
    std::uint64_t            after_steps = 0;     ///< Iteration count for Trigger::Steps.
    bool                     full = false;        ///< Also write the docked main window as `workspace.png`.
    bool                     hidden = false;      ///< Hide the main window for the whole run.
    bool                     exit_after = false;  ///< Close the GUI once the capture is written.
};

namespace cli {

/**
 * @brief Parses the last `--screenshot` clause.
 * Grammar: `--screenshot [dir <path>] [windows <a,b,...>] [open <a,b,...>] [after <T> [ps] | after steps <N> | after end]
 * [full] [hidden] [exit]`. Keywords stop at the next dash-prefixed flag. Unknown or malformed
 * keywords are errors, like every other unknown CLI token.
 * @param[in] argc [int] Argument count.
 * @param[in] argv [char**] Argument vector.
 * @return [ScreenshotDirective] The directive; `enabled` is false when the flag is absent.
 * @throws std::runtime_error on an unknown keyword or an unreadable `after` argument.
 */
ScreenshotDirective parseScreenshotClause( int argc, char** argv );

}

}
