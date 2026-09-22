#pragma once

#ifdef SFML_RENDER

/**
 * @file launch_runstring.hpp
 * @brief The single serializer for "what the next launch will run".
 *
 * Structural parameters (--N --L --subgrids --boundary -tetm -dense) deliberately
 * have NO setter in the ParameterRegistry: --config load and timeline replay both
 * walk `d.set` unconditionally, so giving them one would let a config load change
 * the grid under a running solver. They are therefore staged as TEXT and merged
 * into the runstring at launch time instead of being written into a live
 * SystemParameters.
 *
 * Substitution rather than a copied-and-edited SystemParameters is deliberate:
 * toRunstring() stays the one serializer, so the Setup window, the Developer
 * window's structural tab and a config save can never drift apart.
 */

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "system/phoenix_cli.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX {
class SystemParameters;
struct ParameterDescriptor;
} // namespace PHOENIX

namespace PHOENIX::Gui {

/** @brief The two structural entries that are bare flags rather than key + values. */
bool isStructuralFlagKey( const std::string& key );

/** @brief One staged structural setting as a config line ("" = emit nothing). */
std::string structuralLine( const std::string& key, const std::string& value );

/**
 * @brief The text a staging field starts from. For most keys the descriptor's
 * default_fn already prints a runstring-shaped value ("400 400", "zero zero",
 * "true"), so it is used verbatim. --L is the exception: its default_fn prints
 * the human form "x: 40 y: 40", which is not valid after "--L".
 */
std::string stagedStructuralSeed( const ParameterDescriptor& d, SystemParameters& sys );

/** @brief Seed a full staging map (cli_key -> text) from the live values. */
std::map<std::string, std::string> seedStagedStructural( SystemParameters& sys );

/**
 * @brief The current SystemParameters' runstring with its structural lines replaced by
 * `staged`. This is what a Launch runs and what the structural tab displays.
 */
std::string composeLaunchRunstring( const SystemParameters& sys,
                                    const std::map<std::string, std::string>& staged );

/**
 * @brief Same as composeLaunchRunstring, but the base is an explicit runstring instead
 * of a live SystemParameters — used when an imported project's config is the base
 * (setup_.import_runstring) rather than the boot configuration.
 */
std::string composeLaunchRunstringFromBase( const std::string& base,
                                            const std::map<std::string, std::string>& staged );

/**
 * @brief A next-launch config for switching to a different system definition: the
 * current configuration's GENERAL settings are kept, but every system-specific
 * line is dropped — the inline `--system <params>` block, the declared
 * `--envelope` slots, `-tetm` (derived from the new document) and the
 * output/analysis selectors, which name matrices the new system may not declare.
 * The Setup's staged structural edits (grid/size/subgrids/boundary/dense) are
 * merged in, EXCEPT `-tetm` — the selected system decides its own twin mode.
 * `system_override` is a catalog selection token: a built-in name or a path.
 */
std::string composeSystemSwitchRunstring( const SystemParameters& sys,
                                          const std::string& system_override,
                                          const std::map<std::string, std::string>& staged );

/**
 * @brief Split a runstring into argv-style tokens the same way readConfigFromFile()
 * does (whitespace split, '#' starts a comment, one blank separator token per
 * line so keyword blocks terminate).
 */
std::vector<std::string> tokenizeRunstring( const std::string& runstring );

/**
 * @brief The staged structural edits plus the launch options that are not parameters.
 * Owned by GuiApp, reachable through GuiContext, shared by the Setup window and
 * the Developer window's structural tab.
 */
struct SetupModel {
    std::map<std::string, std::string> staged; ///< cli_key -> staged text.
    bool seeded = false;                       ///< whether staged has been seeded from a run.

    /**
     * @brief The system staged for the next launch: a SystemCatalog selection token — a
     * built-in name or a `.system` path. Seeded from the active system; a value
     * different from it is what the picker's "Switch system" relaunch acts on.
     */
    std::string selected_system;

    /**
     * @brief Diagnostics from the last failed "Load file..." (shown inline by the
     * picker; a malformed file never crashes the application).
     */
    std::string system_error;

    /** @brief Explicit "start paused" choice for the next launch. */
    bool start_paused = false;

    /**
     * @brief "Export project at end": additively write a .phoenix when the launched run
     * finishes. Never displaces the workspace-folder dump; --config and projects
     * keep working unchanged.
     */
    bool            export_project = false; ///< additively write a .phoenix when the run finishes.
    std::string     export_path;            ///< "" = default <--path>/<name>.phoenix
    PhoenixProfile  export_profile = PhoenixProfile::Full; ///< how much the exported project embeds.

    /**
     * @brief A project staged for import into this (pre-launch) configuration. `imported`
     * holds the matrix/state/layout payload to restore on launch; `import_runstring`
     * is the precedence-composed config (imported project config overlaid by the
     * boot CLI args, so CLI > project); the diff is what the Setup review shows.
     */
    bool                        import_staged = false; ///< whether a project is staged for import.
    PhoenixLoadData             imported;              ///< matrix/state/layout payload to restore on launch.
    ProjectDirective            import_directive;      ///< how the import was requested.
    std::string                 import_runstring;      ///< precedence-composed config for the import.
    std::vector<std::string>    import_diff;           ///< diff shown by the Setup review.
    std::vector<std::string>    import_log;            ///< import diagnostics.

    /** @brief Seed the staged map from the live values if not already seeded. */
    void seedFrom( SystemParameters& sys );

    /** @brief Seed once, if not already seeded. */
    void ensureSeeded( SystemParameters& sys ) {
        if ( !seeded ) seedFrom( sys );
    }
};

/**
 * @brief Compose a next-launch config with CLI > project precedence: the imported
 * project's config.runstring is the base, and `boot_tokens` (the CLI tokens that
 * launched this process, already directive-stripped) are appended so they win.
 * The project's --path is dropped. Used by the GUI's Setup import.
 */
std::string composeImportedRunstring( const std::string& project_runstring,
                                      const std::vector<std::string>& boot_tokens );

/**
 * @brief Result of the HOST-SIDE launch check. Everything here happens before any
 * device call: the tokens are parsed into a real SystemParameters (which is what
 * catches a malformed envelope or an unparseable number) and the resolved values
 * are range-checked. On success the constructed SystemParameters is handed over
 * so the session can adopt it — parsing it twice would print the whole startup
 * banner twice and re-create the workspace directory for nothing.
 */
struct LaunchCandidate {
    std::unique_ptr<SystemParameters> system;   ///< null unless every check passed
    std::vector<std::string>          errors;   ///< fatal problems that block the launch.
    std::vector<std::string>          warnings; ///< non-fatal problems to surface to the user.

    /** @brief Whether the launch may proceed (a SystemParameters was built). */
    bool ok() const {
        return system != nullptr;
    }
};

/** @brief Parse and validate a runstring into a launch candidate. */
LaunchCandidate prepareLaunch( const std::string& runstring );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
