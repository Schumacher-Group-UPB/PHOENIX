#pragma once

#ifdef SFML_RENDER

/**
 * @file launch_runstring.hpp
 * @brief The single serializer for "what the next launch will run".
 *
 * Structural parameters (--N, --L, --solver, --boundary, -tetm, -dense) have no
 * setter in the ParameterRegistry on purpose: --config load and timeline replay
 * walk `d.set` unconditionally, so a setter would let a config load change the grid
 * under a running solver. They are staged as text and merged into the runstring at
 * launch time instead.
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
}

namespace PHOENIX::Gui {

/**
 * @brief Reports whether a structural entry is a bare flag; none are left, so this is always false.
 * @param[in] key [const std::string&] Structural key (CLI option name) to test.
 * @return [bool] Always false.
 */
bool isStructuralFlagKey( const std::string& key );

/**
 * @brief Renders one staged key/value pair as runstring lines, or nothing when the value is empty.
 * A value of several lines (a repeatable option such as `--zone`) yields one `key line` line per value line.
 * @param[in] key [const std::string&] Structural option key, written with its leading dashes.
 * @param[in] value [const std::string&] Staged text for the option; an empty string suppresses the line.
 * @return [std::string] The "key value" lines, or an empty string when @p value is empty.
 */
std::string structuralLine( const std::string& key, const std::string& value );

/**
 * @brief The text a staging field starts from.
 *
 * The descriptor's default_fn already prints a runstring-shaped value ("400 400",
 * "40 40", "zero zero"), so it is used verbatim and nothing is rounded.
 * @param[in] d [const ParameterDescriptor&] Structural option descriptor whose staging seed is wanted.
 * @param[in,out] sys [SystemParameters&] Live parameters the descriptor's default is read from.
 * @return [std::string] Runstring-shaped initial text for the staging field.
 */
std::string stagedStructuralSeed( const ParameterDescriptor& d, SystemParameters& sys );

/**
 * @brief Seed a full staging map (cli_key -> text) from the live values.
 * @param[in,out] sys [SystemParameters&] Live parameters the staging text is read from.
 * @return [std::map<std::string, std::string>] Map from structural CLI key to its initial staging text.
 */
std::map<std::string, std::string> seedStagedStructural( SystemParameters& sys );

/**
 * @brief The current SystemParameters' runstring with its structural lines replaced by
 * `staged`. This is what a Launch runs and what the structural tab displays.
 * @param[in] sys [const SystemParameters&] Live parameters whose runstring forms the base.
 * @param[in] staged [const std::map<std::string, std::string>&] Staged structural values, keyed by CLI key; they replace the base's structural lines.
 * @return [std::string] The composed runstring.
 */
std::string composeLaunchRunstring( const SystemParameters& sys,
                                    const std::map<std::string, std::string>& staged );

/**
 * @brief Same as composeLaunchRunstring, but the base is an explicit runstring instead
 * of a live SystemParameters — used when an imported project's config is the base
 * (setup_.import_runstring) rather than the boot configuration.
 * @param[in] base [const std::string&] Base runstring text.
 * @param[in] staged [const std::map<std::string, std::string>&] Staged structural values, keyed by CLI key; they replace the base's structural lines.
 * @return [std::string] The composed runstring.
 */
std::string composeLaunchRunstringFromBase( const std::string& base,
                                            const std::map<std::string, std::string>& staged );

/**
 * @brief A next-launch config that switches to a different system definition.
 *
 * The current configuration's GENERAL settings are kept, but every
 * system-specific line is dropped: the inline `--system <params>` block, the
 * declared `--envelope` slots, `-tetm` (derived from the new document) and the
 * output/analysis selectors, which name matrices the new system may not declare.
 * The Setup's staged structural edits are merged in, except `-tetm`, since the
 * selected system decides its own twin mode.
 * Lines whose first token names a system-specific resource cannot survive the
 * switch, because the new document may not declare them, so they are dropped and
 * the general settings are kept; `--zone` is dropped too, from the base and from the staged values (the zones were resolved against the old system's envelopes). `--output type`, `--output precision` and
 * `--output global` are run-wide rather than system-specific and stay. The
 * staged structural edits are re-applied last so a switch honours the window.
 * @param[in] sys [const SystemParameters&] Live parameters whose general settings are kept.
 * @param[in] system_override [const std::string&] A catalog selection token: a built-in name or a path.
 * @param[in] staged [const std::map<std::string, std::string>&] Staged structural values, keyed by CLI key, re-applied last.
 * @return [std::string] The runstring for the switched system.
 */
std::string composeSystemSwitchRunstring( const SystemParameters& sys,
                                          const std::string& system_override,
                                          const std::map<std::string, std::string>& staged );

/**
 * @brief Builds the SystemParameters a runstring describes, without the launch checks.
 * @param[in] runstring [const std::string&] Text a launch would run.
 * @param[out] error [std::string&] Receives why the runstring was rejected (empty runstring, library error); untouched on success.
 * @return [std::unique_ptr<SystemParameters>] The parameters, or null when the runstring is empty or the library rejects it.
 */
std::unique_ptr<SystemParameters> parseLaunchParameters( const std::string& runstring, std::string& error );

/**
 * @brief Split a runstring into argv-style tokens the same way readConfigFromFile()
 * does (whitespace split, '#' starts a comment, one blank separator token per
 * line so keyword blocks terminate).
 * Delegating to the shared tokenizer keeps Launch, config load and project import
 * identical, including the bare blank token that terminates each keyword block.
 * @param[in] runstring [const std::string&] Runstring text to split.
 * @return [std::vector<std::string>] Argv-style tokens, with one blank separator token per source line.
 */
std::vector<std::string> tokenizeRunstring( const std::string& runstring );

/**
 * @brief Why the zone editors are unavailable while a system switch is staged (SetupModel::systemSwitchStaged()).
 */
inline constexpr const char* kZonesDroppedOnSwitch =
    "Zones are dropped when the system is switched, because they were placed against the old system's envelopes. "
    "Select the active system again to edit them.";

/**
 * @brief The staged structural edits plus the launch options that are not parameters.
 * Owned by GuiApp, reachable through GuiContext, shared by the Setup window and
 * the Developer window's structural tab.
 */
struct SetupModel {
    std::map<std::string, std::string> staged; ///< cli_key -> staged text.
    bool seeded = false;                       ///< whether staged has been seeded from a run.

    std::string selected_system; ///< The system staged for the next launch: a SystemCatalog selection token, built-in name or `.system` path. Seeded from the active system; the picker's "Switch system" relaunch acts on a value different from it.

    std::string system_error; ///< Diagnostics from the last failed "Load file...". Shown inline by the picker; a malformed file never crashes the application.

    bool start_paused = false; ///< Explicit "start paused" choice for the next launch.

    bool            export_project = false; ///< "Export project at end": additively writes a .phoenix when the launched run finishes. It never displaces the workspace-folder dump, and --config and projects keep working unchanged.
    std::string     export_path;            ///< "" = default <--path>/<name>.phoenix
    PhoenixProfile  export_profile = PhoenixProfile::Full; ///< how much the exported project embeds.

    bool                        import_staged = false; ///< A project staged for import into this pre-launch configuration. `imported` holds the matrix, state and layout payload to restore on launch; `import_runstring` is the precedence-composed config, the imported project's config overlaid by the boot CLI args so CLI wins; `import_diff` is what the Setup review shows.
    PhoenixLoadData             imported;              ///< matrix/state/layout payload to restore on launch.
    ProjectDirective            import_directive;      ///< how the import was requested.
    std::string                 import_runstring;      ///< precedence-composed config for the import.
    std::vector<std::string>    import_diff;           ///< diff shown by the Setup review.
    std::vector<std::string>    import_log;            ///< import diagnostics.

    /**
     * @brief Seed the staged map from the live values if not already seeded.
     * The staged system starts at the active one, so the picker only stages a switch
     * when the user chooses a different entry.
     * @param[in,out] sys [SystemParameters&] Live parameters the staged map is seeded from.
     */
    void seedFrom( SystemParameters& sys );

    /**
     * @brief Seed once, if not already seeded.
     * @param[in,out] sys [SystemParameters&] Live parameters the staged map is seeded from when not yet seeded.
     */
    void ensureSeeded( SystemParameters& sys ) {
        if ( !seeded ) seedFrom( sys );
    }

    /**
     * @brief Whether the next launch switches to a different system definition (composeSystemSwitchRunstring()), which drops the staged `--zone` lines.
     * @param[in] active_system [const std::string&] Name of the active system.
     * @return [bool] true when a system other than the active one is staged and no project import is staged.
     */
    bool systemSwitchStaged( const std::string& active_system ) const {
        return !import_staged && !selected_system.empty() && selected_system != active_system;
    }
};

/**
 * @brief Composes a next-launch config with CLI over project precedence.
 *
 * The imported project's config.runstring is the base and `boot_tokens` — the CLI
 * tokens that launched this process, already directive-stripped — are appended so
 * they win. The project's --path is dropped.
 * The project config is the base and the boot tokens are appended on a trailing
 * line so they win; the project's `--path` is dropped.
 * @param[in] project_runstring [const std::string&] Runstring stored in the project's configuration; the base of the result.
 * @param[in] boot_tokens [const std::vector<std::string>&] Command-line tokens of this process, directive-stripped; appended so they take precedence.
 * @return [std::string] The composed runstring.
 */
std::string composeImportedRunstring( const std::string& project_runstring,
                                      const std::vector<std::string>& boot_tokens );

/**
 * @brief Result of the host-side launch check.
 *
 * Everything happens before any device call: the tokens are parsed into a real
 * SystemParameters, which catches a malformed envelope or an unparseable number,
 * and the resolved values are range-checked. On success the constructed
 * SystemParameters is handed over so the session can adopt it — parsing twice would
 * print the startup banner twice and re-create the workspace directory for nothing.
 */
struct LaunchCandidate {
    std::unique_ptr<SystemParameters> system;   ///< null unless every check passed
    std::vector<std::string>          errors;   ///< fatal problems that block the launch.
    std::vector<std::string>          warnings; ///< non-fatal problems to surface to the user.

    /**
     * @brief Whether the launch may proceed (a SystemParameters was built).
     * @return [bool] True when the candidate parameters were built.
     */
    bool ok() const {
        return system != nullptr;
    }
};

/**
 * @brief Parses a runstring into a candidate configuration and range-checks the result.
 * Tokens are parsed by a real SystemParameters, which throws rather than exiting,
 * so a rejected Launch leaves the process running; argv[0] is a placeholder
 * program name, matching how the session's token constructor builds argv. The
 * subgrid divisibility checks only bite for an explicit `--solver subgrid`,
 * because calculateAuto() fills an unset count with a divisor already.
 * @param[in] runstring [const std::string&] Runstring text to parse.
 * @return [LaunchCandidate] The candidate, with the built parameters or the rejection message.
 */
LaunchCandidate prepareLaunch( const std::string& runstring );

}

#endif
