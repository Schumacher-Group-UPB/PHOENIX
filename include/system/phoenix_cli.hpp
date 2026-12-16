#pragma once

/**
 * @file phoenix_cli.hpp
 * @brief Parsing of the `--project` directive, and runstring path stripping.
 */

#include <string>
#include <vector>

#include "system/phoenix_project.hpp"

namespace PHOENIX {

/**
 * @brief The parsed `--project import|export|none` directive.
 *
 * `import <file> [replay|resume] [exclude <selectors>]`, `export [<path>]
 * [profile config-only|config+state|full]`, or `none`.
 */
struct ProjectDirective {
    /**
     * @brief The requested verb.
     */
    enum class Verb {
        None,   ///< No directive given.
        Import, ///< Load a project.
        Export, ///< Write a project at end-of-run.
    };

    Verb verb = Verb::None; ///< Parsed verb.

    bool no_export = false; ///< True when `--project none` was given explicitly, as opposed to no directive at all.

    std::string         file;            ///< Import source path.
    bool                replay  = false; ///< true = recompute from t=0, ignore stored state/matrices.
    std::vector<std::string> exclude;    ///< "matrices", "state", "params", "layout", "snapshots", ...

    std::string     export_path;              ///< "" = `<--path>/<name>.phoenix`.
    PhoenixProfile  export_profile = PhoenixProfile::Full; ///< Export profile.
};

/**
 * @brief Parse `--project ...` out of @p argv and remove the directive tokens.
 * The block runs from the verb to the next dash-prefixed token, so only the
 * verb's own positional arguments are consumed as directive tokens.
 * @param[in,out] argv_in_out [std::vector<std::string>&] argv with the directive block removed; for an import the loaded
 * project's runstring is prepended, so the real CLI args that follow take precedence.
 * @param[in,out] directive [ProjectDirective&] Directive to fill with the parsed verb, file, profile and exclude set.
 * @param[in,out] boot_tokens [std::vector<std::string>&] Receives the caller's original tokens minus the directive block, so
 * the GUI can re-overlay CLI precedence on a project imported later.
 * @param[in,out] err [std::string&] Receives an error message on failure.
 * @return [bool] false on a malformed directive or an unloadable project.
 */
bool applyProjectDirective( std::vector<std::string>& argv_in_out, ProjectDirective& directive,
                            std::vector<std::string>& boot_tokens, std::string& err );

/**
 * @brief True when `selector` is listed in the directive's `exclude` set.
 * @param[in] d [const ProjectDirective&] Parsed directive.
 * @param[in] selector [const std::string&] Project member name, e.g. "matrices" or "state".
 * @return [bool] true when the selector is in @c d.exclude.
 */
inline bool projectExcludes( const ProjectDirective& d, const std::string& selector ) {
    for ( const auto& s : d.exclude )
        if ( s == selector ) return true;
    return false;
}

/**
 * @brief Remove the output-location directives from a config.runstring.
 *
 * Drops `--path`, `--workspace`, `--outputPath`, `--config` and `--timeline`, each
 * together with its value. Line structure is preserved so keyword blocks (`--jit`,
 * `--autotune`) still terminate correctly.
 * `--path`, `--workspace`, `--outputPath`, `--config` and `--timeline` are
 * removed with their values so a ported run writes where the importing
 * invocation says; the line structure is kept for the keyword blocks.
 * @param[in] runstring [const std::string&] Runstring stored in a project's config.
 * @return [std::string] Runstring without output-location directives.
 */
std::string stripRunstringPaths( const std::string& runstring );

}

