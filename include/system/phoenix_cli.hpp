#pragma once

/**
 * @file phoenix_cli.hpp
 * @brief The parsed `--project import|export` directive.
 */

#include <string>
#include <vector>

#include "system/phoenix_project.hpp"

namespace PHOENIX {

/**
 * @brief The parsed `--project import|export|none` directive. One flag, three verbs:
 * ```
 *   import <file> [replay|resume] [exclude <selectors>]     -- resume/replay a save
 *   export [<path>] [profile config-only|config+state|full] -- write at end-of-run
 *   none                                                    -- suppress the end-of-run write
 * ```
 * `replay` is false for the default resume behaviour. `none` is an explicit no-op:
 * since M6.3 the headless default is already "write no project", so `none` exists
 * only so a caller can be unambiguous (and so `toRunstring`/scripts can suppress a
 * previously-configured export deterministically).
 */
struct ProjectDirective {
    /** @brief The requested verb. */
    enum class Verb {
        None,   ///< No directive given.
        Import, ///< Load a project.
        Export, ///< Write a project at end-of-run.
    };

    Verb verb = Verb::None; ///< Parsed verb.

    /**
     * @brief True when `--project none` was given explicitly. Distinct from
     * Verb::None-with-no-directive so a caller can tell "no directive" from
     * "explicitly suppress"; both leave save_on_finish_ false in the headless path.
     */
    bool no_export = false;

    std::string         file;            ///< Import source path.
    bool                replay  = false; ///< true = recompute from t=0, ignore stored state/matrices.
    std::vector<std::string> exclude;    ///< "matrices", "state", "params", "layout", "snapshots", ...

    std::string     export_path;              ///< "" = `<--path>/<name>.phoenix`.
    PhoenixProfile  export_profile = PhoenixProfile::Full; ///< Export profile.
};

/**
 * @brief Parse `--project ...` out of `argv`, remove the directive tokens (it is
 *        a run-mode directive, not solver parameters), and fill `directive`.
 *
 * For IMPORT, and unless `exclude` contains "params", the loaded .phoenix's
 * config.runstring is PREPENDED so the real CLI args, which follow, take
 * precedence (CLI > loaded file > defaults). The loaded config's `--path` is
 * dropped during the prepend so no absolute output path leaks into a
 * ported/cluster run.
 *
 * @param argv_in_out  argv with the directive block removed (and, for import,
 *                     with the loaded runstring prepended). argv[0] is the
 *                     program name.
 * @param directive    receives the parsed directive.
 * @param boot_tokens  receives the caller's ORIGINAL CLI tokens (minus the
 *                     directive block, without any import-prepend) so the GUI can
 *                     re-overlay CLI precedence on a project imported later from
 *                     the Setup screen.
 * @param err          receives an error message on failure.
 * @return false on a malformed directive or an unloadable project.
 */
bool applyProjectDirective( std::vector<std::string>& argv_in_out, ProjectDirective& directive,
                            std::vector<std::string>& boot_tokens, std::string& err );

/** @brief True when `selector` is listed in the directive's `exclude` set. */
inline bool projectExcludes( const ProjectDirective& d, const std::string& selector ) {
    for ( const auto& s : d.exclude )
        if ( s == selector ) return true;
    return false;
}

/**
 * @brief Remove the output-location directives from a config.runstring.
 *
 * Drops `--path` and its value and every `--config`; line structure is preserved
 * so keyword blocks (`--jit`/`--autotune`) still terminate correctly.
 * This keeps an absolute output path from surviving into a ported/cluster run.
 * Used by the CLI's `--project import` prepend (applyProjectDirective) and by the
 * GUI when it rebuilds a session from a loaded project.
 */
std::string stripRunstringPaths( const std::string& runstring );

} // namespace PHOENIX
