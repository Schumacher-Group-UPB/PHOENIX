#pragma once

#include <string>
#include <vector>

#include "system/phoenix_project.hpp"

namespace PHOENIX {

// The parsed `--project import|export` directive (A2, D-A2-7 / D-A2-8 /
// D-A2-9). One flag, two verbs:
//   import <file> [replay|resume] [exclude <selectors>]   -- resume/replay a save
//   export [<path>] [profile config-only|config+state|full] -- write at end-of-run
// `replay` is false for the default resume behaviour.
struct ProjectDirective {
    enum class Verb { None, Import, Export };

    Verb verb = Verb::None;

    // import
    std::string         file;
    bool                replay  = false; // true = recompute from t=0, ignore stored state/matrices
    std::vector<std::string> exclude;   // "matrices", "state", "params", "layout", "snapshots", ...

    // export
    std::string     export_path;              // "" = <--path>/<name>.phoenix
    PhoenixProfile  export_profile = PhoenixProfile::Full;
};

// Parse `--project ...` out of `argv` (argv[0] is the program name), remove the
// directive tokens (it is a run-mode directive, not solver parameters), and fill
// `directive`.
//
// For IMPORT, and unless `exclude` contains "params", the loaded .phoenix's
// config.runstring is PREPENDED so the real CLI args, which follow, take
// precedence (D-A2-8: CLI > loaded file > defaults). The loaded config's `--path`
// is dropped during the prepend so no absolute output path leaks into a
// ported/cluster run (D-A2-10).
//
// `boot_tokens` receives the caller's ORIGINAL CLI tokens (minus the directive
// block, without any import-prepend) so the GUI can re-overlay CLI precedence on
// a project imported later from the Setup screen.
//
// Returns false + sets `err` on a malformed directive or an unloadable project.
bool applyProjectDirective( std::vector<std::string>& argv_in_out, ProjectDirective& directive,
                            std::vector<std::string>& boot_tokens, std::string& err );

inline bool projectExcludes( const ProjectDirective& d, const std::string& selector ) {
    for ( const auto& s : d.exclude )
        if ( s == selector ) return true;
    return false;
}

// Remove the output-location directives from a config.runstring so an absolute
// output path never survives into a ported/cluster run (D-A2-10). Drops `--path`
// and its value and every `--config`; line structure is preserved so keyword
// blocks (--jit/--autotune/--debug) still terminate correctly. Used by the CLI's
// --project import prepend (applyProjectDirective) and by the GUI when it
// rebuilds a session from a loaded project.
std::string stripRunstringPaths( const std::string& runstring );

} // namespace PHOENIX
