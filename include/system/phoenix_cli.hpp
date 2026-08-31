#pragma once

#include <string>
#include <vector>

namespace PHOENIX {

// The parsed `--load <file> [replay|resume] [exclude <selectors>]` directive
// (A2, D-A2-7 / D-A2-8). `replay` is false for the default resume behaviour.
struct LoadDirective {
    bool                present = false;
    std::string         file;
    bool                replay  = false; // true = recompute from t=0, ignore stored state/matrices
    std::vector<std::string> exclude;   // "matrices", "params", "layout", "snapshots", ...
};

// Parse `--load ...` out of `argv` (argv[0] is the program name), remove the
// directive tokens (they are a run-mode directive, not solver parameters), and
// — unless `exclude` contains "params" — PREPEND the loaded .phoenix's
// config.runstring so the real CLI args, which follow, take precedence
// (D-A2-8: CLI > loaded file > defaults).
//
// The loaded config's `--path` is dropped during the prepend so no absolute
// output path leaks into a ported/cluster run (D-A2-10); the caller supplies
// the output location on the command line.
//
// Returns false + sets `err` on a malformed directive or an unloadable project.
bool applyLoadDirective( std::vector<std::string>& argv_in_out, LoadDirective& directive,
                         std::string& err );

inline bool loadExcludes( const LoadDirective& d, const std::string& selector ) {
    for ( const auto& s : d.exclude )
        if ( s == selector ) return true;
    return false;
}

} // namespace PHOENIX
