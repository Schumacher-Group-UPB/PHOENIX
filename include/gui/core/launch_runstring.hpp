#pragma once

#ifdef SFML_RENDER

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace PHOENIX {
class SystemParameters;
struct ParameterDescriptor;
} // namespace PHOENIX

namespace PHOENIX::Gui {

// The single serializer for "what the next launch will run".
//
// Structural parameters (--N --L --subgrids --boundary -tetm -dense) deliberately
// have NO setter in the ParameterRegistry: --config load and timeline replay both
// walk `d.set` unconditionally, so giving them one would let a config load change
// the grid under a running solver. They are therefore staged as TEXT and merged
// into the runstring at launch time instead of being written into a live
// SystemParameters.
//
// Substitution rather than a copied-and-edited SystemParameters is deliberate:
// toRunstring() stays the one serializer, so the Setup window, the Developer
// window's structural tab and a config save can never drift apart.

// The two structural entries that are bare flags rather than key + values.
bool isStructuralFlagKey( const std::string& key );

// One staged structural setting as a config line ("" = emit nothing).
std::string structuralLine( const std::string& key, const std::string& value );

// The text a staging field starts from. For most keys the descriptor's
// default_fn already prints a runstring-shaped value ("400 400", "zero zero",
// "true"), so it is used verbatim. --L is the exception: its default_fn prints
// the human form "x: 40 y: 40", which is not valid after "--L".
std::string stagedStructuralSeed( const ParameterDescriptor& d, SystemParameters& sys );

// Seed a full staging map (cli_key -> text) from the live values.
std::map<std::string, std::string> seedStagedStructural( SystemParameters& sys );

// The current SystemParameters' runstring with its structural lines replaced by
// `staged`. This is what a Launch runs and what the structural tab displays.
std::string composeLaunchRunstring( const SystemParameters& sys,
                                    const std::map<std::string, std::string>& staged );

// Split a runstring into argv-style tokens the same way readConfigFromFile()
// does (whitespace split, '#' starts a comment, one blank separator token per
// line so keyword blocks terminate).
std::vector<std::string> tokenizeRunstring( const std::string& runstring );

// The staged structural edits plus the launch options that are not parameters.
// Owned by GuiApp, reachable through GuiContext, shared by the Setup window and
// the Developer window's structural tab.
struct SetupModel {
    std::map<std::string, std::string> staged;
    bool seeded = false;

    // "Start paused" replaces the old started_without_args auto-pause heuristic:
    // an explicit choice instead of a guess about how the process was invoked.
    bool start_paused = false;

    void seedFrom( SystemParameters& sys ) {
        staged = seedStagedStructural( sys );
        seeded = true;
    }
    void ensureSeeded( SystemParameters& sys ) {
        if ( !seeded ) seedFrom( sys );
    }
};

// Result of the HOST-SIDE launch check. Everything here happens before any
// device call: the tokens are parsed into a real SystemParameters (which is what
// catches a malformed envelope or an unparseable number) and the resolved values
// are range-checked. On success the constructed SystemParameters is handed over
// so the session can adopt it — parsing it twice would print the whole startup
// banner twice and re-create the workspace directory for nothing.
struct LaunchCandidate {
    std::unique_ptr<SystemParameters> system; // null unless every check passed
    std::vector<std::string>          errors;
    std::vector<std::string>          warnings;

    bool ok() const {
        return system != nullptr;
    }
};

LaunchCandidate prepareLaunch( const std::string& runstring );

} // namespace PHOENIX::Gui

#endif // SFML_RENDER
