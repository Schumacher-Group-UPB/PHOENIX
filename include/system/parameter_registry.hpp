#pragma once

/**
 * @file parameter_registry.hpp
 * @brief The single table of CLI flags and the parsing that consumes it.
 *
 * Assembled at startup from the general descriptors and the system descriptors synthesized
 * from the selected document. It drives the CLI parser, `--help`, the GUI parameter editor,
 * config loading and timeline replay.
 */

#include <cctype>
#include <charconv>
#include <cstdlib>
#include <functional>
#include <optional>
#include <algorithm>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>
#include "system/param_value.hpp"
#include "system/system_parameters.hpp"
#include "system/units.hpp"
#include "system/definition/active_system.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX {

/**
 * @brief Section headings for `--help` and for the GUI's parameter editor, in print order.
 * @note Time/Physics/Solver/Output/Misc also group the GUI editor, so moving an entry between
 * them silently rearranges the GUI. `System` renders the active document's parameters.
 */
enum class ParamCategory { Files, Time, Numerics, Physics, Solver, Output, Envelope, Modes, Misc, System };
/**
 * @brief The CLI/editor value kind of a parameter.
 */
enum class ParamType { Real, Int, Bool, String };

/**
 * @brief Human-readable category section header.
 * @param[in] c [ParamCategory] Category to name.
 * @return [const char*] Static, human-readable section title.
 * @note The Time/Physics/Solver/Output/Misc titles are rendered verbatim by the GUI's
 * parameter editor, so changing one changes the GUI. The remaining sections hold only
 * documentation-only entries and appear in `--help` alone.
 */
inline const char* categoryTitle( ParamCategory c ) {
    switch ( c ) {
        case ParamCategory::Time:      return "Time Control";
        case ParamCategory::Physics:   return "Physics";
        case ParamCategory::Solver:    return "Solver";
        case ParamCategory::Output:    return "Output";
        case ParamCategory::Misc:      return "Misc";
        case ParamCategory::Files:     return "Files & Paths";
        case ParamCategory::Numerics:  return "Numerical parameters";
        case ParamCategory::Envelope:  return "Envelopes";
        case ParamCategory::Modes:     return "Benchmarking & Modes";
        case ParamCategory::System:    return "System parameters";
    }
    return "Misc";
}

/**
 * @brief Help-only section grouping.
 * @note Deliberately separate from ParamCategory: the GUI editor groups its widgets by
 * ParamCategory, so `--help` can be regrouped without disturbing it. The `helpSection*`
 * helpers are the single source of truth for the help table's sections and their order.
 */
enum class HelpSection {
    Help,      ///< --help / --helpVerbose / --markdown and usage.
    System,    ///< The active system definition and its declared parameters.
    Grid,      ///< Grid, domain size, boundaries, structural allocation.
    Time,      ///< Time integration and output cadence.
    Solver,    ///< Time-stepping scheme, execution mode, kernels.
    Hardware,  ///< Backend, device, precision, host threads.
    Random,    ///< RNG, noise and initial-state randomization.
    Envelope,  ///< Envelope grammar and slots.
    Output,    ///< Output selection, file formats and paths.
    Analysis,  ///< Headless tracking / statistics tooling.
    Benchmark, ///< Benchmarking and harness run modes.
    Runtime,   ///< Console policy, JIT, autotune, I/O pool, launch directives.
    Gui,       ///< Flags that decide how the GUI starts and is driven.
    Project,   ///< .phoenix project persistence.
};

/**
 * @brief Human-readable help-section header.
 * @param[in] s [HelpSection] Section to name.
 * @return [const char*] Static string for the section.
 */
inline const char* helpSectionTitle( HelpSection s ) {
    switch ( s ) {
        case HelpSection::Help:      return "Help & Usage";
        case HelpSection::System:    return "System";
        case HelpSection::Grid:      return "Grid & Geometry";
        case HelpSection::Time:      return "Time Integration";
        case HelpSection::Solver:    return "Solver & Execution";
        case HelpSection::Hardware:  return "Hardware & Precision";
        case HelpSection::Random:    return "Randomness & Initial State";
        case HelpSection::Envelope:  return "Envelopes";
        case HelpSection::Output:    return "Output & I/O";
        case HelpSection::Analysis:  return "Analysis";
        case HelpSection::Benchmark: return "Benchmarking";
        case HelpSection::Runtime:   return "Runtime & Modes";
        case HelpSection::Gui:       return "GUI & Launch";
        case HelpSection::Project:   return "Projects";
    }
    return "Other";
}

/**
 * @brief Short, dash-free section keyword accepted by `--help <topic>`.
 * @param[in] s [HelpSection] Section to name.
 * @return [const char*] Static string for the section.
 */
inline const char* helpSectionKey( HelpSection s ) {
    switch ( s ) {
        case HelpSection::Help:      return "help";
        case HelpSection::System:    return "system";
        case HelpSection::Grid:      return "grid";
        case HelpSection::Time:      return "time";
        case HelpSection::Solver:    return "solver";
        case HelpSection::Hardware:  return "hardware";
        case HelpSection::Random:    return "random";
        case HelpSection::Envelope:  return "envelope";
        case HelpSection::Output:    return "output";
        case HelpSection::Analysis:  return "analysis";
        case HelpSection::Benchmark: return "benchmark";
        case HelpSection::Runtime:   return "runtime";
        case HelpSection::Gui:       return "gui";
        case HelpSection::Project:   return "project";
    }
    return "other";
}

/**
 * @brief Help sections in print order.
 * @return [const std::vector<HelpSection>&] Every section, in the order `--help` prints them.
 */
inline const std::vector<HelpSection>& helpSectionOrder() {
    static const std::vector<HelpSection> order = {
        HelpSection::Help,    HelpSection::System,   HelpSection::Grid,     HelpSection::Time,
        HelpSection::Solver,  HelpSection::Hardware, HelpSection::Random,   HelpSection::Envelope,
        HelpSection::Output,  HelpSection::Analysis, HelpSection::Benchmark, HelpSection::Runtime,
        HelpSection::Gui,     HelpSection::Project,
    };
    return order;
}

/**
 * @brief Human-readable type label (used in --help output).
 * @param[in] t [ParamType] Type to name.
 * @return [const char*] Static type name used in argument signatures.
 */
inline const char* paramTypeName( ParamType t ) {
    switch ( t ) {
        case ParamType::Real:   return "<real>";
        case ParamType::Int:    return "<int>";
        case ParamType::Bool:   return "<flag>";
        case ParamType::String: return "<string>";
    }
    return "";
}

/**
 * @brief Deserialize a CLI/timeline value string into a typed ParamValue.
 * @param[in] type [ParamType] Target value kind.
 * @param[in] s [const std::string&] Text to parse; Bool accepts true/false/1/0/yes/no/on/off.
 * @return [ParamValue] The parsed value; an unparseable number yields zero.
 */
inline ParamValue parseParamValue( ParamType type, const std::string& s ) {
    switch ( type ) {
        case ParamType::Real:   return ParamValue{ (Type::real)std::strtod( s.c_str(), nullptr ) };
        case ParamType::Int:    return ParamValue{ (int)std::strtol( s.c_str(), nullptr, 10 ) };
        case ParamType::Bool: {
            const std::string t = Str::toLower( s );
            if ( t == "true" || t == "1" || t == "yes" || t == "on" )  return ParamValue{ true };
            if ( t == "false" || t == "0" || t == "no" || t == "off" ) return ParamValue{ false };
            return ParamValue{ std::strtol( s.c_str(), nullptr, 10 ) != 0 };
        }
        case ParamType::String: return ParamValue{ s };
    }
    return ParamValue{ std::string{} };
}

/**
 * @brief The worked example shown as QUICK START in `--help`.
 * One clause per line; the example test runs it, so it cannot go stale.
 */
inline constexpr const char* kQuickStartRunstring =
    "--system gpscalar gamma_c 0.15\n"
    "--N 256 256 --L 100 100 --boundary periodic\n"
    "--envelope pump 15 add width 10 10\n"
    "--time 500 --process output all every 5ps exactly\n"
    "--trackPoint psi 128 128 tagname center\n"
    "--path data/quickstart";

/**
 * @brief Shortest decimal text that parses back to the same value.
 * @param[in] v [double] Value to print.
 * @return [std::string] Round-trip text, e.g. `3e-06`, `0.15`, `1000`.
 */
inline std::string formatRealShort( double v ) {
    char buf[40];
    const auto r = std::to_chars( buf, buf + sizeof( buf ), v );
    return std::string( buf, r.ptr );
}

/**
 * @brief Serialize a ParamValue into a stable string (timeline events, config export).
 * @param[in] v [const ParamValue&] Value to serialize.
 * @return [std::string] Textual form; empty for an unsupported alternative.
 */
inline std::string paramValueToString( const ParamValue& v ) {
    if ( const auto* r = std::get_if<Type::real>( &v ) )    return std::to_string( (double)*r );
    if ( const auto* i = std::get_if<int>( &v ) )           return std::to_string( *i );
    if ( const auto* b = std::get_if<bool>( &v ) )          return *b ? "true" : "false";
    if ( const auto* s = std::get_if<std::string>( &v ) )   return *s;
    if ( const auto* c = std::get_if<Type::complex>( &v ) )
        return "(" + std::to_string( (double)c->real() ) + ", " + std::to_string( (double)c->imag() ) + ")";
    return "";
}

/**
 * @brief Encode the dt schedule into its `trigger,dt;trigger,dt` string form.
 * @param[in] sched [const std::vector<std::pair<Type::real, Type::real>>&] Pairs of trigger time and timestep.
 * @return [std::string] The `trigger,dt;trigger,dt` string.
 */
inline std::string encodeDtSchedule( const std::vector<std::pair<Type::real, Type::real>>& sched ) {
    std::ostringstream oss;
    for ( size_t i = 0; i < sched.size(); ++i ) {
        if ( i ) oss << ';';
        oss << (double)sched[i].first << ',' << (double)sched[i].second;
    }
    return oss.str();
}

/**
 * @brief Decode the `trigger,dt;trigger,dt` string form into the dt schedule.
 * @param[in] s [const std::string&] The `trigger,dt;trigger,dt` string.
 * @return [std::vector<std::pair<Type::real, Type::real>>] Pairs of trigger time and timestep; malformed entries are skipped.
 */
inline std::vector<std::pair<Type::real, Type::real>> decodeDtSchedule( const std::string& s ) {
    std::vector<std::pair<Type::real, Type::real>> out;
    std::istringstream iss( s );
    std::string entry;
    while ( std::getline( iss, entry, ';' ) ) {
        const auto comma = entry.find( ',' );
        if ( comma == std::string::npos ) continue;
        out.emplace_back( (Type::real)std::strtod( entry.substr( 0, comma ).c_str(), nullptr ),
                          (Type::real)std::strtod( entry.substr( comma + 1 ).c_str(), nullptr ) );
    }
    return out;
}

/**
 * @brief Sorts a dt schedule by (trigger, dt) so equal triggers keep a fixed order.
 * Single definition shared by the CLI parser and the GUI schedule editor, so a
 * round trip through either cannot reorder a schedule the other produced.
 * @param[in,out] v [std::vector<std::pair<Type::real, Type::real>>&] Schedule of (trigger, dt) pairs, sorted in place.
 */
inline void sortDtSchedule( std::vector<std::pair<Type::real, Type::real>>& v ) {
    std::sort( v.begin(), v.end(), []( const auto& a, const auto& b ) {
        return a.first != b.first ? a.first < b.first : a.second < b.second;
    } );
}

/**
 * @brief Split a comma-separated string, dropping empty tokens.
 * @param[in] s [const std::string&] Comma-separated text.
 * @return [std::vector<std::string>] The non-empty tokens.
 */
inline std::vector<std::string> splitComma( const std::string& s ) {
    std::vector<std::string> out;
    std::string token;
    std::istringstream iss( s );
    while ( std::getline( iss, token, ',' ) )
        if ( !token.empty() ) out.push_back( token );
    return out;
}

/**
 * @brief Join strings with commas.
 * @param[in] v [const std::vector<std::string>&] Tokens to join.
 * @return [std::string] The tokens separated by commas.
 */
inline std::string joinComma( const std::vector<std::string>& v ) {
    std::ostringstream oss;
    for ( size_t i = 0; i < v.size(); ++i ) {
        if ( i ) oss << ',';
        oss << v[i];
    }
    return oss.str();
}

/**
 * @brief One registry row: how a parameter is named, typed, edited, validated and documented.
 * @note A descriptor with a `get` but no `set` prints a live default and is documented, but
 * applyParametersFromArgv does not parse it.
 */
struct ParameterDescriptor {
    const char* cli_key = nullptr;        ///< Canonical CLI key, e.g. "--time".
    const char* display_name = nullptr;   ///< Human-readable label.
    const char* tooltip = nullptr;        ///< Optional hover tooltip (nullptr = none).
    ParamCategory category = ParamCategory::Misc; ///< GUI editor section (categoryTitle).
    ParamType type = ParamType::Real;     ///< Value kind.
    bool runtime_updatable = false;       ///< Can change during a running simulation?

    std::function<ParamValue( SystemParameters& )> get; ///< Single access path for the live value; never bypass it by writing the member.
    std::function<void( SystemParameters&, const ParamValue& )> set; ///< Single write path for the live value; absent for documentation-only entries.

    bool requires_restart = false; ///< Editable but never applied live; the GUI shows a "requires restart" prompt.

    bool structural = false; ///< Fixed at startup: changing it needs a relaunch because it changes the allocation shape or the flags the kernels are generated against. @note Distinct from `runtime_updatable == false`, which is also true for the documentation-only entries that are not structural at all.

    bool launch_directive = false; ///< Describes how to start the process, not what to simulate. @note Never shown in the parameter table and never emitted by toRunstring(), so a relaunch is unaffected by how the current process was started. It still needs a setter because the CLI parser writes it.

    bool system_scoped = false; ///< Declared by the active system document, set through `--system <name> <param> <value>` rather than a top-level flag. @note applyParametersFromArgv skips it, but it keeps a get/set so the GUI and timeline replay can edit it.

    bool is_flag = false;       ///< CLI arg carries no value (e.g. -adaptive).
    bool multi_value = false;   ///< CLI arg consumes several tokens (--output, --timeline, ...) — skipped by config load.
    bool gpu_only = false;      ///< Only meaningful in GPU builds (block_size, cuda_device).
    bool cpu_only = false;      ///< Only meaningful in CPU builds (omp_max_threads).

    std::optional<Type::real> min; ///< Optional validation bounds; a value outside [min, max] is invalid.
    std::optional<Type::real> max; ///< Upper validation bound; see `min`.

    Type::real step = 0; ///< Drag sensitivity: the value change per pixel of mouse travel on a numeric field. @note Zero means "auto": the drag speed follows the declared range, or the live value's order of magnitude when the range is open.
    const char* choices = nullptr; ///< "v1 v2 ..." enum for Int/String editors (rendered as combo).

    const char* aliases = nullptr; ///< Space-separated alternative CLI keys.

    Type::real SystemParameters::KernelParameters::*kernel_member = nullptr; ///< Read-only annotation: the raw KernelParameters field a general key edits, captured by snapshots. @note Never set for system parameters, which snapshots capture from `system_values`, and never used for editing.

    bool cli_arg = true; ///< True when this parameter is reachable from the CLI and listed in `--help`. @note False for GUI-only composite keys whose real CLI form is a multi-value argument.

    bool use_toggle = false; ///< Render Bool params as an ON/OFF toggle switch instead of a checkbox.

    const char* arg_signature = nullptr; ///< The registry is the single source of truth for the CLI: it parses, drives the GUI editor, backs config load and timeline replay, and documents. @note An entry with no `set` documents without parsing, which covers the structural and keyword-block flags that dedicated code parses.

    const char* unit = nullptr; ///< Physical unit appended to the printed default value, e.g. "ps^-1".

    int unit_dim = -1; ///< Physical dimension for unit-aware parsing; -1 means none or dimensionless. @note When set, a CLI value may carry a unit suffix and is scaled into the system's base unit for this dimension. A system parameter with a compound declared `unit` instead parses against that whole expression.

    const char* details = nullptr; ///< Long description for --helpVerbose (newlines start a new row).

    const char* examples = nullptr; ///< Newline-separated example invocations.

    const char* sub_rows = nullptr; ///< Keyword table for flags that take a trailing keyword block (--benchmark, --harness, --jit debug): "keyword\tdescription" per line, rendered as indented sub-rows under the flag.

    const char* default_text = nullptr; ///< Default shown when there is no getter to read a live value from (e.g. --config, which has no value at all).

    std::function<std::string( SystemParameters& )> default_fn; ///< Live default for parameters whose value is composite and so cannot come from the single-value `get`, e.g. "--N 400 400". @note Preferred over default_text; `get` is used when neither is set. The useful middle case is an entry with `get` but no `set`: it prints a live default and is documented, yet applyParametersFromArgv skips it.
};

/**
 * @brief The `--help` section a descriptor belongs to.
 *
 * Explicit and cli_key-keyed because the GUI-facing ParamCategory is too coarse
 * for the help table (it lumps e.g. RNG and launch flags into one "Solver"
 * bucket). Anything not listed falls through to Runtime.
 * @param[in] d [const ParameterDescriptor&] Descriptor to classify.
 * @return [HelpSection] The section of `--help` that lists it.
 */
inline HelpSection helpSectionOf( const ParameterDescriptor& d ) {
    const std::string k = d.cli_key ? d.cli_key : "";
    if ( d.system_scoped || k == "--system" ) return HelpSection::System;
    if ( k == "--help" || k == "--helpVerbose" || k == "--markdown" ) return HelpSection::Help;
    if ( k == "--N" || k == "--L" || k == "--boundary" || k == "--zone" )
        return HelpSection::Grid;
    if ( k == "--time" || k == "--fft" || k == "--timeline" )
        return HelpSection::Time;
    if ( k == "--solver" || k == "--imagTimeEnabled" || k == "--imagTime" || k == "-bake" )
        return HelpSection::Solver;
    if ( k == "--threads" || k == "--gpu" || k == "--precision" || k == "--backend" ||
         k == "--list-devices" || k == "--capabilities-json" )
        return HelpSection::Hardware;
    if ( k == "--seed" || k == "--noise" || k == "--initRandom" )
        return HelpSection::Random;
    if ( k == "--envelope" ) return HelpSection::Envelope;
    if ( k == "-start" || k == "--screenshot" || k == "-norender" || k == "-headless" ||
         k == "--ui-scale" || k == "--theme" ) return HelpSection::Gui;
    if ( k == "--path" || k == "--name" || k == "--config" || k == "--output" || k == "--process" ||
         k.rfind( "--history", 0 ) == 0 )
        return HelpSection::Output;
    if ( k == "--trackPoint" || k == "--trackCut" || k == "--matrixStats" ||
         k == "--trackTopology" || k == "--trackMode" )
        return HelpSection::Analysis;
    if ( k == "--benchmark" || k == "--benchmark kernels" || k == "--harness" || k == "--runs" )
        return HelpSection::Benchmark;
    if ( k == "--project" ) return HelpSection::Project;
    return HelpSection::Runtime;
}

namespace ParameterRegistry {

/**
 * @brief The built-in, system-independent descriptors.
 * @return [const std::vector<ParameterDescriptor>&] The table, built once on first use and valid for the process lifetime.
 * @note System physics parameters are not here; they come from the active system document via
 * systemParameters(). Keyword-block and multi-token flags are documented here but parsed by
 * dedicated code, which `multi_value` and `cli_arg = false` keep out of the generic pass;
 * launch directives are consumed before the argv is parsed into a SystemParameters.
 */
const std::vector<ParameterDescriptor>& generalParameters();

/**
 * @brief One descriptor per declared, non-derived system parameter.
 * @param[in] doc [const System::SystemDocument&] The system document whose parameter declarations are described.
 * @return [std::vector<ParameterDescriptor>] The descriptors, in declaration order; their strings live for the process lifetime.
 * @note `get`/`set` route through the generic store on SystemParameters, the single store the
 * kernels resolve their scalars from, and a set re-evaluates the derived formulas.
 */
std::vector<ParameterDescriptor> systemParameters( const System::SystemDocument& doc );

/**
 * @brief The full registry: built-in general descriptors plus the active system's parameters.
 * @return [const std::vector<ParameterDescriptor>&] The combined table.
 * @note Rebuilt whenever the active document changes; a repeated call for the same system is a
 * no-op.
 */
const std::vector<ParameterDescriptor>& all();

/**
 * @brief Look up a descriptor by its canonical CLI key (first match).
 * @param[in] cli_key [const char*] Canonical key including dashes, e.g. "--N"; may be null.
 * @return [const ParameterDescriptor*] The descriptor, or nullptr when no key matches or @p cli_key is null.
 */
const ParameterDescriptor* findParameter( const char* cli_key );

/**
 * @brief Apply every registry parameter whose CLI key or alias is present in argv, through the
 * descriptor setters.
 * `--backend` is applied first because other setters validate against it and declaration order
 * would otherwise decide whether they see the requested backend. Matching uses the last
 * occurrence in argv, since an imported runstring is prepended as the base. A unit error is a
 * hard failure, while an unparseable plain value leaves the default in place.
 * @param[in,out] sys [SystemParameters&] Parameters receiving the values.
 * @param[in] argc [int] Argument count.
 * @param[in,out] argv [char**] Argument vector.
 * @param[in] include_restart_required [bool] true at startup, false for live config loads.
 * @throws std::runtime_error When a value with a physical unit cannot be parsed.
 * @return [int] The number of parameters applied.
 * @note Single-value args and flags are applied; multi-value args must be handled by the
 * caller.
 */
int applyParametersFromArgv( SystemParameters& sys, int argc, char** argv, bool include_restart_required );

}

}
