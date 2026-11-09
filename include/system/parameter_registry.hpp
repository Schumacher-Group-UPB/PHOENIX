#pragma once

/**
 * @file parameter_registry.hpp
 * @brief The single table of CLI flags and the parsing that consumes it.
 *
 * The registry is assembled at startup from two sources: the general
 * descriptors (`generalParameters()`) and the system descriptors synthesized
 * from the selected system document (`systemParameters(doc)`). It drives the CLI
 * parser, `--help` rendering, the GUI parameter editor, config loading and
 * timeline replay.
 */

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>
#include "system/param_value.hpp"
#include "system/system_parameters.hpp"
#include "system/units.hpp"
#include "system/definition/active_system.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "backend/backend.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace PHOENIX {

/**
 * @brief Section headings for `--help` and for the GUI's parameter editor.
 *
 * Order here is the order sections print in. Time/Physics/Solver/Output/Misc are
 * the original set and also group the GUI editor, so an entry that has a getter
 * must NOT be moved between them — that would silently rearrange the GUI. The
 * rest exist for the documentation-only entries.
 *
 * `System` is the section for parameters declared by the active system document;
 * its rows are rendered under "System: <name>".
 */
enum class ParamCategory { Files, Time, Numerics, Physics, Solver, Output, Envelope, Modes, Misc, System };
/** @brief The CLI/editor value kind of a parameter. */
enum class ParamType { Real, Int, Bool, String };

/** @brief Human-readable category section header. */
inline const char* categoryTitle( ParamCategory c ) {
    switch ( c ) {
        // The original five keep their exact titles: the GUI's parameter editor
        // renders these same headings, so changing them changes the GUI.
        case ParamCategory::Time:      return "Time Control";
        case ParamCategory::Physics:   return "Physics";
        case ParamCategory::Solver:    return "Solver";
        case ParamCategory::Output:    return "Output";
        case ParamCategory::Misc:      return "Misc";
        // Added for the documentation-only entries; no GUI-editable parameter
        // lives in these, so they appear in --help only.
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
 *
 * Deliberately separate from ParamCategory: the GUI parameter editor groups its
 * widgets by ParamCategory (and categoryTitle), so --help can be regrouped
 * without disturbing the GUI. `helpSection*` below are the single source of
 * truth for the --help table's sections and their order.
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
    Project,   ///< .phoenix project persistence.
};

/** @brief Human-readable help-section header. */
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
        case HelpSection::Project:   return "Projects";
    }
    return "Other";
}

/** @brief Short, dash-free section keyword accepted by `--help <topic>`. */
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
        case HelpSection::Project:   return "project";
    }
    return "other";
}

/** @brief Help sections in print order. */
inline const std::vector<HelpSection>& helpSectionOrder() {
    static const std::vector<HelpSection> order = {
        HelpSection::Help,    HelpSection::System,   HelpSection::Grid,     HelpSection::Time,
        HelpSection::Solver,  HelpSection::Hardware, HelpSection::Random,   HelpSection::Envelope,
        HelpSection::Output,  HelpSection::Analysis, HelpSection::Benchmark, HelpSection::Runtime,
        HelpSection::Project,
    };
    return order;
}

/** @brief Human-readable type label (used in --help output). */
inline const char* paramTypeName( ParamType t ) {
    switch ( t ) {
        case ParamType::Real:   return "<real>";
        case ParamType::Int:    return "<int>";
        case ParamType::Bool:   return "<flag>";
        case ParamType::String: return "<string>";
    }
    return "";
}

/** @brief Deserialize a CLI/timeline value string into a typed ParamValue. */
inline ParamValue parseParamValue( ParamType type, const std::string& s ) {
    switch ( type ) {
        case ParamType::Real:   return ParamValue{ (Type::real)std::strtod( s.c_str(), nullptr ) };
        case ParamType::Int:    return ParamValue{ (int)std::strtol( s.c_str(), nullptr, 10 ) };
        case ParamType::Bool: {
            std::string t = s;
            for ( auto& c : t ) c = (char)std::tolower( (unsigned char)c );
            if ( t == "true" || t == "1" || t == "yes" || t == "on" )  return ParamValue{ true };
            if ( t == "false" || t == "0" || t == "no" || t == "off" ) return ParamValue{ false };
            return ParamValue{ std::strtol( s.c_str(), nullptr, 10 ) != 0 };
        }
        case ParamType::String: return ParamValue{ s };
    }
    return ParamValue{ std::string{} };
}

/** @brief Serialize a ParamValue into a stable string (timeline events, config export). */
inline std::string paramValueToString( const ParamValue& v ) {
    if ( const auto* r = std::get_if<Type::real>( &v ) )    return std::to_string( (double)*r );
    if ( const auto* i = std::get_if<int>( &v ) )           return std::to_string( *i );
    if ( const auto* b = std::get_if<bool>( &v ) )          return *b ? "true" : "false";
    if ( const auto* s = std::get_if<std::string>( &v ) )   return *s;
    // Derived-only (never a descriptor value); display form.
    if ( const auto* c = std::get_if<Type::complex>( &v ) )
        return "(" + std::to_string( (double)c->real() ) + ", " + std::to_string( (double)c->imag() ) + ")";
    return "";
}

/** @brief Encode the dt schedule into its `trigger,dt;trigger,dt` string form. */
inline std::string encodeDtSchedule( const std::vector<std::pair<Type::real, Type::real>>& sched ) {
    std::ostringstream oss;
    for ( size_t i = 0; i < sched.size(); ++i ) {
        if ( i ) oss << ';';
        oss << (double)sched[i].first << ',' << (double)sched[i].second;
    }
    return oss.str();
}

/** @brief Decode the `trigger,dt;trigger,dt` string form into the dt schedule. */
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

/** @brief Split a comma-separated string, dropping empty tokens. */
inline std::vector<std::string> splitComma( const std::string& s ) {
    std::vector<std::string> out;
    std::string token;
    std::istringstream iss( s );
    while ( std::getline( iss, token, ',' ) )
        if ( !token.empty() ) out.push_back( token );
    return out;
}

/** @brief Join strings with commas. */
inline std::string joinComma( const std::vector<std::string>& v ) {
    std::ostringstream oss;
    for ( size_t i = 0; i < v.size(); ++i ) {
        if ( i ) oss << ',';
        oss << v[i];
    }
    return oss.str();
}

/**
 * @brief One registry row: how a parameter is named, typed, edited, validated
 *        and documented.
 *
 * A descriptor with no `set` documents without parsing; a descriptor with a
 * `get` but no `set` prints a live default and is documented but is not parsed
 * by applyParametersFromArgv.
 */
struct ParameterDescriptor {
    const char* cli_key = nullptr;        ///< Canonical CLI key, e.g. "--tmax".
    const char* display_name = nullptr;   ///< Human-readable label.
    const char* tooltip = nullptr;        ///< Optional hover tooltip (nullptr = none).
    ParamCategory category = ParamCategory::Misc; ///< GUI editor section (categoryTitle).
    ParamType type = ParamType::Real;     ///< Value kind.
    bool runtime_updatable = false;       ///< Can change during a running simulation?

    /**
     * @brief Single access path for live value: typed getter/setter on SystemParameters.
     * NEVER bypass these (member-pointer writes would duplicate the apply logic).
     */
    std::function<ParamValue( SystemParameters& )> get;
    std::function<void( SystemParameters&, const ParamValue& )> set;

    /**
     * @brief Restart-required parameters are still editable but never applied live; the
     * GUI shows a "requires restart" prompt instead (e.g. solver, cuda_device).
     */
    bool requires_restart = false;

    /** Fixed at startup: changing it requires a relaunch, because it changes the
     *  allocation shape (grid, subgrids, which matrices exist) or the feature
     *  flags the kernels are code-generated against. Deliberately a separate flag
     *  from `runtime_updatable == false`, which is also true for the ~30
     *  documentation-only entries (envelopes, --benchmark, --harness)
     *  that are not structural at all. */
    bool structural = false;

    /** Describes how to START the process, not what simulation to run: it is a
     *  launch directive rather than configuration. Never shown in the parameter
     *  table (in either edit context) and never emitted by toRunstring(), so a
     *  relaunch is unaffected by how the current process happened to be started.
     *  Such entries still need a setter, because the CLI parser writes them. */
    bool launch_directive = false;

    /** Declared by the active system document. Its value is set through the
     *  `--system <name> <param> <value>` grammar, never as a top-level `--flag`,
     *  so applyParametersFromArgv skips it. It still has a get/set (the generic
     *  store) so the GUI and timeline replay edit it. */
    bool system_scoped = false;

    bool is_flag = false;       ///< CLI arg carries no value (e.g. -adaptive).
    bool multi_value = false;   ///< CLI arg consumes several tokens (rkvdt, historyMatrix, ...) — skipped by config load.
    bool gpu_only = false;      ///< Only meaningful in GPU builds (block_size, cuda_device).
    bool cpu_only = false;      ///< Only meaningful in CPU builds (omp_max_threads).

    /**
     * @brief Optional validation metadata. A value is invalid when it falls outside
     * [min, max].
     */
    std::optional<Type::real> min;
    std::optional<Type::real> max;

    /**
     * @brief Per-parameter drag sensitivity: the value change per pixel of mouse
     *        travel when a numeric field is dragged (see dragOrEditDouble). Zero
     *        means "auto": the widget derives a speed from the declared range, or
     *        from the live value's order of magnitude when the range is open.
     *        System parameters get a default derived from their declared range in
     *        systemParameters(); anything can override it here.
     */
    Type::real step = 0;
    const char* choices = nullptr; ///< "v1 v2 ..." enum for Int/String editors (rendered as combo).

    const char* aliases = nullptr; ///< Space-separated alternative CLI keys.

    /**
     * @brief Read-only annotation: the raw real KernelParameters field a GENERAL key
     * edits (e.g. `--tstep` -> dt), captured by snapshots (snapshot-preview table,
     * snapshot JSON). Never set for system parameters, which snapshots capture from
     * `system_values`. Never used for editing — live edits go through get/set.
     */
    Type::real SystemParameters::KernelParameters::*kernel_member = nullptr;

    /**
     * @brief True when this parameter is reachable from the CLI (listed in --help).
     * False for GUI-only composite keys whose real CLI form is a multi-value
     * arg (e.g. history-matrix sub-fields are set via --historyMatrix).
     */
    bool cli_arg = true;

    bool use_toggle = false; ///< Render Bool params as an ON/OFF toggle switch instead of a checkbox.

    /**
     * @brief Documentation (--help / --helpVerbose / --markdown).
     * The registry is the single source of truth for the CLI: it parses
     * (applyParametersFromArgv), drives the GUI editor, backs config load and
     * timeline replay, and documents. Adding a flag means adding one entry here
     * and nowhere else.
     *
     * An entry with no `set` documents without parsing — the structural and
     * keyword-block flags (--N, --benchmark, the envelopes) are parsed by
     * dedicated code in system_initialization.cpp but still belong in --help.
     */
    const char* arg_signature = nullptr; ///< CLI input shape shown in the "Inputs" column.

    const char* unit = nullptr; ///< Physical unit appended to the printed default value, e.g. "ps^-1".

    /**
     * @brief Physical dimension for unit-aware parsing (-1 = none/dimensionless).
     *
     * When >= 0 the CLI value may carry a unit suffix and is scaled into the
     * active system's base unit for this dimension (`PHOENIX::Units::Dim`).
     * Used by applyParametersFromArgv and the GUI editor. A parameter with a
     * compound declared `unit` (a system parameter) instead parses against that
     * whole unit expression.
     */
    int unit_dim = -1;

    const char* details = nullptr; ///< Long description for --helpVerbose (newlines start a new row).

    const char* examples = nullptr; ///< Newline-separated example invocations.

    /**
     * @brief Keyword table for flags that take a trailing keyword block (--benchmark,
     * --harness, --jit debug): "keyword\tdescription" per line, rendered as indented
     * sub-rows under the flag.
     */
    const char* sub_rows = nullptr;

    /**
     * @brief Default shown when there is no getter to read a live value from (e.g.
     * --config, which has no value at all).
     */
    const char* default_text = nullptr;

    /**
     * @brief Live default for parameters whose value is composite and so cannot come
     * from the single-value `get` — "--N 400 400", "--boundary zero zero".
     * Preferred over default_text; `get` is used when neither is set.
     *
     * Note the useful middle case: an entry with `get` but no `set` prints a live
     * default and is documented, yet is NOT parsed by applyParametersFromArgv
     * (which requires `set`). Use it for a key with dedicated parsing in
     * system_initialization.cpp.
     */
    std::function<std::string( SystemParameters& )> default_fn;
};

/**
 * @brief The `--help` section a descriptor belongs to.
 *
 * Explicit and cli_key-keyed because the GUI-facing ParamCategory is too coarse
 * for the help table (it lumps e.g. RNG and launch flags into one "Solver"
 * bucket). Anything not listed falls through to Runtime.
 */
inline HelpSection helpSectionOf( const ParameterDescriptor& d ) {
    const std::string k = d.cli_key ? d.cli_key : "";
    if ( d.system_scoped || k == "--system" ) return HelpSection::System;
    if ( k == "--help" || k == "--helpVerbose" || k == "--markdown" ) return HelpSection::Help;
    if ( k == "--N" || k == "--L" || k == "--boundary" )
        return HelpSection::Grid;
    if ( k == "--tstep" || k == "--tmax" || k == "--fft" || k == "--fftCadence" || k == "--fftCadenceUnit" ||
         k == "--rkvdt" || k == "--tol" || k == "--dt-adaptive" || k == "--timeline" || k == "--timeline-offset" )
        return HelpSection::Time;
    if ( k == "--solver" || k == "--imagTimeEnabled" || k == "--imagTime" || k == "-bake" )
        return HelpSection::Solver;
    if ( k == "--threads" || k == "--gpu" || k == "--precision" || k == "--backend" ||
         k == "--list-devices" || k == "--capabilities-json" )
        return HelpSection::Hardware;
    if ( k == "--seed" || k == "--rngEngine" || k == "--noise" || k == "--noiseType" ||
         k == "--noiseCorrLength" || k == "--initRandom" )
        return HelpSection::Random;
    if ( k == "--[observables]" ) return HelpSection::System;
    if ( k == "--envelope" || k.rfind( "--[", 0 ) == 0 ) return HelpSection::Envelope;
    if ( k == "--path" || k == "--config" || k == "--fileoutPrecision" || k == "--outputFileType" ||
         k == "-norender" || k == "-headless" || k == "--output" ||
         k == "--outputCadence" || k == "--outputCadenceUnit" ||
         k == "--historyMatrix" || k.rfind( "--history", 0 ) == 0 )
        return HelpSection::Output;
    if ( k == "--trackPoint" || k == "--trackCut" || k == "--matrixStats" ||
         k == "--trackTopology" || k == "--trackMode" )
        return HelpSection::Analysis;
    if ( k == "--benchmark" || k == "--benchmark kernels" || k == "--harness" || k == "--runs" )
        return HelpSection::Benchmark;
    if ( k == "--project" ) return HelpSection::Project;
    return HelpSection::Runtime;
}

// Convenience accessor factories so the table below stays compact. The
// lambdas capture the member pointer and route through the typed ParamValue.
namespace detail {
using K = SystemParameters::KernelParameters;

/** @brief Getter/setter factories over a real KernelParameters field. */
inline auto getK( Type::real K::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.p.*m }; }; }
inline auto setK( Type::real K::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.p.*m = std::get<Type::real>( v ); }; }
/** @brief Getter/setter factories over a real SystemParameters field. */
inline auto getS( Type::real SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setS( Type::real SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<Type::real>( v ); }; }
/** @brief Getter/setter factories over an unsigned SystemParameters field. */
inline auto getU( Type::uint32 SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ (int)( s.*m ) }; }; }
inline auto setU( Type::uint32 SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = (Type::uint32)std::get<int>( v ); }; }
/** @brief Getter/setter factories over an int SystemParameters field. */
inline auto getI( int SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setI( int SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<int>( v ); }; }
/** @brief Getter/setter factories over a bool SystemParameters field. */
inline auto getB( bool SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setB( bool SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<bool>( v ); }; }
/** @brief Getter/setter factories over a string SystemParameters field. */
inline auto getSt( std::string SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setSt( std::string SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<std::string>( v ); }; }
} // namespace detail

namespace ParameterRegistry {

/**
 * @brief The built-in, system-independent descriptors.
 *
 * Files/paths, time control, numerics (grid), solver, output,
 * envelope grammar and the benchmarking/mode keyword blocks. System physics
 * parameters are NOT here — they come from the active system document via
 * systemParameters().
 */
inline const std::vector<ParameterDescriptor>& generalParameters() {
    using K = SystemParameters::KernelParameters;
    using S = SystemParameters;
    using namespace detail;

    static const std::vector<ParameterDescriptor> registry = {
        // Help & Usage (handled by the SystemParameters constructor before normal
        // parsing; documented here so --help explains itself).
        { .cli_key = "--help",
          .display_name = "Show help",
          .tooltip = "Print this command-line reference; optional topics filter it",
          .category = ParamCategory::Misc,
          .type = ParamType::Bool,
          .is_flag = true,
          .arg_signature = "[<topic> ...]",
          .details = "Prints the command-line reference and exits. One or more optional topics filter the output: a topic may name a section (solver, output, envelope), a flag/alias by name without leading dashes (tmax, jit), or the active system (gpscalar) to print the System section. Matching is case-insensitive and accepts globs (* and ?). A section topic prints that whole section; a flag topic prints just the matching options. With no topic every section prints.",
          .examples = "--help\n--help solver\n--help time output\n--help envelope noise\n--help tmax\n--help gpscalar (the System section of the active system)" },

        { .cli_key = "--helpVerbose",
          .display_name = "Show detailed help",
          .tooltip = "Like --help, but with long descriptions and examples",
          .category = ParamCategory::Misc,
          .type = ParamType::Bool,
          .is_flag = true,
          .aliases = "hv",
          .arg_signature = "[<topic> ...]",
          .details = "Like --help, but prints each option's full description, keyword table and examples instead of the one-line summary. Accepts the same optional topics.",
          .examples = "--helpVerbose\n--helpVerbose benchmark" },

        { .cli_key = "--markdown",
          .display_name = "Markdown help",
          .tooltip = "Render the reference as a Markdown table (for documentation)",
          .category = ParamCategory::Misc,
          .type = ParamType::Bool,
          .is_flag = true,
          .aliases = "mk",
          .arg_signature = "no arguments",
          .details = "With --help/--helpVerbose, emits the reference as a Markdown table instead of the aligned console layout. Topics filter it the same way.",
          .examples = "--help --markdown > reference.md" },

        // System selection
        // The declaration + the inline values are parsed by
        // SystemParameters::resolveActiveSystem / applySystemParameterValues
        // before the generic pass, so this entry documents without setting.
        { .cli_key = "--system",
          .display_name = "System definition",
          .tooltip = "Select the system definition and set its parameters inline",
          .category = ParamCategory::System,
          .type = ParamType::String,
          .arg_signature = "<name/path> [<param> <value> ...]",
          .details = "Selects the system definition: a built-in name (gpscalar, gptetm) or a path to a .system file. The declared parameters may be set inline as <param> <value> pairs directly after the name, up to the next dash-prefixed flag. Use --help to list the selected system's parameters.\nA system document also declares its matrices, guards, envelopes and observables. Two consequences that are easy to trip over: a storage matrix guarded by a `& only_when`/`& init` condition (e.g. the reservoir n in gpscalar) is only ALLOCATED while its guard holds (a non-empty pump), so its file simply does not exist otherwise; and a real-valued matrix may be stored as complex, in which case a reader must plot np.real(n). `-- Observables --` entries are the only supported way to get a system-specific time series (name, reducer, expression, key scalar/analysis, every n); there is no generic energy tracker.",
          .examples = "--system gpscalar gamma_c 1.5 gamma_r 0.25\n--system ./my.system\n--system gptetm",
          .default_fn = []( S& s ) { return s.system_name; } },

        // Files & Paths (documentation-only: parsed by FileHandler)
        { .cli_key = "--path",
          .display_name = "Working folder",
          .tooltip = "Working folder for generated data",
          .category = ParamCategory::Files,
          .type = ParamType::String,
          .get = []( S& s ) { return ParamValue{ s.filehandler.outputPath }; },
          .aliases = "workspace outputPath",
          .arg_signature = "<string>",
          .details = "Target working folder for PHOENIX generated data. If this folder does not yet exist, PHOENIX will try to create it.",
          .examples = "--path 'path/to/folder'",
          .default_text = "data" },

        { .cli_key = "--config",
          .display_name = "Config file",
          .tooltip = "Loads commandline arguments from a file",
          .category = ParamCategory::Files,
          .type = ParamType::String,
          .arg_signature = "<string>",
          .details = "Loads commandline arguments from a configuration file. Multiple configurations can be superimposed by passing --config more than once; later files can overwrite earlier parameters.",
          .examples = "--config 'path/to/config.txt'\n--config 'path/to/basic_config.txt' --config 'path/to/specific_superimposed_config.txt'" },

        { .cli_key = "--fileoutPrecision",
          .display_name = "Text output precision",
          .tooltip = "Significant digits in .txt output; -1 = full precision",
          .category = ParamCategory::Files,
          .type = ParamType::Int,
          .get = []( S& s ) { return ParamValue{ s.filehandler.fileout_precision }; },
          .aliases = "fileout-precision",
          .cli_arg = false,
          .arg_signature = "<int>",
          .details = "Deprecated alias for `--output precision <n>`. Number of significant digits used when writing text (.txt) output files; -1 is full precision.",
          .examples = "--output precision 6\n--output precision -1",
          .default_text = "-1" },

        { .cli_key = "--outputFileType",
          .display_name = "Output file type",
          .tooltip = "Output format: ash (phoenix), npy (numpy) or txt (text)",
          .category = ParamCategory::Files,
          .type = ParamType::String,
          .get = []( S& s ) { return ParamValue{ s.filehandler.outputFiletype }; },
          .aliases = "of",
          .cli_arg = false,
          .arg_signature = "<string>",
          .details = "Deprecated alias for `--output type <fmt>`. 'phoenix'/'ash', 'numpy'/'npy' and 'text'/'txt' are accepted; MATLAB is not supported.",
          .examples = "--output type txt\n--output type npy",
          .default_text = "txt" },

        { .cli_key = "-norender",
          .display_name = "Disable live rendering",
          .tooltip = "Disables all live graphical output",
          .category = ParamCategory::Files,
          .type = ParamType::Bool,
          .aliases = "nosfml",
          .arg_signature = "no arguments",
          .details = "Disables all live graphical output. The solver runs headless; file output is unaffected.",
          .examples = "-norender" },

        { .cli_key = "-headless",
          .display_name = "Headless run",
          .tooltip = "No window + linear 10% console progress (implies -norender and --cli less)",
          .category = ParamCategory::Files,
          .type = ParamType::Bool,
          .arg_signature = "no arguments",
          .details = "Convenience for the common headless/HPC invocation: implies -norender/-nosfml and --cli less (linear milestone progress instead of the live status block). An explicit --cli progress/loglevel keyword still wins. File output is unaffected.",
          .examples = "-headless\n-headless --cli progress json (milestone JSON records instead of text)" },

        // Time Control
        { .cli_key = "--time",
          .display_name = "Simulation time",
          .tooltip = "End time, fixed step and optional piecewise timestep schedule",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .runtime_updatable = false,
          .multi_value = true,
          .arg_signature = "<END> [end|stop <END>] [step <DT>] [at <T> step <DT>]...",
          .unit_dim = (int)Units::Dim::Time,
          .details = "Sets the simulation end time and, optionally, the timestep schedule in one block. END is positional (the first bare value) or `end <END>`/`stop <END>`; END is the absolute stop time. `step <DT>` pins the fixed timestep (same effect as the old --tstep). `at <T> step <DT>` is repeatable and is the new home of --dt-adaptive: at simulation time T the step becomes DT. Units are accepted on every time value (fs/ps/ns/us/ms/s). END may be omitted when at least one other clause is present, so `--time step 0.01` is the replacement for `--tstep 0.01`. Multiple --time blocks: the last END/step wins; `at` entries accumulate. There is no start-time clause: PHOENIX always begins at t = 0. `--solver <scheme> adaptive` overrides the step per step; `step` then only seeds the first step. The old --tmax/--tstep/--dt-adaptive spellings remain accepted as deprecated aliases and are still used by the GUI/timeline internally.",
          .examples = "--time 1000\n--time 1ns\n--time 1000 step 0.01\n--time at 5ps step 0.005ps at 12ps step 0.02ps\n--time end 2ns step 1fs",
          .default_fn = []( S& s ) {
              std::string v = "--time " + PHOENIX::CLIO::to_str( s.t_max );
              if ( !s.do_overwrite_dt ) v += " step " + PHOENIX::CLIO::to_str( s.p.dt );
              for ( const auto& [t, dt] : s.dt_schedule )
                  v += " at " + PHOENIX::CLIO::to_str( t ) + " step " + PHOENIX::CLIO::to_str( dt );
              return v;
          } },

        { .cli_key = "--tstep",
          .display_name = "\xCE\x94t",
          .tooltip = "Fixed timestep [ps] (deprecated: use --time ... step)",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getK( &K::dt ),
          .set = setK( &K::dt ),
          .min = Type::real( 0 ),
          .aliases = "dt",
          .kernel_member = &K::dt,
          .cli_arg = false,
          .arg_signature = "<double>",
          .unit = "ps",
          .unit_dim = (int)Units::Dim::Time,
          .details = "Deprecated alias for `--time ... step <DT>`. The GUI still edits this field; new runstrings emit --time.",
          .examples = "--time 1000 step 0.1" },

        { .cli_key = "--tmax",
          .display_name = "t_max",
          .tooltip = "Maximum simulation time [ps] (deprecated: use --time)",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::t_max ),
          .set = setS( &S::t_max ),
          .min = Type::real( 0 ),
          .aliases = "tend",
          .cli_arg = false,
          .arg_signature = "<double>",
          .unit = "ps",
          .unit_dim = (int)Units::Dim::Time,
          .details = "Deprecated alias for `--time <END>`. The GUI/timeline still use this key; new runstrings emit --time.",
          .examples = "--time 1000" },

        { .cli_key = "--timeline",
          .display_name = "Change timeline",
          .tooltip = "Replay a recorded parameter-change timeline (JSON) during the run",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .runtime_updatable = false,
          .get = getSt( &S::timeline_filepath ),
          .set = setSt( &S::timeline_filepath ),
          .multi_value = true,
          .arg_signature = "<file.json> [offset <OFFSET>]",
          .details = "Loads a recorded change timeline: a JSON list of timed events (parameter edits, envelope changes, stop/pause markers) written by the GUI or `timeline_recorder`. Events fire when the simulation clock reaches `event_time + offset`; the same mechanism replays a GUI session headlessly. The optional `offset` is a time quantity (ps base; fs/ps/ns/us/ms/s accepted) and is added to every event time, useful for aligning a recording made from t = 0 with a run that starts later. Negative offsets fire events earlier; events before t = 0 are skipped. A project imported with `--project import` carries its embedded timeline automatically; an explicit --timeline wins.",
          .examples = "--timeline run.timeline.json\n--timeline run.timeline.json offset 50\n--timeline run.timeline.json offset -5" },

        { .cli_key = "--timeline-offset",
          .display_name = "Timeline offset [ps]",
          .tooltip = "Shift every --timeline event by this simulation time",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.timeline.time_offset }; },
          .set = []( S& s, const ParamValue& v ) { s.timeline.time_offset = std::get<Type::real>( v ); },
          .cli_arg = false,
          .arg_signature = "<double>",
          .unit = "ps",
          .unit_dim = (int)Units::Dim::Time,
          .details = "Deprecated alias for `--timeline <FILE> offset <OFFSET>`. The offset is added to every event time: an event recorded at 10 ps fires at 60 ps with offset 50. Negative values fire events earlier; events that would land before t = 0 are skipped.",
          .examples = "--timeline run.json offset 50\n--timeline run.json offset -5" },

        { .cli_key = "--fft",
          .display_name = "FFT filter",
          .tooltip = "Schedule the FFT mask filter: --fft [every <X[unit]>] [once]",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .arg_signature = "[every <X[unit]>] [once]",
          .details = "Applies the FFT mask filter (and treats the FFT scratch as scheduled output) at the given cadence. The magnitude and unit are one token; time units (fs/ps/ns/us/ms/s) mean SIMULATION time (e.g. `10ps`, `0.1ns`, `1s`), `walltime` selects wall-clock (`every 0.5walltime`), and `it` is iterations. `exactly` is accepted for simulation-time cadences. Bare `--fft` enables it every iteration.\nThe mask is a RATE, not a one-off: it is multiplied into the spectrum once per due step, so after N applications the surviving amplitude is mask^N. `--fft every 5 it` over a long run therefore attenuates far more than one pass per 5 iterations suggests. Add `once` to apply it a single time and then disable the schedule. Off by default: a configured `& fft mask <matrix>` filter does nothing unless --fft is given.",
          .examples = "--fft\n--fft every 10it\n--fft every 0.5ps\n--fft every 0.1ns\n--fft every 10it once (apply the mask once, then stop)",
          .sub_rows = "every <X[unit]>	Apply the FFT filter every X units\nonce	Apply at the first due step only, then disable the filter\nit	Iterations (default)\nfs/ps/ns/us/ms/s	Simulation time (scaled to ps)\nwalltime	Wall-clock time (magnitude in seconds)",
          .default_fn = []( S& s ) { return s.fftScheduled() ? formatCadence( s.fft_cadence ) : std::string( "off" ); } },

        { .cli_key = "--fftCadence",
          .display_name = "FFT cadence",
          .tooltip = "Magnitude of the --fft cadence (also toggles the filter on)",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.fft_cadence.value }; },
          .set = []( S& s, const ParamValue& v ) { s.fft_cadence.value = std::get<Type::real>( v ); s.fft_cadence.enabled = true; },
          .min = Type::real( 0 ),
          .cli_arg = false,
          .arg_signature = "<X>" },

        { .cli_key = "--fftCadenceUnit",
          .display_name = "FFT cadence unit",
          .tooltip = "Unit of the --fft cadence",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ std::string( cadenceUnitName( s.fft_cadence.unit ) ) }; },
          .set = []( S& s, const ParamValue& v ) { CadenceUnit u; if ( parseCadenceUnit( std::get<std::string>( v ), u ) ) s.fft_cadence.unit = u; },
          .choices = "it ps walltime",
          .cli_arg = false,
          .arg_signature = "<it|ps|walltime>" },

        { .cli_key = "--rkvdt",
          .display_name = "Adaptive \xCE\x94t range",
          .tooltip = "Minimum and maximum timestep for the adaptive schemes (set with --solver adaptive min/max)",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::dt_min ),
          .set = setS( &S::dt_min ),
          .multi_value = true,
          .min = Type::real( 0 ),
          .cli_arg = false,
          .arg_signature = "<double> <double>",
          .details = "GUI/timeline representation of the adaptive timestep floor and ceiling. The command-line spelling is now grouped: `--solver <scheme> adaptive min <dt> max <dt>`.",
          .examples = "--solver DP45 adaptive min 0.01 max 1.0",
          .default_fn = []( S& s ) { return std::to_string( s.dt_min ) + " : " + std::to_string( s.dt_max ); } },

        { .cli_key = "--tol",
          .display_name = "Tolerance",
          .tooltip = "Adaptive timestepping tolerance (set with --solver adaptive tol <T>; default 1e-4)",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::tolerance ),
          .set = setS( &S::tolerance ),
          .min = Type::real( 1e-12 ),
          .cli_arg = false,
          .arg_signature = "<double>",
          .details = "GUI/timeline representation of the adaptive error tolerance, used both to propose the next dt and to accept or reject the step. The command-line spelling is now grouped: `--solver <scheme> adaptive tol <T>`. The default is 1e-4: loose values are cheap but can end a run in a completely different state while still looking healthy. The value actually in force is printed at startup.",
          .examples = "--solver DP45 adaptive tol 1e-4 (the default)\n--solver DP45 adaptive tol 1e-6 (converged reference run; several times slower)", },

        { .cli_key = "--dt-adaptive",
          .display_name = "\xCE\x94t schedule",
          .tooltip = "Deprecated: use `--time at <T> step <DT>`",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ encodeDtSchedule( s.dt_schedule ) }; },
          .set = []( S& s, const ParamValue& v ) { s.dt_schedule = decodeDtSchedule( std::get<std::string>( v ) ); },
          .multi_value = true,
          .cli_arg = false,
          .arg_signature = "<trigger> <dt> [<trigger> <dt> ...]",
          .details = "Deprecated alias for `--time at <T> step <DT>` (repeat the `at ... step ...` pair). The GUI edits the same schedule as a `trigger,dt;trigger,dt` string; the CLI pair form is converted to it at parse time.",
          .examples = "--time at 5ps step 0.005ps at 12ps step 0.02ps",
          .default_fn = []( S& s ) { return encodeDtSchedule( s.dt_schedule ); } },

        // Land exactly on each ps output boundary (the `exactly` keyword of
        // `--output every <X> ps exactly`). GUI-only synthetic key: the real CLI
        // form is the keyword on the --output line, so cli_arg=false keeps this
        // out of the CLI help and argv parser.
        { .cli_key = "--outputExact",
          .display_name = "Output exactly",
          .tooltip = "Shorten one step to land exactly on each `ps` output time (the `exactly` keyword of `--output every <X> ps exactly`).",
          .category = ParamCategory::Time,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.output_schedule.global.exact }; },
          .set = []( S& s, const ParamValue& v ) { s.output_schedule.global.exact = std::get<bool>( v ); },
          .cli_arg = false,
          .arg_signature = "no arguments",
          .details = "When on, the integrator shortens the step that would cross a `ps` output boundary so the run lands exactly on every output time (equivalent to adding the `exactly` keyword: `--output every 1 ps exactly`). When off (default), output fires at the first step at or after the boundary, so ps output is only approximately on the requested interval. No effect on `it` or `s` cadences." },

        // Physics parameters are declared by the active system document
        // (systemParameters() below) and set via --system <name> <param> <value>.

        // Solver
        // --solver carries a scheme token followed by keyword/argument tokens, so
        // the descriptor documents it and the dedicated parser in init() consumes
        // it; multi_value makes applyParametersFromArgv skip it rather than
        // mistaking the scheme for a single value. It is the single place for
        // kernel launch configuration (scheme, execution mode, block size,
        // subgrid layout, fused tile).
        { .cli_key = "--solver",
          .display_name = "Solver",
          .tooltip = "Scheme + execution mode + adaptive tolerance/range + launch shape: --solver <scheme> [sequential/fused/auto] [adaptive [tol <T>] [min <dt>] [max <dt>]] [blocksize <N>] [subgrid <C> <R>] [tile <C> <R>] [batch <N>/auto/nobatch] [hamilton <stencil>]",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .requires_restart = true,
          .structural = true,
          .multi_value = true,
          .arg_signature = "<scheme> [sequential/fused/auto] [adaptive [tol <T>] [min <dt>] [max <dt>]] [blocksize <N>] [subgrid <C> <R>] [tile <C> <R>] [batch <N>/auto/nobatch] [hamilton <5cell|9cell|9cell4th>]",
          .details = "Selects the time-stepping scheme, how its stage sequence is executed, its adaptive error control, and the kernel launch shape. Keywords after the scheme may appear in any order:\n'sequential' (default) is the global-intermediate path; 'fused' keeps the dependent Runge-Kutta stages local to each subgrid; 'auto' lets --autotune measure both and pick the faster (without --autotune it resolves to sequential); 'adaptive' enables the embedded error estimate's variable timestep (only with adaptive solvers).\n'adaptive tol <T>' sets the error tolerance (default 1e-4, printed at startup); 'adaptive min <dt>' and 'adaptive max <dt>' set the timestep floor and ceiling (defaults 1e-4 ps and 3 ps). Giving tol/min/max implies 'adaptive'. These replaced the old --tol and --rkvdt flags.\n'blocksize <N>' pins the kernel block size (threads per block). 'subgrid <C> <R>' splits the main grid into C x R subgrids (valid in both modes; both must divide the grid). 'tile <C> <R>' pins the fused-RK interior tile (fused/auto only). Omitted launch-shape values are chosen by the autotuner / shared-memory fit probe.\n'batch <N>' folds N fixed steps into one recorded plan (one GPU submission), amortizing the per-submission driver latency that otherwise dominates small/medium steps; 'batch auto' (default) picks the largest count up to the cap that divides the interval to the next output/FFT/timeline boundary, so the block count stays constant across an interval; 'batch nobatch' (or 'batch 0') disables batching. Batching never crosses a boundary and is disabled (with a one-time warning when an explicit batch was requested) for adaptive timestepping, stochastic regeneration, imaginary time, a dt schedule, a multi-subgrid layout, a periodic or absorbing boundary, a time-referencing kernel body, a moving/inline envelope, an operator-chain envelope and benchmarking. A change requires a restart.\n'hamilton <stencil>' selects the built-in 2D Laplacian used by the generic kernel names `hamilton_2d` / `derivative_stencil_2d`: 5cell (five-point, second order, default), 9cell (3x3 isotropic, second order) or 9cell4th (nine-cell plus, fourth order, radius 2). A system body that names a concrete stencil (e.g. derivative_stencil_2d_9cell_4th) pins that stencil and ignores this keyword. The choice is expanded into the kernel source by the DSL emitter, so it is part of the JIT cache key. Radius-2 stencils enlarge the halo (and the fused tile halo) by the extra rings.",
          .examples = "--solver RK4 sequential\n--solver RK4 fused\n--solver RK4 auto --autotune\n--solver RK4 sequential blocksize 256 subgrid 2 2\n--solver DP45 fused adaptive tol 1e-6 min 1e-3 max 0.5\n--solver DP45 adaptive tol 1e-4\n--solver RK4 fused batch 32\n--solver RK4 fused batch nobatch\n--solver RK4 fused hamilton 9cell4th",
          .sub_rows = "sequential/seq	Global-intermediate path: one kernel per stage plus one per sum\nfused	Local Runge-Kutta stages: one tiled kernel per subgrid (default)\nauto	With --autotune, measure fused vs sequential and pick the faster\nadaptive	Variable timestep from the embedded error estimate\ntol <T>	Adaptive error tolerance (default 1e-4; implies adaptive)\nmin <dt>	Adaptive timestep floor in time units (default 1e-4 ps)\nmax <dt>	Adaptive timestep ceiling in time units (default 3 ps)\nblocksize <N>	Kernel block size in threads (freezes the autotuner's block axis)\nsubgrid <C> <R>	Split the main grid into C x R subgrids (must divide the grid)\ntile <C> <R>	Fused-RK interior tile (fused/auto only)\nbatch <N>/auto/nobatch	Fixed steps folded into one recorded plan (default: auto)\nhamilton <5cell|9cell|9cell4th>	Built-in 2D Laplacian for hamilton_2d / derivative_stencil_2d",
          .default_fn = []( S& s ) {
              std::string v = s.iterator;
              if ( s.execution_mode != ExecutionMode::Sequential ) { v += " "; v += executionModeName( s.execution_mode ); }
              if ( s.use_adaptive_timestep ) {
                  v += " adaptive tol " + PHOENIX::CLIO::to_str( s.tolerance )
                     + " min " + PHOENIX::CLIO::to_str( s.dt_min )
                     + " max " + PHOENIX::CLIO::to_str( s.dt_max );
              }
              if ( s.block_size_explicit ) v += " blocksize " + std::to_string( s.block_size );
              if ( s.subgrids_explicit ) v += " subgrid " + std::to_string( s.p.subgrids_columns ) + " " + std::to_string( s.p.subgrids_rows );
              if ( s.fused_tile_explicit ) v += " tile " + std::to_string( s.fused_tile_c ) + " " + std::to_string( s.fused_tile_r );
              if ( s.batch_explicit )
                  v += ( s.batch_mode == BatchMode::Off )  ? " batch nobatch"
                     : ( s.batch_mode == BatchMode::Auto ) ? " batch auto"
                                                           : " batch " + std::to_string( s.batch_steps );
              if ( s.hamilton_stencil_explicit ) v += " hamilton " + s.hamilton_stencil;
              return v;
          } },

        { .cli_key = "--seed",
          .display_name = "Random seed",
          .tooltip = "Seed of the noise RNG. Changing it re-seeds the generator immediately; initial-state noise is NOT re-applied.",
          .category = ParamCategory::Solver,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::random_seed ),
          .set = setU( &S::random_seed ),
          .min = Type::real( 0 ) },

        { .cli_key = "--rngEngine",
          .display_name = "RNG engine",
          .tooltip = "Stochastic noise engine. 'philox' (counter-based, cross-backend reproducible) is the default and is available on every backend; 'curand' (native CUDA, legacy stream) only on CUDA. Switching restarts the noise stream from the current seed; initial-state noise is NOT re-applied. philox and curand are DIFFERENT streams by design, so equal seeds across the two engines do not reproduce each other - pick one for an ensemble.",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = getSt( &S::rng_engine ),
          .set = []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              // Validated against the ACTIVE BACKEND's engine list, not a fixed
              // pair: cuRAND is a CUDA library with no Vulkan equivalent, so
              // `--backend vulkan --rngEngine curand` has to be caught here with
              // a clear message rather than throwing later, when the dispatcher
              // is asked to build an engine it does not have.
              const auto& available = BackendRegistry::rngEnginesFor( s.backend );
              for ( const char* engine : available ) {
                  if ( e == engine ) {
                      s.rng_engine = e;
                      return;
                  }
              }
              s.rng_engine = available.front();
              PHOENIX::print::warn( "RNG engine '" + e + "' is not available on backend '" + s.backend +
                                                  "' (available: " + BackendRegistry::rngEngineNames( s.backend ) +
                                                  "); falling back to '" + s.rng_engine + "'." );
          },
          .gpu_only = true,
          .cli_arg = false },

        { .cli_key = "--noise",
          .display_name = "Stochastic noise",
          .tooltip = "Distribution + correlation length + RNG engine: --noise <gauss|random|perlin> [corr <length>] [engine <philox|curand>]",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.noise_type }; },
          .arg_signature = "<gauss|random|perlin> [corr <length>] [engine <philox|curand>]",
          .details = "Groups the per-step stochastic noise settings (the amplitude itself is the system parameter `stochastic_amplitude`):\n  gauss   Gaussian white noise (default).\n  random  Uniform white noise.\n  perlin  Spatially correlated Gaussian: white noise convolved with a Gaussian of width `corr`. The resulting RMS grows with `corr` (it is not renormalised to the amplitude), so compare noise strengths by measuring them.\n  corr <length>    Correlation length for perlin, with an optional length unit (e.g. `0.5mum`).\n  engine <name>    RNG engine: philox (default, cross-backend) or curand (CUDA only).\nKeywords stop at the next dash-prefixed flag. An omitted `corr` keeps the current value (default 1 in base length units).",
          .examples = "--noise gauss\n--noise perlin corr 2.0\n--noise perlin corr 0.5mum engine curand",
          .sub_rows = "corr <length>	Correlation length of the perlin noise (optional length unit)\nengine <name>	philox (default) or curand (CUDA only)",
          .default_fn = []( S& s ) {
              std::string v = s.noise_type;
              if ( s.noise_correlation_length != Type::real( 1 ) ) v += " corr " + PHOENIX::CLIO::to_str( s.noise_correlation_length );
              if ( s.rng_engine != "philox" ) v += " engine " + s.rng_engine;
              return v;
          } },

        { .cli_key = "--noiseType",
          .display_name = "Noise type",
          .tooltip = "Distribution of the stochastic noise: 'gauss' (Gaussian, default), 'random' (uniform), or 'perlin' (spatially correlated Gaussian). The three are NOT normalised identically: at the same stochastic_amplitude, gauss and random have different variances, and perlin is not renormalised at all, so its strength depends on the correlation length. Compare noise types by measuring, not by assuming equal strength.",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = getSt( &S::noise_type ),
          .set = []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              if ( e == "random" || e == "gauss" || e == "perlin" ) {
                  s.noise_type = e;
              } else {
                  PHOENIX::print::warn( "Unknown noise type '" + e + "' (expected 'random', 'gauss' or 'perlin'); falling back to 'gauss'." );
                  s.noise_type = "gauss";
              }
          },
          .cli_arg = false },

        { .cli_key = "--noiseCorrLength",
          .display_name = "Correlation length",
          .tooltip = "Correlation length of the perlin noise in physical units (only used when noise type = perlin).",
          .category = ParamCategory::Solver,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::noise_correlation_length ),
          .set = setS( &S::noise_correlation_length ),
          .min = Type::real( 0 ),
          .cli_arg = false,
          .arg_signature = "<double>",
          .unit = "mum",
          .unit_dim = (int)Units::Dim::Length },

        { .cli_key = "--threads",
          .display_name = "Host threads",
          .tooltip = "Host OpenMP thread count; also the default number of JIT compile workers",
          .category = ParamCategory::Solver,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::omp_max_threads ),
          .set = []( S& s, const ParamValue& v ) {
                        s.omp_max_threads = (Type::uint32)std::get<int>( v );
          #ifdef _OPENMP
                        omp_set_num_threads( (int)s.omp_max_threads );
          #endif
                    },
          .min = Type::real( 1 ),
          .arg_signature = "<int>",
          .details = "Number of host OpenMP threads used for host-side work, and (unless --jit workers overrides it) the default size of the kernel-compiler worker pool.",
          .examples = "--threads 8" },

        { .cli_key = "--gpu",
          // Not "CUDA device": this index selects the device for whichever
          // backend is active, Vulkan included (see VK::selectDevice's
          // index-first overload). The field is still named cuda_device in
          // SystemParameters, which config files and the timeline persist.
          .display_name = "Device",
          .tooltip = "Device index for the selected compute backend (change requires restart)",
          .category = ParamCategory::Solver,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getI( &S::cuda_device ),
          .set = setI( &S::cuda_device ),
          .requires_restart = true,
          .gpu_only = true,
          .min = Type::real( 0 ) },

        { .cli_key = "--precision",
          .display_name = "Device precision ceiling",
          .tooltip = "Maximum element precision the JIT kernels and device matrices may use. The host side is always fp64 and converts at the matrix boundary; each DSL binding uses the highest declared type <= this ceiling (an 'always fp64' declaration stays fp64 regardless). fp16 demotes every real buffer that declares it and also demotes complex64 -> complex32; there is no complex-fp16 element type, so a complex field (psi, pump, ...) can never shrink below complex32 and `psi` is byte-identical between --precision fp16 and fp32.",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .get = []( S& s ) { return ParamValue{ std::string( DSL::precisionCeilingName( s.precision ) ) }; },
          .set = []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              if ( e == "fp16" ) s.precision = DSL::PrecisionCeiling::FP16;
              else if ( e == "fp32" ) s.precision = DSL::PrecisionCeiling::FP32;
              else if ( e == "fp64" ) s.precision = DSL::PrecisionCeiling::FP64;
              else {
                  PHOENIX::print::warn( "Unknown precision '" + e + "' (expected 'fp16', 'fp32' or 'fp64'); falling back to 'fp32'." );
                  s.precision = DSL::PrecisionCeiling::FP32;
              }
          },
          .requires_restart = true,
          .choices = "fp16 fp32 fp64" },

        { .cli_key = "--backend",
          .display_name = "Backend",
          // Built from the registry rather than written out, so it can never
          // again claim a backend set the binary does not have. The static
          // lifetime is required: ParameterDescriptor::tooltip is a const char*.
          .tooltip = []() -> const char* {
              static const std::string t =
                  "Compute backend (compile-time activated, runtime-selected). Compiled into this "
                  "binary: " + BackendRegistry::availableNames() + ".";
              return t.c_str();
          }(),
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = getSt( &S::backend ),
          .set = []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              s.backend_explicit = true;
              if ( BackendRegistry::isAvailable( e ) ) {
                  s.backend = e;
              } else {
                  PHOENIX::print::warn( "Unknown/disabled backend '" + e + "' (available: " + BackendRegistry::availableNames() + "); falling back to '" + BackendRegistry::defaultBackend().name + "'." );
                  s.backend = BackendRegistry::defaultBackend().name;
              }
          },
          .requires_restart = true },

        { .cli_key = "--imagTimeEnabled",
          .display_name = "Imaginary Time",
          .tooltip = "Enable imaginary-time propagation. Only when checked is the 'Imag time amplitude' below applied each step.",
          .category = ParamCategory::Solver,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = getB( &S::use_imaginary_time ),
          .set = setB( &S::use_imaginary_time ),
          .cli_arg = false,
          .use_toggle = true },

        { .cli_key = "--imagTime",
          .display_name = "Imag time amplitude",
          .tooltip = "Amplitude of the imaginary-time propagation applied each step; passing this flag on the command line enables imaginary time",
          .category = ParamCategory::Solver,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::imag_time_amplitude ),
          .set = setS( &S::imag_time_amplitude ),
          .multi_value = true,
          .min = Type::real( 0 ),
          .arg_signature = "<double>",
          .details = "Imaginary-time propagation with the given normalisation amplitude. The value is BOTH the target norm and the switch: the imaginary-time step only runs while it is non-zero, and a bare `--imagTime` (no number) is a no-op with a warning - it never consumes the following flag. Giving a value also enables imaginary time (the historical behaviour).\nAfter each step, every state component annotated `& normalize` is rescaled so that sum|psi|^2 dV equals the given amplitude. All built-in systems (gpscalar, gptetm and nlse2d) declare `& normalize` on their wavefunction. A custom system whose wavefunction is NOT declared `& normalize` is therefore not renormalised: imaginary time decays its amplitude instead of converging to a ground state. Use a system that declares the annotation, or run without imaginary time.\nThe CLI value enables the feature; the GUI's checkbox is the separate --imagTimeEnabled (not a CLI key).",
          .examples = "--imagTime 1 (enables imaginary time with amplitude 1)\n--imagTime 0.5 --tmax 2000 (relaxation run)" },

        { .cli_key = "-bake",
          .display_name = "Bake kernel parameters",
          .tooltip = "Bake the physics constants into the JIT kernels at codegen (all scalars except t/dt/t_max). Parameter edits then recompile the kernels; off = vector-loads (edits need no recompile).",
          .category = ParamCategory::Solver,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = getB( &S::bake_parameters ),
          .set = setB( &S::bake_parameters ),
          .is_flag = true },

        // Output
        { .cli_key = "--output",
          .display_name = "Output: what, where, how often",
          .tooltip = "What gets written and how often, one decision per clause: matrix phases (initial, final, interval, matrices), measurement-channel cadences (gui, points, cuts, stats, history, series), a matrix selection, or `never` to switch an output off. Repeatable; every clause is WHAT-first.",
          .category = ParamCategory::Output,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ joinComma( s.output_keys ) }; },
          .set = []( S& s, const ParamValue& v ) { s.output_keys = splitComma( std::get<std::string>( v ) ); },
          .multi_value = true,
          .aliases = "output fileoutput FO",
          .arg_signature = "<WHAT> <params...>; WHAT = initial|final|interval|matrices|gui|points|cuts|stats|history|series|<selection>|never; params = every <X[unit]> [exactly], type <npy|ash|txt>, precision <int>, zone <sx> <ex> <sy> <ey>, downsample <nx> [ny], time <t>, end <t>, batch <name>",
          .details =
              "Selects what is written and how often. One clause per --output; clauses accumulate, and "
              "every clause is WHAT-first (the old leading cadence `--output every 5ps all` is a hard "
              "syntax error).\n"
              "INTENTS - the leading WHAT decides what the clause means:\n"
              "initial [keys] [type T] [precision N] - one dump at t=0 (initial_<name>.*)\n"
              "final [keys] [type T] [precision N] - one dump at the end (<name>.*)\n"
              "interval [every <X> [exactly]] [keys] - full-matrix movie (matrices/<batch>/series/)\n"
              "matrices [every <X>] [zone sx ex sy ey] [downsample nx [ny]] [time t] [end t] "
              "[batch name] [keys] - history frames (matrices/<batch>/; the old --historyMatrix). "
              "`interval n` is still accepted as an alias for `downsample n n`\n"
              "gui|points|cuts|stats|history|series [every <X>] - measurement cadences. `history` is "
              "the clock of `matrices`, `series` the clock of `interval`\n"
              "<selection> [every <X>] - which matrices the phases write, plus the global "
              "measurement cadence\n"
              "type T | precision N | global ... - run-wide file format and text precision\n"
              "DEFAULTS - the selection is `mat scalar`; the initial and final dumps are ON (they "
              "follow the selection); interval and matrices are OFF unless named; the global cadence "
              "is 0.5walltime (WALL clock, so a short run samples rarely - use `every <X>ps` for "
              "simulation time). A phase without `every` uses t_max/50 ps, `exactly`.\n"
              "TURNING OUTPUT OFF - the one word `never` switches off whatever it follows, and it "
              "must be the last token of its clause:\n"
              "--output never - write NO files at all (no matrices, no scalar series, no times.txt, "
              "no manifest.json); analysis trackers are not sampled either. It cannot be undone by a "
              "later clause, so give it alone. --benchmark and --jit debug reports are separate "
              "flags and are not affected.\n"
              "--output mat never - matrix files off, scalar series kept (== --output scalar)\n"
              "--output scalar never - scalar series off, matrix files kept (== --output mat)\n"
              "--output initial never - no t=0 dump\n"
              "--output final never - no end-of-run dump\n"
              "--output matrices never - no history frames\n"
              "--output interval never - no full-matrix movie\n"
              "--output <channel> never - silence gui/points/cuts/stats/history/series\n"
              "`not <pat>` is the OTHER word: it excludes one matrix from a selection (`--output all "
              "not fft*`). A list that starts with `not` subtracts from the inherited/default "
              "selection instead of replacing it.\n"
              "SELECTION - declared matrix names, on-disk names, or globs (`*`/`?`); keywords all, "
              "mat, scalar, max. An explicit list replaces the default. RESERVED first tokens: "
              "global, type, precision, never. RESERVED inside a clause: every, exactly, zone, "
              "downsample, time, end, batch, not, never. A matrix with one of those names must be "
              "selected via all/mat/a glob.\n"
              "CADENCE - magnitude+unit is one token (`5ps`, `10it`, `0.5walltime`); time units mean "
              "SIMULATION time; `exactly` lands the integrator on each ps boundary.\n"
              "DEPRECATED - `--historyMatrix` -> `--output matrices`; `--outputFileType` -> "
              "`--output type`; `--fileoutPrecision` -> `--output precision`.",
          .examples = "--output never\n--output mat never\n--output scalar never\n--output initial never\n--output initial psi type txt precision 4\n--output final psi,fft type npy precision 10\n--output all every 1ps exactly\n--output all not fft*\n--output interval every 5ps all\n--output matrices every 10ps zone 0 100 0 100 downsample 2 4 time 5ps end 90ps batch scan_1 psi,n\n--output gui every 5ps points every 1ps cuts every 2ps stats every 1it history every 10ps series every 2ps\n--output type npy\n--output precision 6\n--output psi,fft",
          .sub_rows =
              "never\tWrite no output files at all (no times.txt / manifest.json either)\n"
              "mat never\tMatrix files off, scalar series only (== --output scalar)\n"
              "scalar never\tScalar series off, matrix files only (== --output mat)\n"
              "initial never\tNo t=0 dump\n"
              "final never\tNo end-of-run dump\n"
              "matrices never\tNo history frames\n"
              "interval never\tNo full-matrix movie\n"
              "<channel> never\tSilence gui, points, cuts, stats, history or series\n"
              "matrices every <X>\tHistory frames, matrices/<batch>/ (old --historyMatrix)\n"
              "interval every <X>\tMatrix movie, matrices/<batch>/series/\n"
              "<channel> every <X>\tMeasurement cadence (default: the global cadence)\n"
              "<selection>\tNames, on-disk names, globs, all, mat, scalar; `not <pat>` excludes a matrix\n"
              "type / precision\tGlobal file format (npy/ash/txt) and text precision",
          .default_text = "mat,scalar" },

        { .cli_key = "--outputCadence",
          .display_name = "Output cadence",
          .tooltip = "Magnitude of the global --output cycle cadence",
          .category = ParamCategory::Output,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.output_schedule.global.value }; },
          .set = []( S& s, const ParamValue& v ) { s.output_schedule.global.value = std::get<Type::real>( v ); },
          .min = Type::real( 0 ),
          .cli_arg = false,
          .arg_signature = "<X>" },

        { .cli_key = "--outputCadenceUnit",
          .display_name = "Output cadence unit",
          .tooltip = "Unit of the global --output cycle cadence",
          .category = ParamCategory::Output,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ std::string( cadenceUnitName( s.output_schedule.global.unit ) ) }; },
          .set = []( S& s, const ParamValue& v ) { CadenceUnit u; if ( parseCadenceUnit( std::get<std::string>( v ), u ) ) s.output_schedule.global.unit = u; },
          .choices = "it ps walltime",
          .cli_arg = false,
          .arg_signature = "<it|ps|walltime>" },

        { .cli_key = "--historyMatrix",
          .display_name = "Output history matrix",
          .tooltip = "Write history frames each output step to matrices/<batch>/ (alias: --output matrices)",
          .category = ParamCategory::Output,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = getB( &S::do_output_history_matrix ),
          .set = setB( &S::do_output_history_matrix ),
          .multi_value = true,
          .aliases = "hM hm",
          .cli_arg = false,
          .use_toggle = true,
          .arg_signature = "[zone <sx> <ex> <sy> <ey>] [interval <incr>] [downsample <nx> [ny]] [time <start>] [end <endT>] [batch <name>] [<matrix...>]",
          .details = "Deprecated alias for `--output matrices ...`. Writes history frames of the matrices named in --output to matrices/<batch>/. The new spelling is `--output matrices every <X> [zone ...] [interval n|downsample nx [ny]] [time ...] [end ...] [batch ...] [keys]`.",
          .examples = "--output matrices every 10ps zone 0 100 0 100 interval 1 psi\n--output matrices every 10ps downsample 2 4 batch scan_1 psi" },

        { .cli_key = "--historyStartTime",
          .display_name = "History start time [ps]",
          .tooltip = "Only write history matrices after this simulation time",
          .category = ParamCategory::Output,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::output_history_start_time ),
          .set = setS( &S::output_history_start_time ),
          .min = Type::real( 0 ),
          .cli_arg = false },

        { .cli_key = "--historyEndTime",
          .display_name = "History end time [ps]",
          .tooltip = "Stop writing history matrices after this simulation time; 0 = until simulation end",
          .category = ParamCategory::Output,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::output_history_end_time ),
          .set = setS( &S::output_history_end_time ),
          .min = Type::real( 0 ),
          .cli_arg = false },

        { .cli_key = "--historySubsample",
          .display_name = "Grid subsample [px]",
          .tooltip = "Write every N-th grid point inside the region (1 = full region)",
          .category = ParamCategory::Output,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.history_matrix_output_increment_x }; },
          .set = []( S& s, const ParamValue& v ) {
              const Type::uint32 n = (Type::uint32)std::max( 1, std::get<int>( v ) );
              s.history_matrix_output_increment = n;
              s.history_matrix_output_increment_x = n;
              s.history_matrix_output_increment_y = n;
          },
          .min = Type::real( 1 ),
          .cli_arg = false },

        { .cli_key = "--historyStartX",
          .display_name = "History region X [px]",
          .tooltip = "History matrix region start column",
          .category = ParamCategory::Output,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::history_matrix_start_x ),
          .set = setU( &S::history_matrix_start_x ),
          .min = Type::real( 0 ),
          .cli_arg = false },

        { .cli_key = "--historyStartY",
          .display_name = "History region Y [px]",
          .tooltip = "History matrix region start row",
          .category = ParamCategory::Output,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::history_matrix_start_y ),
          .set = setU( &S::history_matrix_start_y ),
          .min = Type::real( 0 ),
          .cli_arg = false },

        { .cli_key = "--historyEndX",
          .display_name = "History region X end [px]",
          .tooltip = "History matrix region end column",
          .category = ParamCategory::Output,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::history_matrix_end_x ),
          .set = setU( &S::history_matrix_end_x ),
          .min = Type::real( 0 ),
          .cli_arg = false },

        { .cli_key = "--historyEndY",
          .display_name = "History region Y end [px]",
          .tooltip = "History matrix region end row",
          .category = ParamCategory::Output,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::history_matrix_end_y ),
          .set = setU( &S::history_matrix_end_y ),
          .min = Type::real( 0 ),
          .cli_arg = false },

        // Output extras (documentation-only: multi-token parsing)
        { .cli_key = "--initRandom",
          .display_name = "Randomize initial state",
          .tooltip = "Randomly initialize Psi: --initRandom <amp> [<seed>|random] [uniform|gauss|perlin] [corr <length>]",
          .category = ParamCategory::Output,
          .type = ParamType::Real,
          .aliases = "iR",
          .arg_signature = "<amp> [<seed>|random] [uniform|gauss|perlin] [corr <length>]",
          .details = "Adds noise of the given amplitude to the initial state. The distribution is chosen by an optional type token: `uniform` (default, each channel in [-amp,+amp]), `gauss` (normal, std-dev = amp) or `perlin` (spatially correlated Gaussian, rescaled so its RMS equals amp). `corr <length>` sets the perlin correlation length (optionally unit-suffixed, e.g. `2mum`). An optional seed (a number or `random`) seeds THIS INITIAL DRAW only; --seed re-seeds the time-dependent (stochastic) stream instead. This is the INITIAL state only; it does not enable the stochastic noise term (set the system's `stochastic_amplitude` for that).",
          .examples = "--initRandom 0.1 random (amplitude 0.1, random seed)\n--initRandom 1 42 (amplitude 1, fixed seed 42)\n--initRandom 0.05 42 perlin corr 2.0 (correlated initial condition)\n--initRandom 0.1 42 --seed 42 (reproducible draw AND reproducible noise stream)" },

        // System observables (`-- Observables --`) are declared by the document,
        // not set on the CLI; documented here because no other topic describes
        // their sampling and precision semantics.
        { .cli_key = "--[observables]",
          .display_name = "System observables",
          .tooltip = "`-- Observables --` in a .system file declares named time series (reducer, expression, key, every)",
          .category = ParamCategory::System,
          .type = ParamType::String,
          .arg_signature = "declared in the active .system document (not a CLI flag)",
          .details = "A system document may declare named observables, one per line, as `name : <reducer> <expression> & key scalar|analysis & every <n>`. They are evaluated each stats sample and written to <outputPath>/analysis/. Two details matter:\n  `& every <n>` SUBSAMPLES the stats channel: the observable is evaluated and appended every n-th stats tick, not every n-th solver step.\n  `& key scalar` appends the series to the solver's scalar cache (so it lands in scalar.txt, 6 significant digits); `& key analysis` writes its own analysis CSV (10 significant digits). The same expression can therefore show a different printed precision depending on the key.\nThere is no generic energy observable: the energy functional depends on the system's Hamiltonian, so a system that wants one must declare it.",
          .examples = "(inside a .system file)\n  interaction : sum (g_c * cabs2(psi)) & key scalar & every 4\n  peak        : max cabs2(psi) & key analysis" },

        // Envelope syntax (documentation-only)
        { .cli_key = "--[envelope]",
          .display_name = "Envelope syntax",
          .tooltip = "Amplitude and behaviour are required and positional; everything else is an optional named keyword in any order. Defaults: pos=(0,0), exponent=1, charge=none, type=gauss (peak amplitude), momenta=(0,0), no temporal.",
          .category = ParamCategory::Envelope,
          .type = ParamType::String,
          .arg_signature = "<amp> <behavior> [width <wx> <wy>] [pos <px> <py>] [exponent <n>] [charge <m>] [type <type>] [momenta <k0x> <k0y>] [ads <mode>] [move <kind> <p...>] [compute <mode>] [cache_after <n>] [time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]]",
          .details = "Envelope syntax used by --envelope <slot>.\nRequired (positional):\n  amp: Amplitude.\n  behavior: How to combine with the slot's previous component. Combine operators: add, subtract, multiply, divide, replace, max, min, average. Modifiers (combine them with +): adaptive (scale by the value accumulated so far), complex (multiply by i), conjugate, real, imag. The FIRST component of a slot seeds it (it is copied, not combined with zero), so a lone multiply/adaptive/complex is well defined. replace RESETS the accumulator. Any non-add operator turns the whole slot into one ordered chain, evaluated left to right; the kernel no longer sums independent layers. The chain is materialized on the host once per step, so prefer add-only envelopes on performance-critical large grids; pure-add slots keep the cached/inline path. Precedence when several combine bits are given: replace > divide > multiply > subtract > add > max > min > average.\nOptional named keywords (any order):\n  width <wx> <wy>: Gaussian width in x and y. Omitting gives a point-like envelope.\n  pos <px> <py>: Center position. Default: 0 0.\n  exponent <n>: Gaussian exponent (larger = steeper). Default: 1.\n  charge <m>: Topological charge, adds phase winding e^(i*m*phi) with phi = atan2(rx, ry). Note the argument order: the tracker's winding integral therefore reports winding = -m for a charge-m vortex.\n  type <t>: Spatial shape flags joined with +. Shapes: gauss (default), sech, lorentz, disk, parabola, sinc, exp, lattice, cross. Modifiers: ring (multiply by r^2), outerExponent, normalize (divide the peak by sqrt(2*pi*wx*wy)), local. A later shape flag wins over gauss. Default: gauss (peak amplitude).\n  momenta <k0x> <k0y>: Momentum kick, multiplies envelope by exp(i*(k0x*(x-x0)+k0y*(y-y0))). Default: 0 0.\n  ads <mode>: Adaptive-scaling mode for this spatial component: no/none, auto, or a numeric value (optionally suffixed ps). Default: none.\n  move <kind> <p...>: Spatial movement over time, x/y. Kinds and their fixed parameters:\n      linear    <vx> <vy>          - drift (mum/ps)\n      orbit     <radius> <omega>   - circular centre motion (mum, 1/ps). The circle is centred at pos + (-r, 0) and STARTS at pos.\n      oscillate <ax> <ay> <omega>  - sinusoidal centre motion (mum, 1/ps). This is a straight LINE (x and y share one sin(wt)), not a Lissajous figure.\n      rotate    <omega>            - spin the profile about its centre (1/ps)\n      custom    t0,x0,y0,t1,x1,y1,...  - piecewise-linear (t,x,y) points, clamped outside the range\n                 (also: `custom load <file>` with 3 columns t x y)\n    A moving component cannot be cached: `compute cached` together with `move` is an INCOMPATIBLE combination, and move wins over the compute type (Phoenix warns once and uses device).\n  compute <mode>: How the slot's spatial envelope is evaluated: auto (default), cached or device. auto = cached unless a component moves, then device. cached fills the matrix once and loads it each step; device recomputes it inside the physics kernel every step (needed for movement). An explicit cached on a moving slot is rejected (warning) and resolved to device. A device-computed slot's stored matrix is a ZERO placeholder: its values only exist inside the kernel, so validating movement from the on-disk matrix is meaningless - use a point/cut tracker instead.\n  cache_after <n>: adaptive caching for a moving envelope. After n consecutive steps in which the envelope's spatial position is unchanged, its layers are filled once and switched to cached reads (the physics kernel is re-emitted). 0 disables it. Default 10. Only Auto slots; an explicit compute device/cached is left alone.\n  time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]: Temporal envelope, positional and keyword forms. kind = iexp (default when a `time` clause is present; ~exp(i*freq*(t-t0))*gauss), cos (~gauss*(1+cos(freq*(t-t0)))/2), gauss (~gauss^freq, so the fourth value is a dimensionless POWER, not a frequency), constant. `t0` and `sigma` are ps; `freq` is 1/ps for iexp/cos. `sigma` must be > 0 for any non-constant kind; `t0` defaults to 0 and `freq` to 0. `time load <file>` reads a t,real,imag table. Several `time` clauses attach to the preceding spatial term; with no `time` clause the term is constant.\nLegacy positional syntax is also accepted: <amp> <behavior> <wx> <wy> <px> <py> <exp> <charge> <type> [momenta <k0x> <k0y>] [ads <mode>] [time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]].",
          .examples = "--[envelope] 15 add width 10 10 (basic Gaussian at origin)\n--[envelope] 15 add width 20 10 pos 50 0 type ring exponent 3 (steeper ring, asymmetric, shifted to x=50)\n--[envelope] initial_state_plus 1 add width 0.3 0.3 type local (local-mapped envelope -1:1 in the plus slot)\n--[envelope] 15 add width 2 2 momenta 1.0 0.5 (Gaussian with momentum kick)\n--[envelope] 15 add width 10 10 time iexp 200 50 0.1 (time-dependent with complex oscillator)\n--[envelope] 15 add width 10 10 move linear 0.5 0 (drift along x; device-computed)\n--[envelope] 15 add width 10 10 move orbit 5 0.1 compute device (circular motion, forced device)" },

        { .cli_key = "--[envelope] (legacy)",
          .display_name = "Envelope syntax (legacy positional)",
          .tooltip = "Legacy positional syntax for time-dependent envelopes. Prefer the named-keyword syntax above.",
          .category = ParamCategory::Envelope,
          .type = ParamType::String,
          .arg_signature = "<amp> <behavior> <wx> <wy> <px> <py> <exp> <charge> <type> [momenta <k0x> <k0y>] time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]",
          .details = "Legacy positional time-dependent syntax. All spatial parameters must be given in fixed order before the time keyword. Prefer the named-keyword syntax, which allows omitting parameters and giving them in any order.\ntime kind options: iexp = exp(i*freq*(t-t0)) * gauss(t0, sigma); cos = gauss(t0, sigma) * (1 + cos(freq*(t-t0))) / 2, a 0..1 gate that never changes sign; gauss = gauss(t0, sigma)^power, where the FOURTH number after `gauss` is a POWER, not a frequency.",
          .examples = "--[envelope] 15 add 10 10 0 0 1 none gauss time iexp t0 200 sigma 50 freq 0 (complex oscillator at t=200, width=50)\n--[envelope] 15 add 10 10 0 0 1 3 gauss time iexp t0 0 sigma 1e5 freq 0.1 (topological charge 3, quasi-constant temporal)" },

        { .cli_key = "--[envelope] (loaded)",
          .display_name = "Envelope syntax (loaded from file)",
          .tooltip = "Both the spatial and the temporal component can be loaded from files.",
          .category = ParamCategory::Envelope,
          .type = ParamType::String,
          .arg_signature = "load <string> <double> <string> time load <string>",
          .details = "Loaded envelope syntax. Replace either set of parameters with 'load ...' to read it from a file. A spatial load takes a matrix file; a temporal load takes a file with EXACTLY THREE whitespace-separated columns per line - `t real imag` (a leading # comment is allowed) - and the final temporal envelope is linearly interpolated between those points. A file with any other column count (including the old `t:value` spelling) is a hard error at startup, so a missing drive can never silently become a constant one.\nSpatial component: path, amp (the loaded envelope is multiplied by this), behaviour.\nTemporal component: path.",
          .examples = "--[envelope] load 'path/to/spatial/envelope' 1 add load 'path/to/temporal/envelope'" },

        // Benchmarking & Modes (documentation-only: keyword blocks)
        { .cli_key = "--benchmark",
          .display_name = "Runtime benchmarking",
          .tooltip = "Sample per-kernel timings inside a live simulation (see --benchmark kernels for isolated timing)",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[from <ps>] [to <ps>] [filter <glob>] [path <dir>] [warmup <n>] [iter <n>] [verbose] [peak <GB/s>] [every <n>] [max-space <bytes/suffix>]",
          .details = "RUNTIME benchmark: samples per-kernel timings from a LIVE simulation and exports benchmark_<run_id>.json/.csv/_series.csv at simulation end. Also reports a COST MODEL per kernel: the bytes it must move (derived from its bound buffers and their resolved element types), the bandwidth that implies, and a static op count read from the compiled PTX/SPIR-V. Enabling this measures the device's achievable bandwidth once at startup with a STREAM-style copy, which becomes the roofline the per-kernel percentages are against (the start-up banner separately prints the DATASHEET bandwidth; the two are labelled, and %measured_peak uses the measured copy). Note the traffic figure is COMPULSORY traffic - one pass over each buffer - so the derived 'ideal' iterations/s is an upper bound. Per-kernel times come from timestamps recorded INSIDE the execution plan (CUDA graph event nodes / Vulkan timestamp queries), so benchmarking no longer bypasses the graph; they are read back every `every` steps, which is also the sampling rate. Keywords stop at the next dash-prefixed flag.\nOBSERVER EFFECT: the instrumentation is not free, and not equally not-free across backends - the event nodes CUDA carries inside its captured graph cost it far more than Vulkan's in-command-buffer timestamps cost Vulkan (about +128% vs +12% measured on a 512x512 RK4 step; the header used to claim +105%). That is fine for a live readout and for comparing kernels WITHIN one backend, but the absolute numbers are inflated and are not comparable across backends. For authoritative per-kernel numbers use `--benchmark kernels`, which times batches instead of individual launches and carries no observer overhead. `--harness` measures and reports this overhead explicitly.",
          .examples = "--benchmark from 10 to 90 filter 'K*' warmup 5 max-space 512mb verbose\n--benchmark verbose peak 608 (score against a datasheet bandwidth instead of the measured one)",
          .sub_rows = "from/to	Record window in ps; to 0 = t_end\nfilter	Export-only kernel-name glob ('*'/'?', case-insensitive)\npath	Absolute output-dir override (default: <--path>/benchmarks/)\nwarmup/iter	Discard the first N samples per kernel / stop recording after N steps\nverbose	Print a text summary at simulation end\npeak <GB/s>	Device bandwidth for the roofline (default: measured at startup with a copy kernel)\nevery <n>	Read the plan timestamps back every nth step; each readback costs one device sync (default 10)\nmax-space	In-memory sample-cache cap (e.g. 512mb, 1g; default 1 GB)" },

        { .cli_key = "--benchmark kernels",
          .display_name = "Isolated kernel benchmark",
          .tooltip = "Time each kernel on its own, accurately; does not simulate",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "kernels [reps <n>] [batch <n>] [warmup <n>] [maxorder <n>] [flushmb <n>] [nocold] [filter <glob>] [path <dir>]",
          .details = "A RUN MODE, not a sampling option: builds the full system from an ordinary runstring (pump, pulse, initial state, precision, scheme - everything), then instead of simulating, runs each kernel on its own and reports how long it takes. No physics is produced and the results are discarded.\n'kernels' must be the FIRST token after --benchmark, and it selects a different keyword set from the runtime benchmark above - the two measure different things and their knobs mean different things (warmup is 'samples to discard' there, 'untimed replays' here).\nWHY IT EXISTS: the runtime --benchmark times kernels in situ and its instrumentation costs ~+105% on CUDA vs ~+12% on Vulkan, enough that CUDA's per-kernel times summed to MORE than the same config's real per-step wall time. This mode times BATCHES instead of individual launches - N launches recorded into one plan, one submit, wall/N - so it uses no timing events or timestamp queries at all and carries no observer overhead on either backend.\nWhat it measures: the kernels this configuration actually launches (learned by capturing one real step, so bindings and baked feature flags are the real ones), a summation-order sweep, and the reductions. Reports each kernel HOT (back-to-back, cache-resident - a best case) and COLD (an L2-evicting sweep between launches, its cost subtracted - approximate and noise-limited; rows that land at or below their hot time are flagged). The device FFT is not measured: its interface takes no stream, so it cannot be recorded into a batch.\nWrites kernel_bench_<run_id>.txt and appends kernel_bench.csv.",
          .examples = "--N 512 512 --L 20 20 --solver RK4 --precision fp32 --benchmark kernels\n--benchmark kernels reps 40 batch 64 maxorder 7 (sweep summation cost beyond what this scheme uses)\n--benchmark kernels nocold filter 'K*' (hot numbers only, physics kernels only)",
          .sub_rows = "reps <n>	Timed replays of the batch; the median wins (default 20)\nbatch <n>	Launches recorded into one plan per replay - this is what amortises the backend's per-submit cost (default 32)\nwarmup <n>	Untimed batch replays first, for module/pipeline load and clock boost (default 5)\nmaxorder <n>	Highest summation order to sweep; 0 = the scheme's k_max. Higher sweeps past what this run uses, which is the point - the cost curve tells you what a higher-order scheme would cost\nflushmb <n>	MiB swept to evict L2 for the cold column; 0 = 2x the device's reported L2\nnocold	Skip the cold column (halves the run time)\nfilter	Kernel-name substring filter, as for the runtime benchmark\npath	Absolute results-dir override (default: <--path>/benchmarks/)" },

        { .cli_key = "--harness",
          .display_name = "Config-matrix benchmark",
          .tooltip = "Run one full runstring per line of a spec file and compare them",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "<spec-file> [warmup <n>] [reps <n>] [path <dir>] [detail]",
          .details = "Informal config-matrix benchmark: runs one full runstring per line of <spec-file> back-to-back with steady-state timing and writes a comparison report. Keywords stop at the next dash-prefixed flag.\nSpec syntax: one complete runstring per line, '#' comments and blank lines skipped. Lines must NOT contain --benchmark (it is injected automatically).\nEach config is run TWICE: a CLEAN pass with no instrumentation, whose median is the headline wall time and is what should match a plain CLI run of the same runstring, and an INSTRUMENTED pass (--benchmark) for the per-kernel breakdown. The gap between them is reported as the observer overhead. Only the clean number is comparable to a real run, and the observer figure is not comparable across backends - see --benchmark.",
          .examples = "--harness baselines/matrix.sample.txt warmup 10 reps 100 path baselines detail",
          .sub_rows = "warmup/reps	CONFIG steps discarded before timing / recorded steady-state steps per config, per pass (default 10/100). warmup is not a device warm-up: an idle GPU may still be at its low clock on the first pass\npath	Absolute results-dir override (default: <--path>/benchmarks/): benchmark_harness_v2.csv (append; carries the runstring and spec index) + benchmark_harness_<run_id>.txt\ndetail	Also write per-config benchmark_<run_id>.json/.csv/_series.csv" },

        { .cli_key = "--list-devices",
          .display_name = "List compute devices",
          .tooltip = "Enumerate the devices of the selected backend and exit; `--list-devices json` is machine-readable",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
          .arg_signature = "[json | text] [--backend cuda / vulkan] [--gpu <n>]",
          .details = "A RUN MODE and an early exit: enumerates the devices of the SELECTED backend (default: the compiled-in default backend) and prints them, then exits 0 without a runstring, a solver or a workspace directory. It does not enumerate every backend in one call: run it once per backend, or read `--capabilities-json` for the backend list.\nText form is one block per backend, suitable for the pyphoenix device parser:\n  CUDA devices:\n    0 - NVIDIA GeForce RTX 4090 (24 SMs, 24564 MiB VRAM)  [selected]\nWith `json` the same data is printed as a JSON array instead: [{\"index\",\"name\",\"description\",\"backend\",\"selected\"}]. CUDA's description carries the SM count and VRAM; Vulkan's does not (its device properties do not expose VRAM in the same way).\n--gpu sets the hint used to mark the selected entry. Enumeration costs no context on CUDA and reuses Vulkan's cached one-shot probe. NOTE: Vulkan ranks devices (discrete > integrated > CPU) and requires bufferDeviceAddress, so the requested --gpu index can differ from the reported/selected index.",
          .examples = "--list-devices\n--list-devices json\n--list-devices --backend vulkan\n--list-devices json --gpu 1",
          .sub_rows = "json	Emit a JSON array instead of text\ntext	Text form (default)\n--backend <name>	Backend to enumerate (default: compiled-in default)\n--gpu <n>	Device index hint used to mark [selected]" },

        { .cli_key = "--capabilities-json",
          .display_name = "Capabilities as JSON",
          .tooltip = "Print backends/precisions/RNG engines/systems as JSON and exit",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
          .arg_signature = "no arguments",
          .details = "A RUN MODE and an early exit: prints a single JSON document describing what this binary can do, then exits 0 without a runstring, solver or workspace.\nFormat:\n  {\"backends\":[{\"name\":\"cuda\",\"display_name\":\"CUDA\",\"precisions\":[\"fp16\",\"fp32\",\"fp64\"],\"rng_engines\":[\"philox\",\"curand\"],\"accent\":\"\"}],\n   \"systems\":[\"gpscalar\",\"gptetm\",\"nlse2d\"],\"project_supports_none\":true}\nThe backends are the compile-time-activated set (with their backend capability flags); the systems are the embedded built-ins; project_supports_none reports that `--project none` (suppress the end-of-run .phoenix) is understood.",
          .examples = "--capabilities-json" },

        { .cli_key = "--runs",
          .display_name = "Production batch mode",
          .tooltip = "Run many full runstrings sequentially in one process, sharing the JIT cache",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
          .arg_signature = "<spec-file> [path <dir>] [continue-on-error] [name <prefix>] [skip <index...>] [gui [all|<index...>]]",
          .details = "A RUN MODE: executes one complete runstring per line of <spec-file> SEQUENTIALLY inside a single process, so the compiled-kernel disk/memory cache is shared across runs (cold-start and JIT compile cost dominates many-small-run workloads). Distinct from --harness, which is a benchmark and injects instrumentation; --runs performs clean production runs.\nSpec syntax: one complete runstring per line, '#' comments and blank lines skipped (the same reader --harness uses). Each line's output --path is overridden to <root>/<name>_NNN/ where <root> is `path` (or the global --path) and <name> defaults to 'run'; --continue-on-error keeps going past a failed line (default: stop). `skip <index...>` reserves those spec-line indices without executing them, so a resumed batch keeps every run in its original directory (recorded as status 'skipped'). Writes a per-run status line, a manifest.json inside each run directory, and a batch index <root>/<name>.manifest.json refreshed after every line (id, path, status, returncode, timing, runstring) so a consumer can enumerate a batch without re-reading the spec. `gui [all|<index...>]` renders the selected executed lines in the interactive SFML GUI instead of the headless harness: each window blocks until closed, then the batch continues. The GUI writes straight into the per-line <root>/<name>_NNN directory (no extra run_NNN level), so its outputs are read back exactly like a headless run.",
          .examples = "--runs configs/sweep.txt\n--runs configs/sweep.txt path D:/results continue-on-error name scan",
          .sub_rows = "path <dir>	Root directory for the per-run subdirs (default: the global --path)\ncontinue-on-error	Keep running after a failed runstring (default: stop)\nname <prefix>	Prefix for the per-run subdirectory (default run)\nskip <n...>	Reserve these spec-line indices without executing them (resume)" },

        { .cli_key = "--cli",
          .display_name = "Console output policy",
          .tooltip = "Verbosity, interim-progress style, colour, cadence and logfile for the terminal",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[verbose / less / mute] [loglevel <error/warn/info/debug/trace>] [progress <live/milestones/json/plain/off>] [every <s>] [symbols <blocks/shade/line/ascii/none>] [logttl <s>] [logs <n>] [nocolor / color <auto/always/never>] [logfile <path> / nologfile] [width <cols>]",
          .details = "Console presentation policy, two independent axes. VERBOSITY decides what is logged (error < warn < info < debug < trace). PROGRESS decides how interim progress is drawn: 'live' is a bordered box rewritten about once a second (progress bar, the last few still-recent log lines, runtime and configuration stats); 'milestones' prints one plain-text line per crossed 10%; 'json'/'plain' emit machine-readable records for HPC monitoring; 'off' disables interim progress entirely.\nThe shorthands set both axes at once: 'verbose' = debug verbosity; 'less' = info verbosity + milestone progress (linear, log-friendly); 'mute' = error verbosity + no progress (only errors and the final result are printed). Explicit 'loglevel'/'progress' keywords override whichever shorthand came before them. Trace is never enabled by a shorthand — it is reserved for an explicit 'loglevel trace', and is always off in headless runs unless requested. Inside the integration hot loop, Debug/Trace still feed the live box's 'Last Logs' area but are dropped from linear (milestone/JSON/plain) output, so a verbose run never floods a linear log per iteration.\nThe live box shows a log line only while it is recent: it disappears again after 'logttl' seconds (default 10). 'logs <n>' sets how many of those recent lines are shown (default 2, max 20; 0 hides the log area). 'symbols' picks the bar glyphs — 'blocks' is the original PHOENIX bar (▇ filled blue / ▇ gray), 'shade' █/░, 'line' ━/─, 'ascii' #/. , 'none' drops the bar for a bare percentage.\nDefaults: on a TTY the live box; when stdout is redirected, milestone text. Colour is auto-disabled when stdout is not a TTY, when NO_COLOR is set, or when TERM=dumb; 'color always' forces it back on. 'logfile <path>' tees every buffered line to a file (ANSI stripped). Keywords stop at the next dash-prefixed flag. -headless is shorthand for -norender plus --cli less.",
          .examples = "--cli less (linear 10% progress; all normal logs)\n--cli mute (only errors + the final summary)\n--cli progress json every 5 (JSON record every 5s, non-TTY-friendly)\n--cli symbols ascii logs 4 nocolor logfile run.log",
          .sub_rows = "verbose	Debug-level logging\nless	Info-level logging + 10% milestone progress (linear)\nmute	Error-level logging only + no interim progress. The banner and the device report are suppressed too; errors and the final result still print\nloglevel <level>	error / warn / info / debug / trace (trace: explicit only)\nprogress <mode>	live / milestones / json / plain / off\nevery <s>	Cadence of the live box AND of json/plain/milestone records (default 1.0 s); each mode also always emits a final 100 % record\nsymbols <set>	blocks (default) / shade / line / ascii / none\nlogttl <s>	Seconds a log line stays in the live box (default 10)\nlogs <n>	Recent log lines shown in the live box (default 2, max 20)\nnocolor / color <mode>	Disable colour / auto / always / never\nlogfile <path> / nologfile	Tee the buffered log to a file / disable it. A relative path is resolved against the workspace (--path), not the process cwd; the file is UTF-8 with ANSI stripped and is appended to\nwidth <cols>	Override the detected terminal width (0 = auto)" },

        { .cli_key = "--jit",
          .display_name = "JIT compile policy",
          .tooltip = "How the JIT schedules kernel recompiles, and how it caches them",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[nostall / stall / stallfor <ps>] [alwaysrecompile] [cache <dir> / nocache] [noprewarm] [workers <n>] [verbose] [debug [kernels [<glob>]] [path <dir>] [stdout] [cuda] [asm]]",
          .details = "Controls the runtime kernel compiler, and dumps the generated kernel source for inspection. Recompiles during a run only happen with -bake (a baked value edit changes the emitted source), and this decides what the solver does while the rebuild is in flight: by default it keeps stepping on the PREVIOUS variant of that kernel — never a stall, but a window of steps computed with the old constants — while 'stall' trades that window for a pause and 'stallfor' bounds it. The first compile of a kernel has no previous variant and always blocks, in every mode.\nThe 'debug' topic (synonym: 'kernels') dumps each DSL kernel exactly as it is handed to the JIT compiler — the emitted Slang source, with geometry, feature flags and baked scalars already substituted — so what you read is what gets compiled; an optional glob filters by family or entry name, 'cuda' additionally dumps slangc's CUDA translation, and 'asm' additionally dumps the backend's assembly (PTX + SASS on CUDA, SPIR-V assembly on Vulkan). Dumping happens once per distinct kernel (on compile, not per launch). `.slang` and index.txt are written for every distinct kernel, cache hit or not; the .cu and assembly files require an actual compile, so a warm disk cache emits only the source plus a one-time warning - add `--jit alwaysrecompile`, `--jit nocache`, or a fresh `--jit cache <dir>` when you need them. Keywords stop at the next dash-prefixed flag.",
          .examples = "--jit stall (never step on stale baked constants)\n--jit stallfor 1 (allow at most 1 ps of simulation time on the old kernel)\n--jit alwaysrecompile verbose (ignore stored PTX, report compile timings)\n--jit workers 4 cache D:/ptx_cache\n--jit debug kernels (dump every generated kernel)\n--jit debug sum* cuda asm stdout (summation kernels: Slang + CUDA + assembly, also to console)",
          .sub_rows = "nostall	Default: keep stepping on the old variant, swap in when ready\nstall	Block until the new kernel is ready; no step ever runs stale constants\nstallfor <ps>	Run the old variant for at most <ps> of SIMULATION time, then block (0 = stall)\nalwaysrecompile	Ignore stored PTX on load; the fresh build still refreshes the cache\ncache <dir>	PTX cache directory (overrides PHOENIX_CACHE_DIR and ~/.cache/phoenix)\nnocache	No disk cache at all — neither load nor store\nnoprewarm	Skip the eager stage-1 compile queued at solver init\nworkers <n>	Compile worker threads (default 0 = follow --threads)\nverbose	Per-compile wall-clock timing, cache hit/miss, and stall reporting\ndebug [kernels [<glob>]]	Dump the generated kernels; the optional glob filters by family or entry name\npath	Debug output-dir override (default: <--path>/debug/kernels/)\nstdout	Also print each kernel source to the console\ncuda	Also dump slangc's CUDA translation (what NVRTC compiles)\nasm	Also dump the backend assembly: PTX + SASS on CUDA, SPIR-V asm on Vulkan (only when the kernel is actually compiled; a cache hit emits .slang/index.txt and prints one warning)" },

        { .cli_key = "--autotune",
          .display_name = "Launch-shape autotuning",
          .tooltip = "Sweep block size + subgrid layout once per device and cache the winner",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[off / on / force] [blocks <b> <b> ...] [warmup <n>] [reps <n>] [path <dir>]",
          .details = "tuning is OFF unless --autotune is given. The first run for a given cache key - {device, driver, architecture, precision ceiling, grid + halo geometry, feature flags/guards, iterator, number of state matrices, and which launch axes are already pinned} - sweeps candidate block sizes and subgrid layouts, times a full per-step proxy (physics + summation + halo-sync) on the device with a warm-up + steady-state median, and caches the winner in the JIT disk cache; later runs load it WITHOUT a sweep and autotune.txt then has no candidate table (only the applied result). Pass `force` to re-sweep and overwrite that cached answer. Every run that tunes (or reuses a cached result) also writes a human-readable autotune.txt next to the run data, or into `path <dir>` when given. Manual --solver blocksize / --solver subgrid always win (that axis is frozen). Disabled when both axes are given explicitly, or with --jit nocache (nothing to persist into). The proxy is not the runtime: use --benchmark/--harness for end-to-end numbers. Keywords stop at the next dash-prefixed flag.\n`blocks` takes a run of positive integers (optionally comma-separated) and ends at the next keyword or flag, so `--autotune blocks 128 256 warmup 5 reps 20` parses as intended (warmup/reps are NOT candidate block sizes).",
          .examples = "--autotune (enable with the default candidates: blocks 128 256 512 1024)\n--autotune blocks 128 512 warmup 20 reps 50\n--autotune off (disable tuning; the current block size / subgrids stay)\n--autotune force (re-sweep even if a cached result exists, and replace it)\n--autotune path baselines (write the report to baselines/autotune.txt)",
           .sub_rows = "off / on	Disable / enable tuning — the default is OFF (flag present = on)\nforce	Ignore any cached result, re-run the sweep, and overwrite the cache (implies on)\nblocks <b> ...	Candidate block sizes to sweep (default 128 256 512 1024)\nwarmup <n>	Launches discarded before timing, per kernel (default 10)\nreps <n>	Timed launches per candidate; the median wins (default 30)\npath <dir>	Directory for the autotune.txt report (default: the run's --path)" },

        // Headless analysis tooling (documentation-only: keyword blocks)
        // These are parsed by dedicated code in system_initialization.cpp (each
        // flag may repeat) and driven by the SimulationSession's AnalysisEngine;
        // they have no single scalar value, so they are documented here only.
        { .cli_key = "--trackPoint",
          .display_name = "Track a pixel over time",
          .tooltip = "Record one pixel's /z//Re/Im/arg series and its FFT/peak spectrum, then write CSVs",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> <col> <row> tagname <label> [fft] [window <n>] [comp <c>] [peak <thr>] [maxtracks <n>] [tol <1/ps>] [gap <n>] [out <suffix>]",
          .details = "Headless analogue of the GUI's Time Evolution window. Samples the complex value at (col,row) of <matrix> each output cadence and, when `fft` is given, recomputes the magnitude spectrum, detected peaks and their frequency-continuation tracks. Writes <outputPath>/analysis/<matrix>_<tag>_series.csv, _spectrum.csv and _peaks.csv. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackPoint Psi+ 100 50 tagname center fft window 2048 comp abs peak 0.05\n--trackPoint psi 0 0 tagname origin\n--trackCut Psi+ 0 40 tagname vertical sfft tfft window 256",
          .sub_rows = "tagname <label>	Output-series label (file component)\nfft	Enable the spectral analysis (spectrum + peaks + tracks)\nwindow <n>	Samples shown / FFT'd (default 1024)\ncomp <c>	Primary component: abs / abs2 / re / im / arg / z (default abs)\npeak <thr>	Peak-detection threshold, relative to the spectrum maximum (default 0.05)\nmaxtracks <n>	Per-point track cap (default 8)\ntol <1/ps>	Frequency-continuation window; 0 = auto-seed 2.5·df (default 0)\ngap <n>	Frames a track survives unmatched before dropping (default 6)\nout <suffix>	CSV filename suffix (default point)" },

        { .cli_key = "--trackCut",
          .display_name = "Track a line cut (kymograph)",
          .tooltip = "Record one line cut over time and compute its k-space / f-space FFT, then write CSVs",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> <axis x/y> <index> tagname <label> [sfft] [tfft] [window <n>] [comp <c>] [track] [out <suffix>]",
          .details = "Headless analogue of the GUI's Kymograph window. Samples the line cut of <matrix> each output cadence; the positional axis is <x> (fixed column, vary Y — a vertical cut) or <y> (fixed row, vary X — a horizontal cut), with index = the row/column. 0/1 and row/col are accepted as legacy aliases. `comp` selects the recorded quantity for BOTH `_kymograph.csv` and the FFTs: abs (|z|), abs2 (|z|^2), re, im, arg. `sfft` computes the spatial FFT of each frame (k-space kymograph) and `tfft` the temporal FFT of each column (spectrogram). Writes <outputPath>/analysis/<matrix>_<tag>_kymograph.csv, _kfft.csv and _tfft.csv. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackCut Psi+ x 40 tagname vcut sfft tfft window 256\n--trackCut n+ y 64 tagname row64 tfft comp abs2",
          .sub_rows = "tagname <label>	Output-series label (file component)\nsfft	Compute the spatial FFT of each frame (k-space)\ntfft	Compute the temporal FFT of each column (spectrogram)\nwindow <n>	Frames shown / FFT'd (default 256)\ncomp <c>	Recorded component: abs / abs2 / re / im / arg (default abs)\ntrack	Record the argmax position per frame (GUI only; the headless CSVs always contain the full cut)\nout <suffix>	CSV filename suffix (default cut)" },

        { .cli_key = "--matrixStats",
          .display_name = "Matrix summary statistics",
          .tooltip = "Record per-matrix max/mean stats sampled from the host mirror",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> tagname <label> [every <n>] [out <suffix>]",
          .details = "Headless analogue of the GUI's Overview matrix readout. Scans <matrix> (strided) each cadence and records max /z/, max /z/², the Re/Im ranges and mean /z/. Writes <outputPath>/analysis/<matrix>_<tag>_stats.csv. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--matrixStats Psi+ tagname wf every 2\n--matrixStats pump+ tagname pump",
          .sub_rows = "tagname <label>	Output-series label (file component)\nevery <n>	Sample every Nth output-cadence hit (default 2)\nout <suffix>	CSV filename suffix (default stats)" },

        { .cli_key = "--trackTopology",
          .display_name = "Topological charge / vortex tracker",
          .tooltip = "Track phase windings and vortices each cadence and write CSVs",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> tagname <label> [center <cx> <cy>] [radius <r>] [min_radius <n>] [threshold <t>] [comp <c>] [every <n>] [out <suffix>]",
          .details = "Headless topological tracker: each cadence locate phase singularities (vortices) in the complex <matrix>, sum their charges and record the winding number of the region loop. Writes <outputPath>/analysis/<matrix>_<tag>_topology.csv (time_ps, total_charge, vortex_count, winding) and <matrix>_<tag>_vortices.csv (time_ps, track, x, y, charge).\ntotal_charge is the sum of the charges of the vortices KEPT in the region; winding is the independent contour integral around the region loop. They normally agree, but differ where a pair straddles the loop or a core is unresolved - which is exactly what the two columns are for. The `track` column is the continuity track id (1-based within this tracker), so consecutive rows of one core share an id. center/radius (radius > 0) restrict the tracked region and select the winding loop; center accepts signed mum values; min_radius excludes singularities near the boundary; threshold rejects candidates whose min corner amplitude is >= it. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackTopology Psi+ tagname wf\n--trackTopology Psi+ tagname core center 0 0 radius 20 min_radius 2\n--trackTopology Psi+ tagname shifted center -4.0 -2.5 radius 8",
          .sub_rows = "tagname <label>	Output-series label (file component)\ncenter <cx> <cy>	Region centre (default: grid centre)\nradius <r>	Region radius and winding loop (0 = whole grid)\nmin_radius <n>	Exclude singularities within N cells of the boundary (default 1)\nthreshold <t>	Min corner amplitude to keep a candidate (default 0.1; <=0 disables)\ndip <x>	Reject a core unless it dips below this fraction of its surrounding amplitude (0 = off)\nlocalmin <on|off>	Require the core to be a local amplitude minimum (default on)\ncomp <c>	Processing before winding: complex / abs / abs2 / re / im / arg (default complex)\nevery <n>	Sample every Nth output-cadence hit (default 1)\nout <suffix>	CSV filename suffix (default topology)" },

        { .cli_key = "--trackMode",
          .display_name = "Mode projection over time",
          .tooltip = "Project a matrix onto a reference mode each cadence and write the overlap CSV",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> reference <file> tagname <label> [comp <c>] [every <n>] [out <suffix>]",
          .details = "Headless mode-projection tracker: each cadence compute the overlap <matrix|reference> against a reference mode loaded from a PHOENIX matrix file, and record its real/imaginary parts, magnitude, phase and population |overlap|^2. Writes <outputPath>/analysis/<matrix>_<tag>_mode.csv with columns time_ps, overlap_re, overlap_im, abs, phase, population. `comp` transforms the STATE field before the projection (the reference is used as loaded): abs -> <|psi||ref>, abs2 -> <|psi|^2|ref>, re -> <Re psi|ref>, im -> <Im psi|ref>; the default is abs. A real transform makes overlap_im/phase trivial (0 or pi), which is expected. The reference is resampled to the run grid when its dimensions differ. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackMode Psi+ reference ground_state.txt tagname gs\n--trackMode Psi+ reference modes/ground.npy tagname gs comp abs2",
          .sub_rows = "reference <file>	PHOENIX matrix file holding the reference mode\ntagname <label>	Output-series label (file component)\ncomp <c>	State transform before projection: abs / abs2 / re / im (default abs)\nevery <n>	Sample every Nth output-cadence hit (default 1)\nout <suffix>	CSV filename suffix (default mode)" },

        // A RUN DIRECTIVE, not a solver parameter: it is consumed by
        // applyProjectDirective() (phoenix_cli.cpp) BEFORE the argv is parsed into
        // a SystemParameters, so it never reaches the registry's setter path. It
        // is still documented here so --help explains it. launch_directive keeps
        // it out of the GUI Parameters window (there is nothing to edit); cli_arg
        // keeps it in --help. Deliberately no get/set.
        { .cli_key = "--project",
          .display_name = "Project persistence",
          .tooltip = "Import (resume/replay) or export a .phoenix project saved by another PHOENIX run",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
           .arg_signature = "import <file.phoenix> [resume / replay] [exclude <selectors> ...]\nexport [<path>] [profile config-only / config+state / full]\nnone",
           .details = "One verb for project persistence, handled before normal parameter parsing.\nimport <file> — start a run FROM a saved .phoenix: the project's config.runstring is PREPENDED to the argv so everything else on the command line takes precedence (CLI > loaded file > defaults). The loaded config's --path is dropped so a ported/cluster project never writes to the machine it was saved on. Modes: resume (default) restores the clock/RNG/matrices and continues (bit-exact for Philox); replay ignores saved state/matrices and recomputes from t=0 using the config (+embedded timeline). exclude list: matrices, state, params, layout, snapshots. A saved project is always opened with a compatible schema: OLDER projects load fine, NEWER ones are refused, and a precision/grid mismatch is interpolated with a notice (physical equivalence, not bit-exact).\nexport [<path>] — at end-of-run (or on stop) write the finished run as a .phoenix to <path> (default <--path>/<name>.phoenix, profile config+state... full). The full profile also embeds layout/snapshots/timeline when the GUI provides them.\nnone — suppress the end-of-run write. Since this release the headless default is ALREADY no-export (a project is written only when asked), so `none` is the explicit spelling for scripts and for overriding an export configured elsewhere. It is never `--no-project`.",
           .examples = "--project import run.phoenix (resume from the saved state)\n--project import run.phoenix replay (recompute from t=0)\n--project import run.phoenix --tmax 2000 (the CLI tmax wins over the saved one)\n--project import run.phoenix exclude matrices (keep the saved clock, restart the wavefunctions)\n--project export data/out.phoenix profile full (write a complete archive at the end)\n--project export (write the default <--path>/<name>.phoenix, full profile)\n--project none (write no .phoenix; the default headless behaviour)",
           .sub_rows = "import	Start a run from a project: prepend its config.runstring (CLI wins), then restore state/matrices\nresume	Restore clock + RNG + matrices and continue (default)\nreplay	Drop state + matrices, rebuild the run from config (+timeline) at t=0\nexclude <sel>	Skip a member on import: matrices, state (clock/RNG), params (config), layout, snapshots\nexport	At end-of-run (or on stop) write the finished run as a project\nprofile <p>	Export profile: config-only, config+state, or full (default full)\nnone	Suppress the end-of-run write (the default; a project is written only on `export` or the GUI toggle)" },

        { .cli_key = "--filehandler",
          .display_name = "File I/O worker config",
          .tooltip = "Async matrix-reader pool size + history-frame cache budget (threads / lru)",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[threads <n>] [lru <bytes/suffix>]",
          .details = "Configures the FileHandler's asynchronous matrix-READ side — the small pool the GUI's History viewer browses through so frame loading never blocks the UI thread. It is deliberately separate from the write workers: a write burst can saturate them, and a UI read queued behind megabytes of pending writes would be worse than the synchronous load it replaces. Both knobs are startup configuration. `threads` is the read-pool size (default 2; disk and the text parser, not cores, are the limit). `lru` is the byte budget for the in-memory frame cache (default 2 GB); values accept a K/M/G suffix, e.g. 512mb or 2g. The read threads are spawned lazily on the first request, so a headless run never creates them. Keywords stop at the next dash-prefixed flag.",
          .examples = "--filehandler threads 4 lru 1g\n--filehandler lru 4G\n--filehandler threads 8",
          .sub_rows = "threads <n>	Read-pool worker threads for matrix loads (default 2)\nlru <size>	History-frame cache budget, e.g. 512mb, 1g, 2G (default 2 GB)" },

        // A launch directive, not configuration: it says how the process was
        // started, not what is simulated, so toRunstring() deliberately never
        // emits it and a relaunched run is unaffected by it. `launch_directive`
        // is what keeps it out of the GUI Parameters window, since Setup mode
        // otherwise surfaces every descriptor that has a setter, and this one
        // needs a setter for -start to parse.
        { .cli_key = "-start",
          .display_name = "Start immediately",
          .tooltip = "Skip the launcher/setup workspace and construct the solver straight from the parsed command line.",
          .category = ParamCategory::Modes,
          .type = ParamType::Bool,
          .runtime_updatable = false,
          .get = getB( &S::start_immediately ),
          .set = setB( &S::start_immediately ),
          .requires_restart = true,
          .launch_directive = true,
          .is_flag = true,
          .arg_signature = "no arguments" },

        // Structural (runtime_updatable = false)
        { .cli_key = "--N",
          .display_name = "Grid size",
          .tooltip = "Grid dimensions Nx x Ny",
          .category = ParamCategory::Numerics,
          .type = ParamType::Real,
          .requires_restart = true,
          .structural = true,
          .aliases = "gridsize",
          .arg_signature = "<int> <int>",
          .details = "Grid dimensions (Nx x Ny). Together with --L this fixes the spacing: the N points span -L/2 : +L/2 inclusively, so dx = L_x/(Nx-1) and dy = Ly/(Ny-1). Both dimensions must exceed 1 and be divisible by the requested subgrid layout and by the kernel block size used by the reduction kernels.",
          .examples = "--N 100 100 (sets the grid to 100x100)\n--N 500 1000 (sets the grid to 500x1000)",
          .default_fn = []( S& s ) { return std::to_string( s.p.N_c ) + " " + std::to_string( s.p.N_r ); } },

        { .cli_key = "--L",
          .display_name = "System size",
          .tooltip = "System size in x and y",
          .category = ParamCategory::Physics,
          .type = ParamType::Real,
          .requires_restart = true,
          .structural = true,
          .aliases = "gridlength xmax",
          .arg_signature = "<double> <double>",
          .unit = "mum",
          .details = "System size in x and y direction. For a given L, the grid spans -L/2 : +L/2 INCLUSIVELY over N points, so the finite-difference spacing is dx = L/(N-1), not L/N. This matters for every resolution, energy and stability estimate (the magic timestep 0.5*dx*dy is computed from it: e.g. 0.0222, not 0.0217, for the default grid). A zero (reflecting) wall sits one halo ring outside the nominal L/2 edge, so the effective cavity is L + 2*halo*dx.",
          .examples = "--L 1 1 (sets the system size to 1x1 mum)\n--L 20 20 --N 512 512 (dx = 20/511 mum)",
          .default_fn = []( S& s ) { return "x: " + std::to_string( s.p.L_x ) + " y: " + std::to_string( s.p.L_y ); } },

        { .cli_key = "--boundary",
          .display_name = "Boundary conditions",
          .tooltip = "Per-axis boundary: zero (reflecting wall), periodic, or absorber <coefficient>; one spec applies to both axes",
          .category = ParamCategory::Numerics,
          .type = ParamType::String,
          .requires_restart = true,
          .structural = true,
          .arg_signature = "<spec> [<spec>]   with spec = zero | periodic | absorber <coefficient>",
          .details = "Boundary condition for the x and y axes. Give ONE spec to apply it to both axes, or TWO specs (x then y).\n  zero             reflecting Dirichlet wall. Implemented with fixed zero ghost cells on the sequential single-subgrid path, so it is norm-conserving (the historical halo update leaked ~14 % of the norm per wall hit; that is fixed). In fused mode and in multi-subgrid layouts the halo is still exchanged progressively, so a zero wall can absorb a small amount there.\n  periodic         wrap-around.\n  absorber <c>     partially absorbing (impedance/Robin) wall, c in [0, 1]. The ghost cell is (1 - c) times the boundary-adjacent interior value and is held fixed for the step. c = 0 is a Neumann mirror and c = 1 a Dirichlet mirror (both lossless); intermediate values are lossy, with the strongest one-cell absorption around c = 0.25. This is a single-cell impedance boundary, not a volumetric sponge layer; use zero/periodic when you need exact conservation. Absorber axes disable plan batching.\nDefaults: zero on both axes. The effective cavity of a zero wall lies one halo ring outside the nominal domain (L + 2*halo*dx), which is why zero-boundary mode energies differ slightly from the naive L-box estimate. A periodic or absorber axis disables plan batching (the halo must be refreshed every step).",
          .examples = "--boundary periodic (periodic on both axes)\n--boundary zero (reflecting on both axes; the default)\n--boundary periodic zero (periodic x, reflecting y)\n--boundary absorber 0.25 zero (lossy x wall, reflecting y)\n--boundary absorber 0.25 absorber 1.0 (lossy x, Dirichlet mirror y)\n--boundary absorber 0.25 (lossy on both axes)",
          .default_fn = []( S& s ) {
              if ( s.p.boundary_x.kind == s.p.boundary_y.kind && s.p.boundary_x.absorber == s.p.boundary_y.absorber )
                  return formatBoundarySpec( s.p.boundary_x );
              return formatBoundarySpec( s.p.boundary_x ) + " " + formatBoundarySpec( s.p.boundary_y );
          } },

        { .cli_key = "--envelope",
          .display_name = "Envelope slot",
          .tooltip = "Configure a declared envelope slot (see the envelope syntax above)",
          .category = ParamCategory::Envelope,
          .type = ParamType::String,
          .arg_signature = "<slot> <envelope arguments>",
          .details = "Sets the value of one envelope slot declared by the active system (its `-- Envelopes --` section). The first token is the slot name; the rest are the envelope arguments (amplitude, behaviour and optional named keywords — see the envelope syntax entry above). A slot may be given more than once to stack components. An undeclared slot name is an error.",
          .examples = "--envelope pulse 1 add width 10 10\n--envelope pump 0.5 add width 5 5 time cos 100 20 0.05\n--envelope initial_state 0.1 add width 7 7" },

    };

    return registry;
}

// System-derived descriptors.

namespace detail {

/**
 * @brief Stable storage for the strings owned by runtime-generated descriptors.
 * ParameterDescriptor stores `const char*`; system descriptors are synthesized
 * from the document, so their strings must outlive the descriptors. A deque
 * never invalidates references to existing elements on push_back.
 */
inline const char* intern( const std::string& s ) {
    static std::deque<std::string> pool;
    pool.push_back( s );
    return pool.back().c_str();
}

} // namespace detail

/**
 * @brief Map a declared system parameter type onto the registry's CLI/editor type.
 * The system grammar has no integer kind, so numeric declarations are reals.
 */
inline ParamType paramTypeForDecl( const System::ParameterDecl& d ) {
    switch ( d.type.kind ) {
        case System::ScalarKind::Bool:   return ParamType::Bool;
        case System::ScalarKind::String: return ParamType::String;
        case System::ScalarKind::Numeric:
        default:                         return ParamType::Real;
    }
}

/**
 * @brief One descriptor per declared (non-derived) system parameter. `get`/`set` route
 * through the generic store on SystemParameters (`system_values`), the single
 * store the kernels resolve their scalars from; a set re-evaluates the derived
 * formulas.
 */
inline std::vector<ParameterDescriptor> systemParameters( const System::SystemDocument& doc ) {
    std::vector<ParameterDescriptor> out;
    out.reserve( doc.params.size() );
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( d.derived_formula ) continue; // computed at startup, not user-set

        const std::string name = d.name;
        ParameterDescriptor p;
        p.cli_key = detail::intern( name );
        p.display_name = detail::intern( name );
        // The `.system` declaration may carry a `description "..."`; fall back to
        // the generic label when it does not.
        p.tooltip = detail::intern( !d.description.empty()
                                        ? d.description
                                        : ( "System parameter '" + name + "'" +
                                            ( d.unit.empty() ? std::string() : " [" + d.unit + "]" ) ) );
        if ( !d.description.empty() ) p.details = detail::intern( d.description );
        if ( !d.examples.empty() ) {
            std::string joined;
            for ( std::size_t i = 0; i < d.examples.size(); ++i )
                joined += ( i ? "\n" : "" ) + d.examples[i];
            p.examples = detail::intern( joined );
        }
        p.category = ParamCategory::System;
        p.type = paramTypeForDecl( d );
        p.runtime_updatable = d.live;
        p.requires_restart = d.restart;
        p.structural = d.structural;
        p.system_scoped = true;
        p.arg_signature = paramTypeName( p.type );
        if ( d.range ) {
            if ( std::isfinite( d.range->min ) ) p.min = Type::real( d.range->min );
            if ( std::isfinite( d.range->max ) ) p.max = Type::real( d.range->max );
            // Per-parameter drag sensitivity: 0.2% of a finite span per pixel.
            // Open ranges keep step == 0 so the widget falls back to the live
            // value's order of magnitude (which adapts as the value is dragged).
            if ( std::isfinite( d.range->min ) && std::isfinite( d.range->max ) ) {
                const double span = d.range->max - d.range->min;
                if ( span > 0.0 ) p.step = Type::real( span * 0.002 );
            }
        }
        if ( !d.set.empty() ) {
            std::string joined;
            for ( std::size_t i = 0; i < d.set.size(); ++i )
                joined += ( i ? " " : "" ) + d.set[i];
            p.choices = detail::intern( joined );
        }
        if ( !d.unit.empty() ) p.unit = detail::intern( d.unit );
        // Fallback default (the live getter wins in --help), and the metadata a
        // host test asserts the declared defaults against.
        p.default_text = detail::intern( d.default_text );
        p.get = [name]( SystemParameters& s ) { return s.systemValue( name ); };
        p.set = [name]( SystemParameters& s, const ParamValue& v ) { s.setSystemValue( name, v ); };
        out.push_back( std::move( p ) );
    }
    return out;
}

/**
 * @brief The full registry: built-in general descriptors + the active system's
 * parameters. Rebuilt whenever the active document changes (startup selection;
 * a relaunch or GUI candidate construction with the same system is a no-op).
 */
inline const std::vector<ParameterDescriptor>& all() {
    static std::vector<ParameterDescriptor> registry;
    static int built_version = -1;
    const int version = System::activeSystemVersion();
    if ( version != built_version ) {
        registry = generalParameters();
        std::vector<ParameterDescriptor> sys = systemParameters( System::activeDocument() );
        registry.insert( registry.end(), std::make_move_iterator( sys.begin() ),
                         std::make_move_iterator( sys.end() ) );
        built_version = version;
    }
    return registry;
}

/** @brief Look up a descriptor by its canonical CLI key (first match). */
inline const ParameterDescriptor* findParameter( const char* cli_key ) {
    if ( !cli_key ) return nullptr;
    for ( const auto& d : all() )
        if ( d.cli_key && std::strcmp( d.cli_key, cli_key ) == 0 ) return &d;
    return nullptr;
}

/**
 * @brief Apply every registry parameter whose CLI key/alias is present in argv, via the
 * descriptor setters (single source of truth for CLI parsing — used by startup
 * init(), config load, and any argv-like source). Single-value args and flags
 * are applied; multi-value args (--rkvdt, --historyMatrix, ...) are skipped and
 * must be handled by the caller. `include_restart_required` is true at startup
 * (scheme/device are set from the CLI) and false for live config loads.
 */
inline int applyParametersFromArgv( SystemParameters& sys, int argc, char** argv,
                                    bool include_restart_required ) {
    int applied = 0;

    // --backend must be applied FIRST, before the generic pass: other setters
    // validate against it (--rngEngine rejects an engine the chosen backend
    // cannot build), and the registry's declaration order would otherwise decide
    // whether they see the requested backend or the default. Applying it twice
    // is harmless — the setter is idempotent — so the loop below need not skip it.
    const auto apply_one = [&]( const ParameterDescriptor& d, const std::string& key ) {
        const int idx = CLIO::findInArgvLast( std::vector<std::string>{ key }, argc, argv, "--" );
        if ( idx == -1 || idx + 1 >= argc ) return;
        try {
            if ( d.unit_dim >= 0 && d.type == ParamType::Real )
                d.set( sys, ParamValue{ sys.parseQuantityArg( argv[idx + 1], (Units::Dim)d.unit_dim,
                                                               d.cli_key ? d.cli_key : key ) } );
            else
                d.set( sys, parseParamValue( d.type, argv[idx + 1] ) );
        } catch ( const std::exception& ex ) {
            if ( d.unit_dim >= 0 ) PHOENIX::print::error( std::string( "Invalid value for --" ) + key + ": " + ex.what() );
        }
    };
    for ( const auto& d : all() )
        if ( d.set && d.cli_key && std::string( d.cli_key ) == "--backend" ) {
            if ( !d.requires_restart || include_restart_required ) apply_one( d, "backend" );
            break;
        }

    for ( const auto& d : all() ) {
        if ( !d.set || d.multi_value ) continue;
        // System parameters are set through `--system <name> <param> <value>`
        // (SystemParameters::applySystemParameterValues), never as top-level
        // flags, so the generic pass must not look for them.
        if ( d.system_scoped ) continue;
        // GUI-only composite keys (the --history* sub-fields, --imagTimeEnabled)
        // carry a setter for the editor/timeline but are not top-level CLI flags;
        // their real CLI form is a keyword block (see --historyMatrix).
        if ( !d.cli_arg ) continue;
        if ( d.requires_restart && !include_restart_required ) continue;

        // Registry keys carry leading dashes; argv matching uses the bare name so
        // the prefix is applied exactly once ("--tmax", single-dash flags).
        std::vector<std::string> keys;
        {
            std::string bare_k = d.cli_key ? d.cli_key : "";
            while ( !bare_k.empty() && bare_k[0] == '-' ) bare_k.erase( bare_k.begin() );
            keys.push_back( bare_k );
            if ( d.aliases ) {
                std::istringstream iss( d.aliases );
                std::string a;
                while ( iss >> a ) {
                    while ( !a.empty() && a[0] == '-' ) a.erase( a.begin() );
                    keys.push_back( a );
                }
            }
        }
        const std::string prefix = d.is_flag ? "-" : "--";
        // Last match: an explicit CLI token overrides an earlier one (the
        // imported `.phoenix` runstring is prepended as the base).
        const int idx = CLIO::findInArgvLast( keys, argc, argv, prefix );
        if ( idx == -1 ) continue;

        if ( d.is_flag ) {
            d.set( sys, ParamValue{ true } );
        } else {
            if ( idx + 1 >= argc ) continue;
            try {
                if ( d.unit_dim >= 0 && d.type == ParamType::Real )
                    d.set( sys, ParamValue{ sys.parseQuantityArg( argv[idx + 1], (Units::Dim)d.unit_dim,
                                                                   d.cli_key ? d.cli_key : "") } );
                else
                    d.set( sys, parseParamValue( d.type, argv[idx + 1] ) );
            } catch ( const std::exception& ex ) {
                // A unit error is a hard failure: never silently keep the default.
                if ( d.unit_dim >= 0 )
                    throw std::runtime_error( std::string( "Invalid value for " )
                                              + ( d.cli_key ? d.cli_key : std::string( "?" ) ) + ": " + ex.what() );
                continue; // unparseable value — leave the default in place
            }
        }
        ++applied;
    }
    return applied;
}

} // namespace ParameterRegistry

} // namespace PHOENIX

