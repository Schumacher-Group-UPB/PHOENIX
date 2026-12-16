/**
 * @file parameter_registry.cpp
 * @brief The built-in descriptor table, the system-descriptor synthesis, and the argv pass of the parameter registry.
 */

#include "system/parameter_registry.hpp"
#include "system/zone_edit.hpp"

#include <cmath>
#include <cstring>
#include <deque>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <variant>

#include "backend/backend.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"
#ifdef _OPENMP
#include <omp.h>
#endif

namespace PHOENIX {

namespace {

/**
 * @brief Alias for the raw kernel-parameter struct whose members the table edits.
 */
using K = SystemParameters::KernelParameters;

/**
 * @brief Getter factory over a real KernelParameters field.
 * @param[in] m [Type::real K::*] Member to read.
 * @return [auto] Callable returning the member as a ParamValue.
 */
inline auto getK( Type::real K::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.p.*m }; }; }
/**
 * @brief Setter factory over a real KernelParameters field.
 * @param[in] m [Type::real K::*] Member to write.
 * @return [auto] Callable storing a real ParamValue into the member.
 */
inline auto setK( Type::real K::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.p.*m = std::get<Type::real>( v ); }; }
/**
 * @brief Getter factory over a real SystemParameters field.
 * @param[in] m [Type::real SystemParameters::*] Member to read.
 * @return [auto] Callable returning the member as a ParamValue.
 */
inline auto getS( Type::real SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
/**
 * @brief Setter factory over a real SystemParameters field.
 * @param[in] m [Type::real SystemParameters::*] Member to write.
 * @return [auto] Callable storing a real ParamValue into the member.
 */
inline auto setS( Type::real SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<Type::real>( v ); }; }
/**
 * @brief Getter factory over an unsigned SystemParameters field, exposed as an int.
 * @param[in] m [Type::uint32 SystemParameters::*] Member to read.
 * @return [auto] Callable returning the member as an int ParamValue.
 */
inline auto getU( Type::uint32 SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ (int)( s.*m ) }; }; }
/**
 * @brief Setter factory over an unsigned SystemParameters field, fed from an int.
 * @param[in] m [Type::uint32 SystemParameters::*] Member to write.
 * @return [auto] Callable storing an int ParamValue into the member.
 */
inline auto setU( Type::uint32 SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = (Type::uint32)std::get<int>( v ); }; }
/**
 * @brief Getter factory over an int SystemParameters field.
 * @param[in] m [int SystemParameters::*] Member to read.
 * @return [auto] Callable returning the member as a ParamValue.
 */
inline auto getI( int SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
/**
 * @brief Setter factory over an int SystemParameters field.
 * @param[in] m [int SystemParameters::*] Member to write.
 * @return [auto] Callable storing an int ParamValue into the member.
 */
inline auto setI( int SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<int>( v ); }; }
/**
 * @brief Getter factory over a bool SystemParameters field.
 * @param[in] m [bool SystemParameters::*] Member to read.
 * @return [auto] Callable returning the member as a ParamValue.
 */
inline auto getB( bool SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
/**
 * @brief Setter factory over a bool SystemParameters field.
 * @param[in] m [bool SystemParameters::*] Member to write.
 * @return [auto] Callable storing a bool ParamValue into the member.
 */
inline auto setB( bool SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<bool>( v ); }; }
/**
 * @brief Getter factory over a std::string SystemParameters field.
 * @param[in] m [std::string SystemParameters::*] Member to read.
 * @return [auto] Callable returning the member as a ParamValue.
 */
inline auto getSt( std::string SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
/**
 * @brief Setter factory over a std::string SystemParameters field.
 * @param[in] m [std::string SystemParameters::*] Member to write.
 * @return [auto] Callable storing a string ParamValue into the member.
 */
inline auto setSt( std::string SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<std::string>( v ); }; }

/**
 * @brief Stable storage for the strings owned by runtime-generated descriptors.
 * ParameterDescriptor stores `const char*`; system descriptors are synthesized
 * from the document, so their strings must outlive the descriptors. A deque
 * never invalidates references to existing elements on push_back.
 * @param[in] s [const std::string&] String to keep alive.
 * @return [const char*] Pointer to the stored, NUL-terminated copy; valid for the process lifetime.
 */
inline const char* intern( const std::string& s ) {
    static std::deque<std::string> pool;
    pool.push_back( s );
    return pool.back().c_str();
}

/**
 * @brief Text form of a channel cadence: `inherit`, `never` or `<magnitude><unit>[ exactly]`.
 * @param[in] sch [const OutputSchedule&] Schedule that holds the channel.
 * @param[in] ch [OutputChannel] Channel to describe.
 * @return [std::string] Text that setChannelCadenceText() reads back.
 */
inline std::string channelCadenceText( const OutputSchedule& sch, OutputChannel ch ) {
    if ( !sch.isOverridden( ch ) ) return "inherit";
    const Cadence& c = sch.effective( ch );
    if ( !c.enabled ) return "never";
    return formatCadenceClause( c );
}

/**
 * @brief Applies a channel cadence text produced by channelCadenceText() or typed as `--output <channel> every ...` would be.
 * Text that does not parse leaves the channel unchanged.
 * @param[in,out] sch [OutputSchedule&] Schedule that holds the channel.
 * @param[in] ch [OutputChannel] Channel to set.
 * @param[in] text [const std::string&] `inherit`, `never` or a cadence clause.
 */
inline void setChannelCadenceText( OutputSchedule& sch, OutputChannel ch, const std::string& text ) {
    if ( text == "inherit" ) { sch.clear( ch ); return; }
    if ( text == "never" ) { sch.set( ch, Cadence{ 0.0, CadenceUnit::Seconds, false } ); return; }
    std::vector<std::string> words;
    std::istringstream       iss( text );
    for ( std::string w; iss >> w; ) words.push_back( w );
    std::vector<char*> argv;
    for ( auto& w : words ) argv.push_back( w.data() );
    bool    found = false;
    Cadence parsed{};
    PHOENIX::cli::parseCadenceClause( argv.data(), 0, (int)argv.size(), "--process", found, parsed );
    if ( found ) sch.set( ch, parsed );
}

/**
 * @brief Text form of a channel's `at` list, as `--process <channel> at ...` takes it.
 * @param[in] sch [const OutputSchedule&] Schedule that holds the channel.
 * @param[in] ch [OutputChannel] Channel to describe.
 * @return [std::string] `5ps 50%` style text, empty when the channel has no `at` list; setChannelAtText() reads it back.
 */
inline std::string channelAtText( const OutputSchedule& sch, OutputChannel ch ) {
    return formatAtTimes( sch.at[static_cast<std::size_t>( static_cast<int>( ch ) )] );
}

/**
 * @brief Applies an `at` list text typed in the GUI or produced by channelAtText().
 * An empty text clears the list, and a channel whose cadence was only disabled to make room for it inherits the global cadence again. Text that does not parse leaves the channel unchanged.
 * @param[in,out] sch [OutputSchedule&] Schedule that holds the channel.
 * @param[in] ch [OutputChannel] Channel to set.
 * @param[in] text [const std::string&] `at` list text; the word `at` may separate groups.
 */
inline void setChannelAtText( OutputSchedule& sch, OutputChannel ch, const std::string& text ) {
    std::vector<AtTime> times;
    if ( !PHOENIX::cli::parseAtText( text, times ) ) return;
    if ( times.empty() ) {
        sch.at[static_cast<std::size_t>( static_cast<int>( ch ) )].clear();
        if ( sch.isOverridden( ch ) && !sch.effective( ch ).enabled ) sch.clear( ch );
        return;
    }
    sch.setAt( ch, times );
}

/**
 * @brief Builds the registry row of one measurement channel's cadence.
 * @param[in] key [const char*] CLI key of the row, e.g. `--outputCadenceGui`.
 * @param[in] name [const char*] Display name.
 * @param[in] ch [OutputChannel] Channel the row edits.
 * @return [ParameterDescriptor] A string row (`inherit`, `never` or a cadence) for the Control window's cadence editor.
 */
inline ParameterDescriptor channelCadenceRow( const char* key, const char* name, OutputChannel ch ) {
    ParameterDescriptor d;
    d.cli_key           = key;
    d.display_name      = name;
    d.tooltip           = "Cadence of one output channel: inherit, never, or <X><unit> [exactly] (it | ps | walltime)";
    d.category          = ParamCategory::Output;
    d.type              = ParamType::String;
    d.runtime_updatable = true;
    d.get = [ch]( SystemParameters& s ) { return ParamValue{ channelCadenceText( s.output_schedule, ch ) }; };
    d.set = [ch]( SystemParameters& s, const ParamValue& v ) {
        setChannelCadenceText( s.output_schedule, ch, std::get<std::string>( v ) );
    };
    d.cli_arg        = false;
    d.arg_signature  = "inherit|never|<X><unit> [exactly]";
    return d;
}

/**
 * @brief Builds the registry row of one channel's `at` list.
 * @param[in] key [const char*] CLI key of the row, e.g. `--outputAtGui`.
 * @param[in] name [const char*] Display name.
 * @param[in] ch [OutputChannel] Channel the row edits.
 * @return [ParameterDescriptor] A string row (`<t>... [exactly]`, empty for none) for the Control window's `at` field.
 */
inline ParameterDescriptor channelAtRow( const char* key, const char* name, OutputChannel ch ) {
    ParameterDescriptor d;
    d.cli_key           = key;
    d.display_name      = name;
    d.tooltip           = "Explicit times of one output channel: <t>... [exactly], each in fs/ps/ns or % of the run (empty = none)";
    d.category          = ParamCategory::Output;
    d.type              = ParamType::String;
    d.runtime_updatable = true;
    d.get = [ch]( SystemParameters& s ) { return ParamValue{ channelAtText( s.output_schedule, ch ) }; };
    d.set = [ch]( SystemParameters& s, const ParamValue& v ) {
        setChannelAtText( s.output_schedule, ch, std::get<std::string>( v ) );
    };
    d.cli_arg        = false;
    d.arg_signature  = "<t>... [exactly]";
    return d;
}

/**
 * @brief Map a declared system parameter type onto the registry's CLI/editor type.
 * The system grammar has no integer kind, so numeric declarations are reals.
 * @param[in] d [const System::ParameterDecl&] Declared parameter.
 * @return [ParamType] Bool, String, or Real for every numeric kind.
 */
inline ParamType paramTypeForDecl( const System::ParameterDecl& d ) {
    switch ( d.type.kind ) {
        case System::ScalarKind::Bool:   return ParamType::Bool;
        case System::ScalarKind::String: return ParamType::String;
        case System::ScalarKind::Numeric:
        default:                         return ParamType::Real;
    }
}

}

namespace ParameterRegistry {

const std::vector<ParameterDescriptor>& generalParameters() {
    using K = SystemParameters::KernelParameters;
    using S = SystemParameters;

    static const std::vector<ParameterDescriptor> registry = {
        { .cli_key = "--help",
          .display_name = "Show help",
          .tooltip = "Print this command-line reference and exit; mode words and topics filter it",
          .category = ParamCategory::Misc,
          .type = ParamType::Bool,
          .is_flag = true,
          .aliases = "h",
          .arg_signature = "[verbose|markdown|json] [<topic> ...]",
          .details = "Prints the command-line reference and exits. Mode words may appear in any order next to the topics: `verbose` adds each option's long description, keyword table and examples (same as -hv); `markdown` renders GitHub-flavoured Markdown tables (same as -mk), and together with `verbose` adds one section per option; `json` prints the machine-readable registry, which is always complete (details, examples, keyword rows, ranges, defaults), so `verbose` makes no difference there. `markdown` and `json` cannot be combined.\nTopics filter the output: a section name (grid, time, solver, output, envelope, gui, ...), an option name without leading dashes (N, jit), or the active system (gpscalar) for its parameters. Matching is case-insensitive and accepts globs (* and ?). A section topic prints the whole section, an option topic only the matching options, and a topic that matches nothing prints close suggestions instead of the reference. With no topic every section prints.",
          .examples = "--help\n--help verbose\n--help solver\n--help time output\n--help envelope noise\n--help N\n--help jit\n--help markdown\n--help verbose markdown\n--help json\n--help gpscalar (the System section of the active system)" },

        { .cli_key = "--helpVerbose",
          .display_name = "Show detailed help",
          .tooltip = "Like --help, but with long descriptions and examples",
          .category = ParamCategory::Misc,
          .type = ParamType::Bool,
          .is_flag = true,
          .aliases = "hv",
          .arg_signature = "[markdown] [<topic> ...]",
          .details = "Same as `--help verbose`: prints each option's full description, keyword table and examples instead of the one-line summary. Accepts the same topics.",
          .examples = "--helpVerbose\n--helpVerbose benchmark" },

        { .cli_key = "--markdown",
          .display_name = "Markdown help",
          .tooltip = "Render the reference as Markdown tables (for documentation)",
          .category = ParamCategory::Misc,
          .type = ParamType::Bool,
          .is_flag = true,
          .aliases = "mk",
          .arg_signature = "[verbose] [<topic> ...]",
          .details = "Same as `--help markdown`: emits the reference as GitHub-flavoured Markdown tables instead of the aligned console layout. With `verbose` (or -hv) every option also gets its own section with the long description, keyword table and examples. Topics filter it the same way.",
          .examples = "--markdown\n--markdown verbose solver" },

        { .cli_key = "--system",
          .display_name = "System definition",
          .tooltip = "Select the system definition and set its parameters inline",
          .category = ParamCategory::System,
          .type = ParamType::String,
          .arg_signature = "<name|path> [<param> <value> ...]",
          .details = "Selects the system definition: a built-in name (gpscalar, gptetm, nlse2d) or a path to a .system file. The declared parameters may be set inline as <param> <value> pairs directly after the name, up to the next dash-prefixed flag. Use --help to list the selected system's parameters.\nA system document also declares its matrices, guards, envelopes and observables. Two consequences that are easy to trip over: a storage matrix guarded by a `& only_when`/`& init` condition (e.g. the reservoir n in gpscalar) is only ALLOCATED while its guard holds (a non-empty pump), so its file simply does not exist otherwise; and a real-valued matrix may be stored as complex, in which case a reader must plot np.real(n). `-- Observables --` entries are the only supported way to get a system-specific time series (name, reducer, expression, key scalar/analysis, every n); there is no generic energy tracker.\nObservable syntax, one per line of the `-- Observables --` section: `name : <reducer> <expression> & key scalar|analysis & every <n>`. `& every <n>` SUBSAMPLES the stats channel (every n-th stats tick, not every n-th solver step); `& key scalar` appends the series to the solver's scalar cache (scalar.txt, 6 significant digits) while `& key analysis` writes its own analysis CSV (10 significant digits). Example: `interaction : sum (g_c * cabs2(psi)) & key scalar & every 4`. Reducers: sum, mean, max, min, absmax, or field (alias none) which keeps the whole grid instead of one number (shown as a matrix in the GUI, every sample is written to analysis/observable_<name>_field_<t>ps.txt; `& key` is ignored). Besides the matrix, parameter and `cabs2`/`real`/`imag` helpers an expression offers `arg(z)` (phase), `atan2(y, x)` and the spatial derivatives `ddx(f)`, `ddy(f)`, `lap(f)` (central differences with the grid spacing L/(N-1); wrap on a periodic boundary, one-sided at a wall), e.g. `phase : field arg(in(psi))`, `curv : field lap(cabs2(in(psi)))`.",
          .examples = "--system gpscalar gamma_c 1.5 gamma_r 0.25\n--system ./my.system\n--system gptetm\n--system nlse2d g 2",
          .default_fn = []( S& s ) { return s.system_name; } },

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

        { .cli_key = "--name",
          .display_name = "Output name",
          .tooltip = "Prefix of every output file name",
          .category = ParamCategory::Files,
          .type = ParamType::String,
          .arg_signature = "<string>",
          .details = "Prefix prepended (with an underscore) to the names of the files PHOENIX writes into the working folder, e.g. `--name scan1` writes scan1_psi.txt instead of psi.txt. Empty by default.",
          .examples = "--name scan1" },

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
          .cli_arg = false,
          .arg_signature = "<int>",
          .details = "Number of significant digits used when writing text (.txt) output files; -1 is full precision. The GUI edits this field; the command-line spelling is `--process output precision <n>`.",
          .examples = "--process output precision 6\n--process output precision -1",
          .default_text = "-1" },

        { .cli_key = "--outputFileType",
          .display_name = "Output file type",
          .tooltip = "Output format: ash (phoenix), npy (numpy) or txt (text)",
          .category = ParamCategory::Files,
          .type = ParamType::String,
          .get = []( S& s ) { return ParamValue{ s.filehandler.outputFiletype }; },
          .cli_arg = false,
          .arg_signature = "<string>",
          .details = "The GUI edits this field; the command-line spelling is `--process output type <fmt>`. 'phoenix'/'ash', 'numpy'/'npy' and 'text'/'txt' are accepted; MATLAB is not supported.",
          .examples = "--process output type txt\n--process output type npy",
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

        { .cli_key = "--time",
          .display_name = "Simulation time",
          .tooltip = "End time, fixed step and optional piecewise timestep schedule",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .runtime_updatable = false,
          .multi_value = true,
          .arg_signature = "<END> [end|stop <END>] [step <DT>] [at <T> step <DT>]...",
          .unit = "ps",
          .unit_dim = (int)Units::Dim::Time,
          .details = "Sets the simulation end time and, optionally, the timestep schedule in one block. END is positional (the first bare value) or `end <END>`/`stop <END>`; END is the absolute stop time, approximate in the same way an output time is: the run stops at the first step at or past END, so the last step can end up to one dt beyond it (a `--time 30 step 0.02` run can report 30.02). `step <DT>` pins the fixed timestep. `at <T> step <DT>` is repeatable: at simulation time T the step becomes DT. Units are accepted on every time value (fs/ps/ns/us/ms/s). END may be omitted when at least one other clause is present, so `--time step 0.01` sets only the timestep. Multiple --time blocks: the last END/step wins; `at` entries accumulate. There is no start-time clause: PHOENIX always begins at t = 0. `--solver <scheme> adaptive` overrides the step per step; `step` then only seeds the first step.",
          .examples = "--time 1000\n--time 1ns\n--time 1000 step 0.01\n--time at 5ps step 0.005ps at 12ps step 0.02ps\n--time end 2ns step 1fs",
          .default_fn = []( S& s ) {
              std::string v = formatRealShort( s.t_max );
              if ( !s.do_overwrite_dt ) v += " step " + formatRealShort( s.p.dt );
              for ( const auto& [t, dt] : s.dt_schedule )
                  v += " at " + formatRealShort( t ) + " step " + formatRealShort( dt );
              return v;
          } },

        { .cli_key = "--tstep",
          .display_name = "\xCE\x94t",
          .tooltip = "Fixed timestep [ps]",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getK( &K::dt ),
          .set = setK( &K::dt ),
          .min = Type::real( 0 ),
          .kernel_member = &K::dt,
          .cli_arg = false,
          .arg_signature = "<double>",
          .unit = "ps",
          .unit_dim = (int)Units::Dim::Time,
          .details = "GUI/timeline representation of the fixed timestep. The command-line spelling is `--time ... step <DT>`.",
          .examples = "--time 1000 step 0.1" },

        { .cli_key = "--tmax",
          .display_name = "t_max",
          .tooltip = "Maximum simulation time [ps]",
          .category = ParamCategory::Time,
          .type = ParamType::Real,
          .runtime_updatable = true,
          .get = getS( &S::t_max ),
          .set = setS( &S::t_max ),
          .min = Type::real( 0 ),
          .cli_arg = false,
          .arg_signature = "<double>",
          .unit = "ps",
          .unit_dim = (int)Units::Dim::Time,
          .details = "GUI/timeline representation of the end time. The command-line spelling is `--time <END>`.",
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
          .details = "Loads a recorded change timeline: a JSON list of timed events (parameter edits, envelope changes, stop/pause markers) written by the GUI. Events fire when the simulation clock reaches `event_time + offset`; the same mechanism replays a GUI session headlessly. The optional `offset` is a time quantity (ps base; fs/ps/ns/us/ms/s accepted) and is added to every event time, useful for aligning a recording made from t = 0 with a run that starts later. Negative offsets fire events earlier; events before t = 0 are skipped. A project imported with `--project import` carries its embedded timeline automatically; an explicit --timeline wins.",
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
          .details = "GUI/timeline representation of the offset given on the command line as `--timeline <FILE> offset <OFFSET>`. The offset is added to every event time: an event recorded at 10 ps fires at 60 ps with offset 50. Negative values fire events earlier; events that would land before t = 0 are skipped.",
          .examples = "--timeline run.json offset 50\n--timeline run.json offset -5" },

        { .cli_key = "--fft",
          .display_name = "FFT filter",
          .tooltip = "Schedule the FFT mask filter",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .arg_signature = "[every <X>[unit]] [once]",
          .details = "Applies the FFT mask filter (and treats the FFT scratch as scheduled output) at the given cadence. The magnitude and unit are one token; time units (fs/ps/ns/us/ms/s) mean SIMULATION time (e.g. `10ps`, `0.1ns`, `1s`), `walltime` selects wall-clock (`every 0.5walltime`), and `it` is iterations. `exactly` is accepted for simulation-time cadences. Bare `--fft` enables it every iteration.\nThe mask is a RATE, not a one-off: it is multiplied into the spectrum once per due step, so after N applications the surviving amplitude is mask^N. `--fft every 5 it` over a long run therefore attenuates far more than one pass per 5 iterations suggests. Add `once` to apply it a single time and then disable the schedule. Off by default: a configured `& fft mask <matrix>` filter does nothing unless --fft is given.",
          .examples = "--fft\n--fft every 10it\n--fft every 0.5ps\n--fft every 0.1ns\n--fft every 10it once (apply the mask once, then stop)",
          .sub_rows = "every <X>[unit]	Apply the FFT filter every X units\nonce	Apply at the first due step only, then disable the filter\nit	Iterations (default)\nfs/ps/ns/us/ms/s	Simulation time (scaled to ps)\nwalltime	Wall-clock time (magnitude in seconds)",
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

        { .cli_key = "--fftOnce",
          .display_name = "FFT once",
          .tooltip = "Apply the --fft filter at the first due step only, then switch it off",
          .category = ParamCategory::Time,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.fft_cadence.once }; },
          .set = []( S& s, const ParamValue& v ) { s.fft_cadence.once = std::get<bool>( v ); },
          .cli_arg = false,
          .arg_signature = "no arguments" },

        { .cli_key = "--fftEnabled",
          .display_name = "FFT filter",
          .tooltip = "Whether the --fft mask filter runs at its cadence",
          .category = ParamCategory::Time,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.fft_cadence.enabled }; },
          .set = []( S& s, const ParamValue& v ) { s.fft_cadence.enabled = std::get<bool>( v ); },
          .cli_arg = false,
          .arg_signature = "no arguments" },

        channelCadenceRow( "--outputCadenceGui", "GUI cadence", OutputChannel::Gui ),
        channelCadenceRow( "--outputCadencePoints", "Points cadence", OutputChannel::Points ),
        channelCadenceRow( "--outputCadenceCuts", "Cuts cadence", OutputChannel::Cuts ),
        channelCadenceRow( "--outputCadenceStats", "Stats cadence", OutputChannel::Stats ),
        channelCadenceRow( "--outputCadenceHistory", "History cadence", OutputChannel::History ),
        channelCadenceRow( "--outputCadenceSeries", "Series cadence", OutputChannel::Series ),
        channelCadenceRow( "--outputCadenceStability", "Stability cadence", OutputChannel::Stability ),
        channelCadenceRow( "--outputCadenceSnapshot", "Snapshot cadence", OutputChannel::Snapshot ),
        channelAtRow( "--outputAtGui", "GUI at times", OutputChannel::Gui ),
        channelAtRow( "--outputAtPoints", "Points at times", OutputChannel::Points ),
        channelAtRow( "--outputAtCuts", "Cuts at times", OutputChannel::Cuts ),
        channelAtRow( "--outputAtStats", "Stats at times", OutputChannel::Stats ),
        channelAtRow( "--outputAtHistory", "History at times", OutputChannel::History ),
        channelAtRow( "--outputAtSeries", "Series at times", OutputChannel::Series ),
        channelAtRow( "--outputAtStability", "Stability at times", OutputChannel::Stability ),
        channelAtRow( "--outputAtSnapshot", "Snapshot at times", OutputChannel::Snapshot ),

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
          .details = "GUI/timeline representation of the adaptive error tolerance, a bound on the relative RMS error of one step, used both to propose the next dt and to accept or reject the step. The command-line spelling is now grouped: `--solver <scheme> adaptive tol <T>`. The default is 1e-4: loose values are cheap but can end a run in a completely different state while still looking healthy. The value actually in force is printed at startup.",
          .examples = "--solver DP45 adaptive tol 1e-4 (the default)\n--solver DP45 adaptive tol 1e-6 (converged reference run; several times slower)", },

        { .cli_key = "--dt-adaptive",
          .display_name = "\xCE\x94t schedule",
          .tooltip = "Piecewise timestep schedule (command line: `--time at <T> step <DT>`)",
          .category = ParamCategory::Time,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ encodeDtSchedule( s.dt_schedule ) }; },
          .set = []( S& s, const ParamValue& v ) { s.dt_schedule = decodeDtSchedule( std::get<std::string>( v ) ); },
          .multi_value = true,
          .cli_arg = false,
          .arg_signature = "<trigger> <dt> [<trigger> <dt> ...]",
          .details = "GUI/timeline representation of the schedule given on the command line as repeated `--time at <T> step <DT>` pairs. The GUI edits it as a `trigger,dt;trigger,dt` string.",
          .examples = "--time at 5ps step 0.005ps at 12ps step 0.02ps",
          .default_fn = []( S& s ) { return encodeDtSchedule( s.dt_schedule ); } },

        { .cli_key = "--outputExact",
          .display_name = "Output exactly",
          .tooltip = "Shorten one step to land exactly on each `ps` output time (the `exactly` keyword of `--process output every <X> ps exactly`).",
          .category = ParamCategory::Time,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.output_schedule.global.exact }; },
          .set = []( S& s, const ParamValue& v ) { s.output_schedule.global.exact = std::get<bool>( v ); },
          .cli_arg = false,
          .arg_signature = "no arguments",
          .details = "When on, the integrator shortens the step that would cross a `ps` output boundary so the run lands exactly on every output time (equivalent to adding the `exactly` keyword: `--process output every 1 ps exactly`). When off (default), output fires at the first step at or after the boundary, so ps output is only approximately on the requested interval. No effect on `it` or `s` cadences." },

        { .cli_key = "--solver",
          .display_name = "Solver",
          .tooltip = "Time-stepping scheme, execution mode, adaptive error control and launch shape",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .requires_restart = true,
          .structural = true,
          .multi_value = true,
          .arg_signature = "<scheme> [sequential|fused|auto] [adaptive [tol <T>] [min <dt>] [max <dt>]] [blocksize <N>] [subgrid <C> <R>] [tile <C> <R>] [batch <N>|auto|nobatch] [hamilton <5cell|9cell|9cell4th>]",
          .details = "Selects the time-stepping scheme (name matched case-insensitively), how its stage sequence is executed, its adaptive error control, and the kernel launch shape. Keywords after the scheme may appear in any order:\n'sequential' is the global-intermediate path; 'fused' (default) keeps the dependent Runge-Kutta stages local to each subgrid; 'auto' lets --autotune measure both and pick the faster (without --autotune it resolves to fused); 'adaptive' enables the embedded error estimate's variable timestep (only with adaptive solvers).\n'adaptive tol <T>' sets the relative RMS error tolerance of one step (default 1e-4, printed at startup); 'adaptive min <dt>' and 'adaptive max <dt>' set the timestep floor and ceiling (defaults 1e-4 ps and the scheme's stability bound 0.85 y_lim / omega_max capped at 3 ps). Giving tol/min/max implies 'adaptive'.\n'blocksize <N>' pins the kernel block size (threads per block). 'subgrid <C> <R>' splits the main grid into C x R subgrids (valid in both modes; both must divide the grid). 'tile <C> <R>' pins the fused-RK interior tile (fused/auto only). Omitted launch-shape values are chosen by the autotuner / shared-memory fit probe.\n'batch <N>' folds N fixed steps into one recorded plan (one GPU submission), amortizing the per-submission driver latency that otherwise dominates small/medium steps; 'batch auto' (default) picks the largest count up to the cap that divides the interval to the next output/FFT/timeline boundary, so the block count stays constant across an interval; 'batch nobatch' (or 'batch 0') disables batching. Batching never crosses a boundary and is disabled (with a one-time warning when an explicit batch was requested) for adaptive timestepping, stochastic regeneration, imaginary time, a dt schedule, a multi-subgrid layout, a periodic or absorbing boundary, a time-referencing kernel body, a moving/inline envelope, an operator-chain envelope and benchmarking. A change requires a restart.\n'hamilton <stencil>' selects the built-in 2D Laplacian used by the generic kernel names `hamilton_2d` / `derivative_stencil_2d`: 5cell (five-point, second order, default), 9cell (3x3 isotropic, second order) or 9cell4th (nine-cell plus, fourth order, radius 2). A system body that names a concrete stencil (e.g. derivative_stencil_2d_9cell_4th) pins that stencil and ignores this keyword. The choice is expanded into the kernel source by the DSL emitter, so it is part of the JIT cache key. Radius-2 stencils enlarge the halo (and the fused tile halo) by the extra rings.",
          .examples = "--solver RK4 sequential\n--solver rk4 (names are case-insensitive)\n--solver RK4 fused\n--solver RK4 auto --autotune\n--solver RK4 sequential blocksize 256 subgrid 2 2\n--solver DP45 fused adaptive tol 1e-6 min 1e-3 max 0.5\n--solver DP45 adaptive tol 1e-4\n--solver RK4 fused batch 32\n--solver RK4 fused batch nobatch\n--solver RK4 fused hamilton 9cell4th",
          .sub_rows = "sequential|seq	Global-intermediate path: one kernel per stage plus one per sum\nfused	Local Runge-Kutta stages: one tiled kernel per subgrid (default)\nauto	With --autotune, measure fused vs sequential and pick the faster\nadaptive	Variable timestep from the embedded error estimate\ntol <T>	Adaptive error tolerance (default 1e-4; implies adaptive)\nmin <dt>	Adaptive timestep floor in time units (default 1e-4 ps)\nmax <dt>	Adaptive timestep ceiling in time units (default: the scheme's stability bound, at most 3 ps)\nblocksize <N>	Kernel block size in threads (freezes the autotuner's block axis)\nsubgrid <C> <R>	Split the main grid into C x R subgrids (must divide the grid)\ntile <C> <R>	Fused-RK interior tile (fused/auto only)\nbatch <N>|auto|nobatch	Fixed steps folded into one recorded plan (default: auto)\nhamilton <5cell|9cell|9cell4th>	Built-in 2D Laplacian for hamilton_2d / derivative_stencil_2d",
          .default_fn = []( S& s ) { return s.toSolverClause(); } },

        { .cli_key = "--seed",
          .display_name = "Random seed",
          .tooltip = "Seed of the noise RNG. Changing it re-seeds the generator immediately; initial-state noise is NOT re-applied.",
          .category = ParamCategory::Solver,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getU( &S::random_seed ),
          .set = setU( &S::random_seed ),
          .min = Type::real( 0 ),
          .arg_signature = "<uint>",
          .details = "Seeds the random number generator of the time-dependent stochastic noise term (the `stochastic_amplitude` system parameter and `--noise`). The same seed on the same backend and engine reproduces the noise stream. It does not seed the initial-state noise of --initRandom, which takes its own optional seed.",
          .examples = "--seed 42\n--seed 42 --initRandom 0.1 42 (reproducible noise stream and initial state)",
          .default_text = "0" },

        { .cli_key = "--rngEngine",
          .display_name = "RNG engine",
          .tooltip = "Stochastic noise engine. 'philox' (counter-based, cross-backend reproducible) is the default and is available on every backend; 'curand' (native CUDA, legacy stream) only on CUDA. Switching restarts the noise stream from the current seed; initial-state noise is NOT re-applied. philox and curand are DIFFERENT streams by design, so equal seeds across the two engines do not reproduce each other - pick one for an ensemble.",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = getSt( &S::rng_engine ),
          .set = []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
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
          .tooltip = "Noise distribution, correlation length and RNG engine",
          .category = ParamCategory::Solver,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ s.noise_type }; },
          .arg_signature = "<gauss|random|perlin> [corr <length>] [engine <philox|curand>]",
          .details = "Groups the per-step stochastic noise settings (the amplitude itself is the system parameter `stochastic_amplitude`):\n  gauss   Gaussian white noise (default).\n  random  Uniform white noise.\n  perlin  Spatially correlated Gaussian: white noise convolved with a Gaussian of width `corr`. The resulting RMS grows with `corr` (it is not renormalised to the amplitude), so compare noise strengths by measuring them.\n  corr <length>    Correlation length for perlin, with an optional length unit (e.g. `0.5mum`).\n  engine <name>    RNG engine: philox (default, cross-backend) or curand (CUDA only).\nKeywords stop at the next dash-prefixed flag. An omitted `corr` keeps the current value (default 1 in base length units).",
          .examples = "--noise gauss\n--noise perlin corr 2.0\n--noise perlin corr 0.5mum engine philox",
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
          .details = "Number of host OpenMP threads used for host-side work, and (unless --jit workers overrides it) the default size of the kernel-compiler worker pool. Must be at least 1; 0 is rejected. The default leaves one core to the operating system: cores - 1.",
          .examples = "--threads 8",
          .default_fn = []( S& ) { return "cores-1 (" + std::to_string( cli::defaultOmpThreads() ) + " on this machine)"; } },

        { .cli_key = "--gpu",
          .display_name = "Device",
          .tooltip = "Device index for the selected compute backend (change requires restart)",
          .category = ParamCategory::Solver,
          .type = ParamType::Int,
          .runtime_updatable = true,
          .get = getI( &S::cuda_device ),
          .set = setI( &S::cuda_device ),
          .requires_restart = true,
          .gpu_only = true,
          .min = Type::real( 0 ),
          .arg_signature = "<int>",
          .details = "Zero-based index of the device the selected --backend runs on; `--list-devices` shows the indices. Vulkan ranks devices (discrete before integrated before CPU) and may map the requested index to a different one, which the startup report states.",
          .examples = "--gpu 1\n--backend vulkan --gpu 0",
          .default_text = "0" },

        { .cli_key = "--precision",
          .display_name = "Device precision ceiling",
          .tooltip = "Maximum element precision of the JIT kernels and device matrices",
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
          .choices = "fp16 fp32 fp64",
          .arg_signature = "<fp16|fp32|fp64>",
          .details = "Maximum element precision the JIT kernels and device matrices may use. The host side is always fp64 and converts at the matrix boundary; each DSL binding uses the highest declared type <= this ceiling (an 'always fp64' declaration stays fp64 regardless). fp16 demotes every real buffer that declares it and also demotes complex64 -> complex32; there is no complex-fp16 element type, so a complex field (psi, pump, ...) can never shrink below complex32 and `psi` is byte-identical between --precision fp16 and fp32. fp64 needs a backend and device that support double precision, otherwise the run is refused.",
          .examples = "--precision fp32\n--precision fp64" },

        { .cli_key = "--backend",
          .display_name = "Backend",
          .tooltip = "Compute backend (compile-time activated, runtime-selected)",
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
          .requires_restart = true,
          .arg_signature = "<name>",
          .details = []() -> const char* {
              static const std::string t =
                  "Selects the compute backend the kernels run on. Compiled into this binary: " + BackendRegistry::availableNames() +
                  ". An unavailable name falls back to the default backend with a warning. Every backend has its own precision support and RNG engines; `--list-devices` and `--capabilities-json` report them.";
              return t.c_str();
          }(),
          .examples = "--backend vulkan\n--backend cuda --gpu 0" },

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
          .details = "Imaginary-time propagation with the given normalisation amplitude. The value is BOTH the target norm and the switch: the imaginary-time step only runs while it is non-zero, and a bare `--imagTime` (no number) is a no-op with a warning - it never consumes the following flag. Giving a value also enables imaginary time.\nAfter each step, every state component annotated `& normalize` is rescaled so that sum|psi|^2 dV equals the given amplitude. All built-in systems (gpscalar, gptetm and nlse2d) declare `& normalize` on their wavefunction. A custom system whose wavefunction is NOT declared `& normalize` is therefore not renormalised: imaginary time decays its amplitude instead of converging to a ground state. Use a system that declares the annotation, or run without imaginary time.\nThe CLI value enables the feature; the GUI's checkbox is the separate --imagTimeEnabled (not a CLI key).",
          .examples = "--imagTime 1 (enables imaginary time with amplitude 1)\n--imagTime 0.5 --time 2000 (relaxation run)" },

        { .cli_key = "-bake",
          .display_name = "Bake kernel parameters",
          .tooltip = "Bake the physics constants into the JIT kernels at codegen (all scalars except t/dt/t_max). Parameter edits then recompile the kernels; off = vector-loads (edits need no recompile).",
          .category = ParamCategory::Solver,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = getB( &S::bake_parameters ),
          .set = setB( &S::bake_parameters ),
          .is_flag = true,
          .arg_signature = "no arguments",
          .details = "Bare switch (it takes no value). Bakes the physics constants into the generated kernel source, so the compiler can fold them; every parameter edit during a run then recompiles the affected kernels (see --jit for how the solver behaves while a rebuild is in flight). Without -bake the constants are read from a parameter vector, so live edits need no recompile. Baking is worth it for long production runs with fixed parameters.",
          .examples = "-bake\n-bake --jit stall (never step on stale baked constants)",
          .default_text = "off" },

        { .cli_key = "--process",
          .display_name = "Process: file output and processing channels",
          .tooltip = "What the run produces besides the integration, one decision per clause: `output` writes files (what, when, in which format; same grammar as --output) and the processing channels gui, points, cuts, stats, history, series, stability and snapshot each run on a cadence (`every`) and/or at explicit times (`at`). Repeatable.",
          .category = ParamCategory::Output,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "output <file clause> | <channel> every <X[unit]> [exactly] | <channel> at <t>... [exactly] | <channel> never; channel = gui|points|cuts|stats|history|series|stability|snapshot",
          .details =
              "Processing is everything the run does besides the integration: writing files and the channels that sample the state. `--process output <clause>` is the file-output grammar (`--output <clause>` is an exact alias, see --help output). `--process <channel> ...` sets when one channel runs (the `gui` channel defaults to `every 0.033 walltime`, about 30 display refreshes per second, and ignores the global cadence; headless runs keep the global one because nothing is downloaded); several channels can share a clause: `--process gui every 5ps points every 1ps`. Giving a channel keyword to `--output` is an error that names the `--process` spelling.\n"
              "CHANNELS - gui refreshes the display, points/cuts/stats feed the analysis trackers (--trackPoint, --trackCut, --matrixStats, ...), history is the clock of `output matrices`, series the clock of `output interval`, stability the clock of the divergence guard, snapshot takes an in-memory snapshot of the full state (GUI sessions; see SNAPSHOT).\n"
              "WHEN - `every <X>[unit] [exactly]` is a cadence: magnitude and unit are one token (`5ps`, `10it`, `0.5walltime`); time units mean SIMULATION time. `at <t> <t> ... [exactly]` lists explicit times, each in fs, ps or ns (a bare number is ps) or as a percentage of the run (`50%`, resolved against the end time; more than 100% is an error); wall-clock and iteration units are not allowed in a list. `never` switches the channel off.\n"
              "COMBINING - an explicit clause on a channel replaces that channel's default (the global cadence, or for stability its default list), so `--process stats at 10ps` runs stats only at 10ps. `every` and `at` on one channel combine. The global cadence (`--process output ... every <X>`, default 0.5walltime) is the default of every channel except stability, snapshot and gui (gui defaults to 0.033walltime in the GUI).\n"
              "APPROXIMATE vs EXACT - without `exactly` an event fires at the first step at or past its time (for example at 50.014 ps for 50 ps): the timestep is not changed, and a batch of folded steps simply ends on that step, so it costs next to nothing. With `exactly` the run takes one shorter step to land on the time (one extra single step per event). To get exact times without that extra step, relaunch with a dt that divides them (`--time END step DT`). Exact events closer than a hundredth of dt are merged into one, with a warning. Wall-clock and iteration cadences and adaptive timesteps are decided while the run goes; only exact events shorten a step.\n"
              "STABILITY - at each tick the host state is scanned for NaN/inf (a diverged run stops with exit status 3) and the system's stability_omega is re-evaluated to tighten a default dt (an explicit step is only warned about). Default: `at 5% 10% 50% 100%`, approximate (not the global cadence). `--process stability never` switches the in-run checks off; the initial evaluation and a check at the end of the run remain. A run that ends before its first tick is checked only at the end.\n"
              "SNAPSHOT - `--process snapshot at <t>... [exactly]` (or `every <X>`) takes the same in-memory snapshot as the GUI Snapshot button or the S key: it appears in the Snapshots window, Snapshot Compare and Snapshot Preview, and is stored per the GUI storage mode (RAM, disk under <outputPath>/snapshots/, or both). The channel never fires unless it is given a cadence or an `at` list. Only a GUI session holds snapshots: a run without the GUI warns once and skips the events. Use it with `--screenshot` to capture the snapshot windows with data.",
          .examples = "--process gui every 5ps\n--process gui every 5ps points every 1ps cuts every 2ps stats every 1it history every 10ps series every 2ps\n--process stability at 5% 10% 50% 100%\n--process stability every 5ps exactly\n--process stability never\n--process snapshot at 10ps 50%\n--process stats at 10ps 20ps exactly\n--process points every 1ps at 50%\n--process cuts never\n--process output all every 1ps exactly\n--process output psi at 5ps 12.3ps 50%\n--process output never",
          .sub_rows =
              "output <clause>\tFile output, same grammar as --output (what is written, when, in which format)\n"
              "<channel> every <X> [exactly]\tCadence in it, ps or walltime; `exactly` lands each ps tick with one shorter step\n"
              "<channel> at <t>... [exactly]\tExplicit times in fs, ps, ns or % of the run\n"
              "<channel> never\tSwitch the channel off\n"
              "gui\tDisplay refresh (default every 0.033walltime, about 30 per second)\n"
              "points\tPoint trackers\n"
              "cuts\tCut trackers\n"
              "stats\tMatrix statistics, observables, topology and mode trackers\n"
              "history\tClock of `output matrices`\n"
              "series\tClock of `output interval`\n"
              "stability\tNaN/inf scan and stability_omega re-evaluation (default at 5% 10% 50% 100%)\n"
              "snapshot\tIn-memory GUI snapshot of the full state (no default times)" },

        { .cli_key = "--output",
          .display_name = "Output: what, where, how often",
          .tooltip = "File output, an exact alias of `--process output`: what is written to disk, when and in which format. Matrix phases (initial, final, interval, matrices, at), a matrix selection, a file format, or `never` to switch an output off. Repeatable; every clause is WHAT-first.",
          .category = ParamCategory::Output,
          .type = ParamType::String,
          .runtime_updatable = true,
          .get = []( S& s ) { return ParamValue{ joinComma( s.output_keys ) }; },
          .set = []( S& s, const ParamValue& v ) { s.output_keys = splitComma( std::get<std::string>( v ) ); },
          .multi_value = true,
          .aliases = "output fileoutput FO",
          .arg_signature = "<WHAT> <params...>; WHAT = initial|final|interval|matrices|[<selection>] at <t>...|<selection>|never; params = every <X[unit]> [exactly], type <npy|ash|txt>, precision <int>, zone <sx> <ex> <sy> <ey>, downsample <nx> [ny], time <t>, end <t>, batch <name>",
          .details =
              "Selects what is written and how often. `--output <rest>` is `--process output <rest>`. One clause per flag; clauses accumulate, and every clause is WHAT-first. Measurement and processing channels (gui, points, cuts, stats, history, series, stability, snapshot) are set with `--process <channel> ...`; naming one here is an error that shows the `--process` form.\n"
              "INTENTS - the leading WHAT decides what the clause means:\n"
              "initial [keys] [type T] [precision N] - one dump at t=0 (initial_<name>.*)\n"
              "final [keys] [type T] [precision N] - one dump at the end (<name>.*)\n"
              "interval [every <X> [exactly]] [keys] - full-matrix movie (matrices/<batch>/series/)\n"
              "matrices [every <X>] [zone sx ex sy ey] [downsample nx [ny]] [time t] [end t] "
              "[batch name] [keys] - history frames (matrices/<batch>/). "
              "`interval n` is still accepted as an alias for `downsample n n`\n"
              "[keys] at <t>... [exactly] [type T] [precision N] - full-matrix dumps (<name>_at_<t>.*) of the matrices in keys (default: the selection of `--output <selection>`). Times take fs, ps or ns, or % of the run (`at 5ps 12.3ps 50%`). Without `exactly` a dump is written at the first step at or past its time and the timestep is not changed; `exactly` takes one shorter step to land on the time (to get exact times without that step, relaunch with a dt that divides them). A dump at 0% or 100% merges with the initial or final dump when it selects the same matrices\n"
              "<selection> [every <X>] - which matrices the phases write, plus the global "
              "cadence (the default of every `--process` channel)\n"
              "type T | precision N | global ... - run-wide file format and text precision\n"
              "DEFAULTS - the selection is `mat scalar`; the initial and final dumps are ON (they "
              "follow the selection); interval and matrices are OFF unless named; the global cadence "
              "is 0.5walltime (WALL clock, so a short run samples rarely - use `every <X>ps` for "
              "simulation time). A phase without `every` uses t_max/50 ps, `exactly`.\n"
              "CADENCE - magnitude+unit is one token (`5ps`, `10it`, `0.5walltime`); time units mean "
              "SIMULATION time; without `exactly` a tick fires at the first step at or past it, `exactly` lands the integrator on each ps boundary with one shorter step.\n"
              "TURNING OUTPUT OFF - the one word `never` switches off whatever it follows, and it "
              "must be the last token of its clause:\n"
              "--process output never - write NO files at all (no matrices, no scalar series, no times.txt, "
              "no manifest.json); analysis trackers are not sampled either. It cannot be undone by a "
              "later clause, so give it alone. --benchmark and --jit debug reports are separate "
              "flags and are not affected.\n"
              "--output mat never - matrix files off, scalar series kept (== --output scalar)\n"
              "--output scalar never - scalar series off, matrix files kept (== --output mat)\n"
              "--output initial never - no t=0 dump\n"
              "--output final never - no end-of-run dump\n"
              "--output matrices never - no history frames\n"
              "--output interval never - no full-matrix movie\n"
              "--output at never - no `at` dumps\n"
              "`not <pat>` is the OTHER word: it excludes one matrix from a selection (`--output all "
              "not fft*`). A list that starts with `not` subtracts from the inherited/default "
              "selection instead of replacing it.\n"
              "SELECTION - declared matrix names, on-disk names, or globs (`*`/`?`); keywords all, "
              "mat, scalar, max. An explicit list replaces the default. RESERVED first tokens: "
              "global, type, precision, never. RESERVED inside a clause: every, at, exactly, zone, "
              "downsample, time, end, batch, not, never. A matrix with one of those names must be "
              "selected via all/mat/a glob.",
          .examples = "--output at 50ps\n--output psi at 5ps 12.3ps 50%\n--output psi at 25% 75% exactly type npy\n--output at 20ps --output at 80ps\n--output never\n--output mat never\n--output scalar never\n--output initial never\n--output initial psi type txt precision 4\n--output final psi,n type npy precision 10\n--output all every 1ps exactly\n--output all not n*\n--output interval every 5ps exactly psi\n--output matrices every 10ps exactly zone 0 16 0 16 downsample 2 4 time 5ps end 90ps batch scan_1 psi,n\n--output type npy\n--output precision 6\n--output psi,n",
          .sub_rows =
              "never\tWrite no output files at all (no times.txt / manifest.json either)\n"
              "mat never\tMatrix files off, scalar series only (== --output scalar)\n"
              "scalar never\tScalar series off, matrix files only (== --output mat)\n"
              "initial never\tNo t=0 dump\n"
              "final never\tNo end-of-run dump\n"
              "matrices never\tNo history frames\n"
              "interval never\tNo full-matrix movie\n"
              "at never\tNo `at` dumps\n"
              "matrices every <X>\tHistory frames, matrices/<batch>/\n"
              "interval every <X>\tMatrix movie, matrices/<batch>/series/\n"
              "[<selection>] at <t>... [exactly]\tFull-matrix dumps at the given times (fs, ps, ns or % of the run)\n"
              "<selection>\tNames, on-disk names, globs, all, mat, scalar; `not <pat>` excludes a matrix\n"
              "type / precision\tGlobal file format (npy/ash/txt) and text precision",
          .default_fn = []( S& s ) { return joinComma( s.output_keys ) + " every " + formatCadence( s.output_schedule.global ); } },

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
          .tooltip = "Write history frames each output step to matrices/<batch>/ (command line: --process output matrices)",
          .category = ParamCategory::Output,
          .type = ParamType::Bool,
          .runtime_updatable = true,
          .get = getB( &S::do_output_history_matrix ),
          .set = setB( &S::do_output_history_matrix ),
          .multi_value = true,
          .cli_arg = false,
          .use_toggle = true,
          .arg_signature = "[zone <sx> <ex> <sy> <ey>] [interval <incr>] [downsample <nx> [ny]] [time <start>] [end <endT>] [batch <name>] [<matrix...>]",
          .details = "GUI/timeline switch for the history frames of the matrices named in --output, written to matrices/<batch>/. The command-line spelling is `--process output matrices every <X> [zone ...] [interval n|downsample nx [ny]] [time ...] [end ...] [batch ...] [keys]`.",
          .examples = "--process output matrices every 10ps zone 0 100 0 100 interval 1 psi\n--process output matrices every 10ps downsample 2 4 batch scan_1 psi" },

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
          .get = []( S& s ) { return ParamValue{ (int)s.history_matrix_output_increment_x }; },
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

        { .cli_key = "--initRandom",
          .display_name = "Randomize initial state",
          .tooltip = "Add random noise of a given amplitude to the initial state",
          .category = ParamCategory::Output,
          .type = ParamType::Real,
          .aliases = "iR",
          .arg_signature = "<amp> [<seed>|random] [gauss|uniform|perlin] [corr <length>]",
          .details = "Adds noise of the given amplitude to the initial state (a missing amplitude falls back to 0.01 with a warning). The distribution is chosen by an optional type token: `gauss` (default, normal, std-dev = amp), `uniform` (each channel in [-amp,+amp]) or `perlin` (spatially correlated Gaussian, rescaled so its RMS equals amp); `flat`, `gaussian` and `correlated` are accepted as synonyms of `uniform`, `gauss` and `perlin`. `corr <length>` sets the perlin correlation length (optionally unit-suffixed, e.g. `2mum`). An optional seed (a number or `random`) seeds THIS INITIAL DRAW only; --seed re-seeds the time-dependent (stochastic) stream instead. This is the INITIAL state only; it does not enable the stochastic noise term (set the system's `stochastic_amplitude` for that).",
          .examples = "--initRandom 0.1 random (amplitude 0.1, random seed)\n--initRandom 1 42 (amplitude 1, fixed seed 42)\n--initRandom 0.05 42 perlin corr 2.0 (correlated initial condition)\n--initRandom 0.1 42 --seed 42 (reproducible draw AND reproducible noise stream)" },

        { .cli_key = "--benchmark",
          .display_name = "Runtime benchmarking",
          .tooltip = "Sample per-kernel timings inside a live simulation (see --benchmark kernels for isolated timing)",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[from <ps>] [to <ps>] [filter <glob>] [path <dir>] [warmup <n>] [iter <n>] [verbose] [peak <GB/s>] [every <n>] [max-space <bytes/suffix>]",
          .details = "RUNTIME benchmark: samples per-kernel timings from a LIVE simulation and exports benchmark_<run_id>.json/.csv/_series.csv at simulation end. Also reports a COST MODEL per kernel: the bytes it must move (derived from its bound buffers and their resolved element types), the bandwidth that implies, and a static op count read from the compiled PTX/SPIR-V. Enabling this measures the device's achievable bandwidth once at startup with a STREAM-style copy, which becomes the roofline the per-kernel percentages are against (the start-up banner separately prints the DATASHEET bandwidth; the two are labelled, and %measured_peak uses the measured copy). Note the traffic figure is COMPULSORY traffic - one pass over each buffer - so the derived 'ideal' iterations/s is an upper bound. Per-kernel times come from timestamps recorded INSIDE the execution plan (CUDA graph event nodes / Vulkan timestamp queries), so benchmarking does not bypass the graph; they are read back every `every` steps, which is also the sampling rate. Keywords stop at the next dash-prefixed flag.\nOBSERVER EFFECT: the instrumentation is not free, and not equally not-free across backends - the event nodes CUDA carries inside its captured graph cost it far more than Vulkan's in-command-buffer timestamps cost Vulkan (about +128% vs +12% measured on a 512x512 RK4 step). That is fine for a live readout and for comparing kernels WITHIN one backend, but the absolute numbers are inflated and are not comparable across backends. For authoritative per-kernel numbers use `--benchmark kernels`, which times batches instead of individual launches and carries no observer overhead. `--harness` measures and reports this overhead explicitly.",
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

        { .cli_key = "--compare",
          .display_name = "Compare two matrix files",
          .tooltip = "Post-hoc: compare two matrix files (metrics CSV and delta matrix), then exit",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "<A> <B> [delta diff|abs|phase|abs2] [normalize] [out <name>]",
          .details = "Post-hoc analysis mode, like --harness: reads two PHOENIX matrix files (txt, npy or ash; a real matrix is promoted to complex) of the same grid, writes <outputPath>/compare_<name>.csv with one row (a, b, delta, normalized, l2_diff, l2_norm_a, l2_norm_b, rel_l2_diff, max_abs_dev, overlap) and the delta matrix compare_<name>_delta.<ext> in the format of A, then exits without a simulation. The metrics and delta fields are computed by the same functions as the GUI Snapshot Compare window. `rel_l2_diff` is l2_diff / l2_norm_b; `overlap` is |<A|B>|^2 / (|A|^2 |B|^2). Take the files from --output at <t>, --output final or any earlier run, so a GUI comparison is reproducible headless. Keywords stop at the next dash-prefixed flag.",
          .examples = "--compare run_001/matrices/psi_final.txt run_002/matrices/psi_final.txt\n--compare a.npy b.npy delta phase out phasediff\n--compare a.npy b.npy delta abs2 normalize out dens",
          .sub_rows = "delta <kind>	Field written to the delta matrix: diff (A-B, default) / abs (|A|-|B|) / phase (exp(i(argA-argB))) / abs2 (|A|^2-|B|^2)\nnormalize	Scale both fields by the square root of the largest |z|^2 of either before differencing (no effect on phase)\nout <name>	Output label (default <stem A>_vs_<stem B>)" },

        { .cli_key = "--list-devices",
          .display_name = "List compute devices",
          .tooltip = "Enumerate the devices of the selected backend and exit; `--list-devices json` is machine-readable",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
          .arg_signature = "[json|text] [--backend cuda|vulkan] [--gpu <n>]",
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

        { .cli_key = "--validate",
          .display_name = "Validate and exit",
          .tooltip = "Parse the run string, run the launch checks, print the canonical run string and exit",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
          .arg_signature = "no arguments",
          .details = "A RUN MODE and an early exit: parses the whole command line exactly as a run would, runs the launch checks that the GUI Setup Validate button runs (grid and subgrid divisibility, end time, time step and cadences, solver scheme, backend, precision and device index), prints the canonical run string and every warning and error, then exits without allocating a solver. Exit status 0 means the run string would start; 2 means a parse error or a failed check. Use it to check a run string or a batch spec line before queueing it.",
          .examples = "--validate" },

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
          .arg_signature = "[verbose|less|mute] [loglevel <error|warn|info|debug|trace>] [progress <live|milestones|json|plain|off>] [every <s>] [symbols <blocks|shade|line|ascii|none>] [logttl <s>] [logs <n>] [nocolor|color <auto|always|never>] [logfile <path>|nologfile] [width <cols>]",
          .details = "Console presentation policy, two independent axes. VERBOSITY decides what is logged (error < warn < info < debug < trace). PROGRESS decides how interim progress is drawn: 'live' is a bordered box rewritten about once a second (progress bar, the last few still-recent log lines, runtime and configuration stats); 'milestones' prints one plain-text line per crossed 10%; 'json'/'plain' emit machine-readable records for HPC monitoring; 'off' disables interim progress entirely.\nThe shorthands set both axes at once: 'verbose' = debug verbosity; 'less' = info verbosity + milestone progress (linear, log-friendly); 'mute' = error verbosity + no progress (only errors and the final result are printed). Explicit 'loglevel'/'progress' keywords override whichever shorthand came before them. Trace is never enabled by a shorthand — it is reserved for an explicit 'loglevel trace', and is always off in headless runs unless requested. Inside the integration hot loop, Debug/Trace still feed the live box's 'Last Logs' area but are dropped from linear (milestone/JSON/plain) output, so a verbose run never floods a linear log per iteration.\nThe live box shows a log line only while it is recent: it disappears again after 'logttl' seconds (default 10). 'logs <n>' sets how many of those recent lines are shown (default 2, max 20; 0 hides the log area). 'symbols' picks the bar glyphs — 'blocks' is the original PHOENIX bar (▇ filled blue / ▇ gray), 'shade' █/░, 'line' ━/─, 'ascii' #/. , 'none' drops the bar for a bare percentage.\nDefaults: on a TTY the live box; when stdout is redirected, milestone text. Colour is auto-disabled when stdout is not a TTY, when NO_COLOR is set, or when TERM=dumb; 'color always' forces it back on. 'logfile <path>' tees every buffered line to a file (ANSI stripped). Keywords stop at the next dash-prefixed flag. -headless is shorthand for -norender plus --cli less.",
          .examples = "--cli less (linear 10% progress; all normal logs)\n--cli mute (only errors + the final summary)\n--cli progress json every 5 (JSON record every 5s, non-TTY-friendly)\n--cli symbols ascii logs 4 nocolor logfile run.log",
          .sub_rows = "verbose	Debug-level logging\nless	Info-level logging + 10% milestone progress (linear)\nmute	Error-level logging only + no interim progress. The banner and the device report are suppressed too; errors and the final result still print\nloglevel <level>	error|warn|info|debug|trace (trace: explicit only)\nprogress <mode>	live|milestones|json|plain|off\nevery <s>	Cadence of the live box AND of json/plain/milestone records (default 1.0 s); each mode also always emits a final 100 % record\nsymbols <set>	blocks (default)|shade|line|ascii|none\nlogttl <s>	Seconds a log line stays in the live box (default 10)\nlogs <n>	Recent log lines shown in the live box (default 2, max 20)\nnocolor|color <mode>	Disable colour / auto / always / never\nlogfile <path>|nologfile	Tee the buffered log to a file / disable it. A relative path is resolved against the workspace (--path), not the process cwd; the file is UTF-8 with ANSI stripped and is appended to\nwidth <cols>	Override the detected terminal width (0 = auto)" },

        { .cli_key = "--jit",
          .display_name = "JIT compile policy",
          .tooltip = "How the JIT schedules kernel recompiles, and how it caches them",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[nostall|stall|stallfor <ps>] [alwaysrecompile] [cache <dir>|nocache] [noprewarm] [workers <n>] [verbose] [debug [kernels [<glob>]] [path <dir>] [stdout] [cuda] [asm]]",
          .details = "Controls the runtime kernel compiler, and dumps the generated kernel source for inspection. Recompiles during a run only happen with -bake (a baked value edit changes the emitted source), and this decides what the solver does while the rebuild is in flight: by default it keeps stepping on the PREVIOUS variant of that kernel — never a stall, but a window of steps computed with the old constants — while 'stall' trades that window for a pause and 'stallfor' bounds it. The first compile of a kernel has no previous variant and always blocks, in every mode.\nThe 'debug' topic (synonym: 'kernels') dumps each DSL kernel exactly as it is handed to the JIT compiler — the emitted Slang source, with geometry, feature flags and baked scalars already substituted — so what you read is what gets compiled; an optional glob filters by family or entry name, 'cuda' additionally dumps slangc's CUDA translation, and 'asm' additionally dumps the backend's assembly (PTX + SASS on CUDA, SPIR-V assembly on Vulkan). Dumping happens once per distinct kernel (on compile, not per launch). `.slang` and index.txt are written for every distinct kernel, cache hit or not; the .cu and assembly files require an actual compile, so a warm disk cache emits only the source plus a one-time warning - add `--jit alwaysrecompile`, `--jit nocache`, or a fresh `--jit cache <dir>` when you need them. Keywords stop at the next dash-prefixed flag.",
          .examples = "--jit stall (never step on stale baked constants)\n--jit stallfor 1 (allow at most 1 ps of simulation time on the old kernel)\n--jit alwaysrecompile verbose (ignore stored PTX, report compile timings)\n--jit workers 4 cache D:/ptx_cache\n--jit debug kernels (dump every generated kernel)\n--jit debug sum* cuda asm stdout (summation kernels: Slang + CUDA + assembly, also to console)",
          .sub_rows = "nostall	Default: keep stepping on the old variant, swap in when ready\nstall	Block until the new kernel is ready; no step ever runs stale constants\nstallfor <ps>	Run the old variant for at most <ps> of SIMULATION time, then block (0 = stall)\nalwaysrecompile	Ignore stored PTX on load; the fresh build still refreshes the cache\ncache <dir>	PTX cache directory (overrides PHOENIX_CACHE_DIR and ~/.cache/phoenix)\nnocache	No disk cache at all — neither load nor store\nnoprewarm	Skip the eager stage-1 compile queued at solver init\nworkers <n>	Compile worker threads (default 0 = follow --threads)\nverbose	Per-compile wall-clock timing, cache hit/miss, and stall reporting\ndebug [kernels [<glob>]]	Dump the generated kernels; the optional glob filters by family or entry name\npath	Debug output-dir override (default: <--path>/debug/kernels/)\nstdout	Also print each kernel source to the console\ncuda	Also dump slangc's CUDA translation (what NVRTC compiles)\nasm	Also dump the backend assembly: PTX + SASS on CUDA, SPIR-V asm on Vulkan (only when the kernel is actually compiled; a cache hit emits .slang/index.txt and prints one warning)" },

        { .cli_key = "--autotune",
          .display_name = "Launch-shape autotuning",
          .tooltip = "Sweep block size + subgrid layout once per device and cache the winner",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .arg_signature = "[off|on|force] [blocks <b> <b> ...] [warmup <n>] [reps <n>] [path <dir>]",
          .details = "tuning is OFF unless --autotune is given. The first run for a given cache key - {device, driver, architecture, precision ceiling, grid + halo geometry, feature flags/guards, iterator, number of state matrices, and which launch axes are already pinned} - sweeps candidate block sizes and subgrid layouts, times a full per-step proxy (physics + summation + halo-sync) on the device with a warm-up + steady-state median, and caches the winner in the JIT disk cache; later runs load it WITHOUT a sweep and autotune.txt then has no candidate table (only the applied result). Pass `force` to re-sweep and overwrite that cached answer. Every run that tunes (or reuses a cached result) also writes a human-readable autotune.txt next to the run data, or into `path <dir>` when given. Manual --solver blocksize / --solver subgrid always win (that axis is frozen). Disabled when both axes are given explicitly, or with --jit nocache (nothing to persist into). The proxy is not the runtime: use --benchmark/--harness for end-to-end numbers. Keywords stop at the next dash-prefixed flag.\n`blocks` takes a run of positive integers (optionally comma-separated) and ends at the next keyword or flag, so `--autotune blocks 128 256 warmup 5 reps 20` parses as intended (warmup/reps are NOT candidate block sizes).",
          .examples = "--autotune (enable with the default candidates: blocks 128 256 512 1024)\n--autotune blocks 128 512 warmup 20 reps 50\n--autotune off (disable tuning; the current block size / subgrids stay)\n--autotune force (re-sweep even if a cached result exists, and replace it)\n--autotune path baselines (write the report to baselines/autotune.txt)",
           .sub_rows = "off|on	Disable / enable tuning — the default is OFF (flag present = on)\nforce	Ignore any cached result, re-run the sweep, and overwrite the cache (implies on)\nblocks <b> ...	Candidate block sizes to sweep (default 128 256 512 1024)\nwarmup <n>	Launches discarded before timing, per kernel (default 10)\nreps <n>	Timed launches per candidate; the median wins (default 30)\npath <dir>	Directory for the autotune.txt report (default: the run's --path)" },

        { .cli_key = "--trackPoint",
          .display_name = "Track a pixel over time",
          .tooltip = "Record one pixel's |z|, Re, Im and arg series and its FFT/peak spectrum, then write CSVs",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> <col> <row> tagname <label> [fft] [window <n>] [comp <c>] [peak <thr>] [maxtracks <n>] [tol <1/ps>] [gap <n>] [win gauss|hann|blackman|flat [sigma <s>] [power <n>]] [autotrack on|off] [band <f_lo> <f_hi>] [spacing] [out <suffix>]",
          .details = "Headless analogue of the GUI's Time Evolution window. Samples the complex value at (col,row) of <matrix> each output cadence and, when `fft` is given, recomputes the magnitude spectrum, detected peaks and their frequency-continuation tracks. Writes <outputPath>/analysis/<matrix>_<tag>_series.csv, _spectrum.csv, _peaks.csv (every mapped track per sample), _tracks.csv (per track: chirp, growth rate, onset time, mean FWHM, last relative power), _scatter.csv (every detected peak), _peakfft.csv (spectrum of each track's frequency drift), and with `band` also _band.csv, with `spacing` also _spacing.csv. The GUI Time Evolution window reads the same engine tracks, so a GUI analysis reproduces headless. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackPoint psi 16 16 tagname center fft window 2048 comp abs peak 0.05\n--trackPoint psi 0 0 tagname origin\n--trackPoint psi 16 16 tagname hann fft win hann autotrack off band 0.5 2.0 spacing\n--trackPoint psi 8 8 tagname gs fft win gauss sigma 0.3 power 2\n--trackCut psi x 16 tagname vertical sfft tfft window 256",
          .sub_rows = "tagname <label>	Output-series label (file component)\nfft	Enable the spectral analysis (spectrum + peaks + tracks)\nwindow <n>	Samples shown / FFT'd (default 1024)\ncomp <c>	Primary component: abs / abs2 / re / im / arg / z (default abs)\npeak <thr>	Peak-detection threshold, relative to the spectrum maximum (default 0.05)\nmaxtracks <n>	Per-point track cap (default 8)\ntol <1/ps>	Frequency-continuation window; 0 = auto-seed 2.5·df (default 0)\ngap <n>	Frames a track survives unmatched before dropping (default 6)\nwin <fn>	Window function applied before the FFT: gauss / hann / blackman / flat (default: none)\nsigma <s>	Super-Gaussian width relative to the half window, 0.05..0.99 (default 0.4; gauss only)\npower <n>	Super-Gaussian exponent N (default 1; gauss only)\nautotrack <on|off>	Auto-activate every newly detected peak as a track (default on)\nband <f_lo> <f_hi>	Per spectrum update, record band power, total power, fraction, centroid and |F|, phase at the band centre (1/ps) into _band.csv\nspacing	Write the frequency spacing of every track pair over their common times into _spacing.csv\nout <suffix>\tAdds _<suffix> to the file names (<matrix>_<tag>_<suffix>_<kind>.csv); the default point adds nothing" },

        { .cli_key = "--trackCut",
          .display_name = "Track a line cut (kymograph)",
          .tooltip = "Record one line cut over time and compute its k-space / f-space FFT, then write CSVs",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> <axis x|y> <index> tagname <label> [sfft] [tfft] [window <n>] [comp <c>] [track] [out <suffix>]",
          .details = "Headless analogue of the GUI's Kymograph window. Samples the line cut of <matrix> each output cadence; the positional axis is <x> (fixed column, vary Y — a vertical cut) or <y> (fixed row, vary X — a horizontal cut), with index = the row/column. 0/1 and row/col are accepted as legacy aliases. `comp` selects the recorded quantity for BOTH `_kymograph.csv` and the FFTs: abs (|z|), abs2 (|z|^2), re, im, arg. `sfft` computes the spatial FFT of each frame (k-space kymograph) and `tfft` the temporal FFT of each column (spectrogram). The _kymograph.csv header lists the physical cut positions in micrometres (cell centres), the same file the GUI exports. Writes <outputPath>/analysis/<matrix>_<tag>_kymograph.csv, _kfft.csv, _tfft.csv and, with `track`, _argmax.csv. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackCut psi x 16 tagname vcut sfft tfft window 256\n--trackCut n y 16 tagname row16 tfft comp abs2\n--trackCut psi x 16 tagname front track",
          .sub_rows = "tagname <label>	Output-series label (file component)\nsfft	Compute the spatial FFT of each frame (k-space)\ntfft	Compute the temporal FFT of each column (spectrogram)\nwindow <n>	Frames shown / FFT'd (default 256)\ncomp <c>	Recorded component: abs / abs2 / re / im / arg (default abs)\ntrack	Also write <matrix>_<tag>_argmax.csv: the position of the maximum of the recorded component per frame (time_ps, position_um)\nout <suffix>\tAdds _<suffix> to the file names (<matrix>_<tag>_<suffix>_<kind>.csv); the default cut adds nothing" },

        { .cli_key = "--matrixStats",
          .display_name = "Matrix summary statistics",
          .tooltip = "Record per-matrix max/mean stats sampled from the host mirror",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> tagname <label> [every <n>] [out <suffix>]",
          .details = "Headless analogue of the GUI's Overview matrix readout. Scans <matrix> (strided) each cadence and records max |z|, max |z|², the Re/Im ranges and mean |z|. Writes <outputPath>/analysis/<matrix>_<tag>_stats.csv. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--matrixStats psi tagname wf every 2\n--matrixStats n tagname reservoir",
          .sub_rows = "tagname <label>	Output-series label (file component)\nevery <n>	Sample every Nth output-cadence hit (default 2)\nout <suffix>\tAdds _<suffix> to the file names (<matrix>_<tag>_<suffix>_<kind>.csv); the default stats adds nothing" },

        { .cli_key = "--trackTopology",
          .display_name = "Topological charge / vortex tracker",
          .tooltip = "Track phase windings and vortices each cadence and write CSVs",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> tagname <label> [center <cx> <cy>] [radius <r>] [min_radius <n>] [threshold <t>] [dip <x>] [localmin on|off] [min_size <n>] [comp <c>] [every <n>] [out <suffix>]",
          .details = "Headless topological tracker: each cadence locate phase singularities (vortices) in the complex <matrix>, sum their charges and record the winding number of the region loop. Writes <outputPath>/analysis/<matrix>_<tag>_topology.csv (time_ps, total_charge, vortex_count, winding) and <matrix>_<tag>_vortices.csv (time_ps, track, x, y, charge).\ntotal_charge is the sum of the charges of the vortices KEPT in the region; winding is the independent contour integral around the region loop. They normally agree, but differ where a pair straddles the loop or a core is unresolved - which is exactly what the two columns are for. The `track` column is the continuity track id (1-based within this tracker), so consecutive rows of one core share an id. center/radius (radius > 0) restrict the tracked region and select the winding loop; center accepts signed mum values; min_radius excludes singularities near the boundary; threshold rejects candidates whose min corner amplitude is >= it. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackTopology psi tagname wf\n--trackTopology psi tagname core center 0 0 radius 20 min_radius 2\n--trackTopology psi tagname shifted center -4.0 -2.5 radius 8\n--trackTopology psi tagname clean dip 0.5 min_size 4 localmin off",
          .sub_rows = "tagname <label>	Output-series label (file component)\ncenter <cx> <cy>	Region centre (default: grid centre)\nradius <r>	Region radius and winding loop (0 = whole grid)\nmin_radius <n>	Exclude singularities within N cells of the boundary (default 1)\nthreshold <t>	Min corner amplitude to keep a candidate (default 0.1; <=0 disables)\ndip <x>	Reject a core unless it dips below this fraction of its surrounding amplitude (0 = off)\nlocalmin <on|off>	Require the core to be a local amplitude minimum (default on)\nmin_size <n>	Reject clusters spanning fewer than N cells (0 or 1 keeps all)\ncomp <c>	Processing before winding: complex / abs / abs2 / re / im / arg (default complex)\nevery <n>	Sample every Nth output-cadence hit (default 1)\nout <suffix>\tAdds _<suffix> to the file names (<matrix>_<tag>_<suffix>_<kind>.csv); the default topology adds nothing" },

        { .cli_key = "--trackMode",
          .display_name = "Mode projection over time",
          .tooltip = "Project a matrix onto a reference mode each cadence and write the overlap CSV",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .multi_value = true,
          .arg_signature = "<matrix> reference <file>|file <f>|initial|envelope <slot> tagname <label> [comp <c>] [every <n>] [out <suffix>]",
          .details = "Headless mode-projection tracker: each cadence compute the overlap <matrix|reference> against a reference mode (a PHOENIX matrix file, the initial state of the matrix at the start of the run, or an envelope slot evaluated on the run grid at t = 0), and record its real/imaginary parts, magnitude, phase and population |overlap|^2. Writes <outputPath>/analysis/<matrix>_<tag>_mode.csv with columns time_ps, overlap_re, overlap_im, abs, phase, population. `comp` transforms the STATE field before the projection (the reference is used as loaded): abs -> <|psi||ref>, abs2 -> <|psi|^2|ref>, re -> <Re psi|ref>, im -> <Im psi|ref>; the default is abs. A real transform makes overlap_im/phase trivial (0 or pi), which is expected. The reference is resampled to the run grid when its dimensions differ. May repeat. Keywords stop at the next dash-prefixed flag.",
          .examples = "--trackMode psi reference ground_state.txt tagname gs\n--trackMode psi reference modes/ground.npy tagname gs comp abs2\n--trackMode psi reference initial tagname same\n--trackMode psi reference envelope initial_psi tagname env",
          .sub_rows = "reference <file>	PHOENIX matrix file holding the reference mode (`file <f>` is the explicit spelling)\nreference initial	Use the matrix state at the start of the run as the reference\nreference envelope <slot>	Evaluate the named envelope slot on the run grid at t = 0 as the reference. The GUI snapshot, live-state and history sources have no CLI form (GUI only)\ntagname <label>	Output-series label (file component)\ncomp <c>	State transform before projection: abs / abs2 / re / im (default abs)\nevery <n>	Sample every Nth output-cadence hit (default 1)\nout <suffix>\tAdds _<suffix> to the file names (<matrix>_<tag>_<suffix>_<kind>.csv); the default mode adds nothing" },

        { .cli_key = "--project",
          .display_name = "Project persistence",
          .tooltip = "Import (resume/replay) or export a .phoenix project saved by another PHOENIX run",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
           .arg_signature = "import <file.phoenix> [resume|replay] [exclude <selector> ...] | export [<path>] [profile config-only|config+state|full] | none",
           .details = "One verb for project persistence, handled before normal parameter parsing.\nimport <file> — start a run FROM a saved .phoenix: the project's config.runstring is PREPENDED to the argv so everything else on the command line takes precedence (CLI > loaded file > defaults). The loaded config's --path is dropped so a ported/cluster project never writes to the machine it was saved on. Modes: resume (default) restores the clock/RNG/matrices and continues (bit-exact for Philox); replay ignores saved state/matrices and recomputes from t=0 using the config (+embedded timeline). exclude list: matrices, state, params, layout, snapshots. A saved project is always opened with a compatible schema: OLDER projects load fine, NEWER ones are refused, and a precision/grid mismatch is interpolated with a notice (physical equivalence, not bit-exact).\nexport [<path>] — at end-of-run (or on stop) write the finished run as a .phoenix to <path> (default <--path>/<name>.phoenix, profile config+state... full). The full profile also embeds layout/snapshots/timeline when the GUI provides them.\nnone — suppress the end-of-run write. A headless run writes no project unless `export` is given, so `none` is the explicit spelling for scripts and for overriding an export configured elsewhere. It is never `--no-project`.",
           .examples = "--project import run.phoenix (resume from the saved state)\n--project import run.phoenix replay (recompute from t=0)\n--project import run.phoenix --time 2000 (the CLI end time wins over the saved one)\n--project import run.phoenix exclude matrices (keep the saved clock, restart the wavefunctions)\n--project export data/out.phoenix profile full (write a complete archive at the end)\n--project export (write the default <--path>/<name>.phoenix, full profile)\n--project none (write no .phoenix; the default headless behaviour)",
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

        { .cli_key = "--screenshot",
          .display_name = "Scripted GUI capture",
          .tooltip = "Capture every GUI window and tab to PNG plus a screenshots.json manifest, optionally exiting afterwards (needs the GUI binary, not -headless)",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .launch_directive = true,
          .arg_signature = "[dir <path>] [windows <a,b,...>] [open <a,b,...>] [after <T> ps / steps <N> / end] [full] [hidden] [exit]",
          .details = "Drives the GUI without a human: once the trigger condition holds (see `after` below), every dispatch-table window and tab is rendered offscreen (grown to its full content, up to 4096 px) into one PNG each, and screenshots.json lists them with their sizes and a truncated flag. It needs the GUI, so do NOT combine it with -headless/-norender. Add -start to build the solver from the command line and populate the analysis windows (--output points/cuts, --trackTopology, --matrixStats, ...); without -start the run captures the Setup workspace only. The Developer window's Capture button runs the same code.\n`after <T> ps` and `after steps <N>` park the solver at the first step at or past that point, capture the state there, then let the run continue (or exit with `exit`); the sampled analysis series hold the points recorded up to the last output boundary. `after end` captures once the run has finished, when the session is already stopped (Control is gone, matrices appear as result panels). Without `after` the capture happens at the first published frame. A `windows` name that matches no window is reported with the available names, listed in the manifest as `unmatched`, and makes `exit` return 1. An unknown keyword is an error.\nNothing is appended to the runstring: this describes how the GUI is driven, not what is simulated. Window names for `windows` are matched case-insensitively and ignoring spaces, so Time_Evolution, timeevolution and \"Time Evolution\" are the same window. Files are named <window>.png and <window>_<tab>.png; duplicate names get a numeric suffix, and a repeated run overwrites them. A window that still scrolls after growing is flagged truncated in the manifest. Keywords stop at the next dash-prefixed flag.",
          .examples = "--screenshot after 5 ps hidden exit (capture once t >= 5 ps, then quit)\n--screenshot dir shots windows Overview,Setup exit (only those windows, into ./shots)\n--screenshot after end full hidden exit (also write workspace.png at the end of the run)\n--screenshot after steps 200 exit\n--screenshot open Envelope Editor,Mode Reference windows Envelope Editor exit (open on-demand windows, then capture one)",
          .sub_rows = "dir <path>\tOutput folder (default: screenshots/ inside the run output folder)\nwindows <a,b,...>\tOnly these windows, separated by commas only (default: all). A name keeps its spaces (`windows Time Evolution,Setup`), is trimmed, and is matched case-insensitively; Time_Evolution and timeevolution name the same window\nopen <a,b,...>\tOpen these windows before the capture, named like `windows`, including the on-demand ones: `Envelope Editor` (`Envelope Editor:<label>`, for example `Envelope Editor:pulse`, opens it on that target), `Mode Reference` and `Time Evolution FFT`\nafter <T> ps\tPark the solver at the first step with t >= T and capture there (default: first published frame)\nafter steps <N>\tPark the solver after N iterations and capture there\nafter end\tCapture when the run has finished (stopped session)\nfull\tAlso write workspace.png, the real docked main window\nhidden\tHide the main window for the whole run\nexit\tClose the GUI after writing the manifest; exit code 1 if nothing was captured or a file failed" },

        { .cli_key = "--ui-scale",
          .display_name = "GUI scale",
          .tooltip = "Scale factor of the GUI's fonts and layout sizes (0.5 to 3); overrides the Preferences setting for this launch",
          .category = ParamCategory::Modes,
          .type = ParamType::Real,
          .runtime_updatable = false,
          .get = getS( &S::ui_scale ),
          .set = []( S& s, const ParamValue& v ) {
              s.ui_scale          = std::get<Type::real>( v );
              s.ui_scale_explicit = true;
          },
          .launch_directive = true,
          .min = Type::real( 0.5 ),
          .max = Type::real( 3.0 ),
          .arg_signature = "<factor>",
          .details = "GUI only. Scales the font and every layout size by the factor, so a window keeps its proportions at any scale; 1.5 suits a high-DPI screen and is the setting to capture with --screenshot when checking that nothing is truncated. It applies to the Setup workspace and to a run started with -start alike, and to every popped-out window. It has no effect together with -headless or -norender.\nWithout it the GUI uses the scale chosen in File > Preferences (persisted in imgui.ini in the working directory), or Auto, which follows the display (monitor DPI on Windows; GDK_SCALE, QT_SCALE_FACTOR or the desktop height elsewhere). Given explicitly it wins over both for this launch, is not written to imgui.ini, and keeps a loaded project from changing the scale; the Preferences window can still change it at run time.",
          .examples = "--ui-scale 1.5\n-start --ui-scale 1.5 --screenshot after 5 ps hidden exit",
          .default_text = "1" },

        { .cli_key = "--theme",
          .display_name = "GUI theme",
          .tooltip = "GUI colour theme: dark (default) or light",
          .category = ParamCategory::Modes,
          .type = ParamType::String,
          .runtime_updatable = false,
          .get = getSt( &S::gui_theme ),
          .set = []( S& s, const ParamValue& v ) {
              const std::string t = std::get<std::string>( v );
              if ( t != "dark" && t != "light" )
                  throw std::runtime_error( "--theme: expected dark or light, got '" + t + "'." );
              s.gui_theme = t;
          },
          .launch_directive = true,
          .choices = "dark light",
          .arg_signature = "dark | light",
          .details = "GUI only. Selects the colour theme of the main window and every popped-out window. `dark` is the default; `light` swaps the window, text and status colours for a light palette with the same accent. Combine it with --screenshot to capture a window in both themes. It has no effect together with -headless or -norender.",
          .examples = "--theme light\n-start --theme light --screenshot after 5 ps hidden exit",
          .default_text = "dark" },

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
          .arg_signature = "no arguments",
          .details = "GUI only. Skips the Setup workspace and builds the solver straight from the command line, so the window opens on a run that is already going with the parsed configuration. Without -start the GUI opens on the Setup workspace and nothing is simulated until you start a run there. It has no effect together with -headless or -norender, which never open a window.",
          .examples = "-start --N 200 200 --time 500",
          .default_text = "off" },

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
          .default_fn = []( S& s ) { return formatRealShort( s.p.L_x ) + " " + formatRealShort( s.p.L_y ); } },

        { .cli_key = "--boundary",
          .display_name = "Boundary conditions",
          .tooltip = "Per-axis boundary: zero (reflecting wall), periodic, absorber <coefficient>, dirichlet <value> or neumann [<flux>]; one spec applies to both axes",
          .category = ParamCategory::Numerics,
          .type = ParamType::String,
          .requires_restart = true,
          .structural = true,
          .arg_signature = "<spec> [<spec>] (spec = zero|periodic|absorber <coefficient>|dirichlet <value>|neumann [<flux>])",
          .details = "Boundary condition for the x and y axes. Give ONE spec to apply it to both axes, or TWO specs (x then y).\n  zero             reflecting Dirichlet wall. Implemented with fixed zero ghost cells on the sequential single-subgrid path, so it is norm-conserving. In fused mode and in multi-subgrid layouts the halo is still exchanged progressively, so a zero wall can absorb a small amount there.\n  periodic         wrap-around.\n  absorber <c>     partially absorbing (impedance/Robin) wall, c in [0, 1]. The ghost cell is (1 - c) times the boundary-adjacent interior value of the current stage state, scaling continuously with c: c = 0 copies the adjacent interior value (a lossless zero-flux mirror, like neumann 0), c = 1 fills zero ghosts (the zero wall); intermediate values are lossy, with the strongest one-cell absorption around c = 0.25. This is a single-cell impedance boundary, not a volumetric sponge layer; use zero/periodic when you need exact conservation.\n  dirichlet <v>    wall held at the constant value v: every ghost cell is v, so the wall samples sit at v (dirichlet 0 is the zero wall). The value applies to every state component and reservoir of the run.\n  neumann [<g>]    fixed outward normal derivative g (default 0, a zero-flux wall). The ghost at depth d is the mirror image of the interior cell across the wall face plus g*dx*(2d - 1), so zero flux is an even reflection that conserves the norm. Dirichlet and Neumann walls refresh the halo every step, batched or not; fused execution applies the same rule to every stage input when both axes are zero, dirichlet or neumann on one subgrid, and falls back to sequential next to a periodic or absorber axis.\nSSFM supports periodic, zero (dirichlet 0) and neumann 0 axes by transforming a reflected copy of the grid (odd or even extension, i.e. a DST-I or DCT of the field); an absorber, a non-zero Dirichlet value or a non-zero Neumann flux is rejected for SSFM.\nDefaults: zero on both axes. The effective cavity of a zero wall lies one halo ring outside the nominal domain (L + 2*halo*dx), which is why zero-boundary mode energies differ slightly from the naive L-box estimate. A periodic axis disables plan batching (the wrap is exchanged once per plan); absorber, dirichlet and neumann walls are refilled inside every batched step.",
          .examples = "--boundary periodic (periodic on both axes)\n--boundary zero (reflecting on both axes; the default)\n--boundary periodic zero (periodic x, reflecting y)\n--boundary absorber 0.25 zero (lossy x wall, reflecting y)\n--boundary absorber 0.25 absorber 0 (lossy x, lossless zero-flux mirror y)\n--boundary absorber 0.25 (lossy on both axes)\n--boundary neumann (zero-flux on both axes)\n--boundary dirichlet 0.5 neumann 0.1 (wall held at 0.5 in x, outward slope 0.1 in y)",
          .default_fn = []( S& s ) {
              if ( s.p.boundary_x == s.p.boundary_y )
                  return formatBoundarySpec( s.p.boundary_x );
              return formatBoundarySpec( s.p.boundary_x ) + " " + formatBoundarySpec( s.p.boundary_y );
          } },

        { .cli_key = "--zone",
          .display_name = "Refinement zone",
          .tooltip = "EXPERIMENTAL: locally refined rectangle (x2, x4, x8, ...) of the base grid; repeatable. Noise, adaptive stepping, imaginary time and FFT are not supported yet",
          .category = ParamCategory::Numerics,
          .type = ParamType::String,
          .requires_restart = true,
          .structural = true,
          .arg_signature = "x<2^l> cells <x0> <y0> <x1> <y1> | x<2^l> pos <X> <Y> width <W> <H> | auto x<2^l> [core <f>] [margin <cells>] [min <cells>] [max <cells>] (repeatable, EXPERIMENTAL)",
          .details = "EXPERIMENTAL. Declares a supersampling zone: a rectangle of the base grid that is refined to the resolution x2, x4, x8, ... with two-way coupling and subcycling (a level-l step is 1/4^l of a base step). The option is repeatable. The zones are simulated: every refined level steps with its own time step and exchanges its state with its parent; envelopes (pump, pulse, potential, ...) are evaluated at the cell centres of every level, a file-loaded envelope is interpolated bilinearly from its base matrix. Noise, adaptive stepping, imaginary time, FFT filters, SSFM, several subgrids and an envelope chain re-evaluated on the host every step are refused. The resolved zones are written back as `cells` entries into the runstring.\nForms:\n  x<2^l> cells <x0> <y0> <x1> <y1>: base cells, end exclusive. x is the column (first --N value), y the row (second). On a periodic axis the range may start below 0 or end above N and wraps over the edge.\n  x<2^l> pos <X> <Y> width <W> <H>: centre and full size in physical units (same unit handling as an envelope's pos and width), snapped outward to base cells.\n  auto x<2^l>: a nested stack of zones x2 ... x<2^l> around every spatially localized envelope term (pulse, pump, potential, initial state; anything with a position and a width). The finest zone covers pos +- core*width per axis; every coarser level grows by the nesting distance plus a reserve of 2 parent cells plus margin base cells. Options (any order, each at most once): core <f> scales the half-width of the finest zone relative to the envelope width (default 1); margin <cells> adds that many base cells on every side of each coarser zone (default 0); min <cells> and max <cells> clamp the size of the finest zone per axis in base cells (default: no limit). Envelopes that cover more than half of the domain on either axis (2*width > L/2) get no zone. Positions are the initial ones: time dependence and movement are ignored. Stacks near a non-periodic wall are clipped, and dropped with a warning when nothing is left.\nRules (an error is reported otherwise): the factor is a power of two >= 2; a level-l zone needs a level-(l-1) zone around it (an x4 zone may span several overlapping x2 zones); every parent cell read by the ring fill and the restriction must lie inside a parent zone; on non-periodic axes the zone keeps the ring distance from the wall (4*stages*radius+2 level cells, e.g. 11 base cells for RK4); SSFM is not supported. Zones of one level may overlap or touch; the first one in the list owns an overlapped cell. The restriction is a block mean for stochastic runs (stochastic_amplitude != 0) and fourth order otherwise.",
          .examples = "--N 256 256 --zone x2 cells 60 60 200 200 (x2 zone over base cells 60..199)\n--N 256 256 --zone x2 cells 60 60 200 200 --zone x4 cells 100 100 160 160 (x4 nested in x2; the order of the clauses does not matter)\n--N 256 256 --L 100 100 --zone x2 pos 0 0 width 20 20 (centre 0 0, 20 x 20 mum, snapped to base cells)\n--N 256 256 --L 100 100 --envelope pulse 1 add width 5 5 pos 10 -10 --zone auto x4 (x2 and x4 stack around the pulse)\n--N 256 256 --L 100 100 --envelope pump 1 add width 5 5 --zone auto x4 core 1.5 margin 2 max 40 (finest zone 1.5 widths around the pump, 2 extra base cells per coarser level, at most 40 base cells)",
          .default_fn = []( S& s ) { return Zones::formatZoneLines( s.zones ); } },

        { .cli_key = "--envelope",
          .display_name = "Envelope slot",
          .tooltip = "Configure a declared envelope slot: amplitude, behaviour and optional named keywords",
          .category = ParamCategory::Envelope,
          .type = ParamType::String,
          .arg_signature = "<slot>[+<slot>...] <amp> <behaviour> [width <wx> <wy>] [pos <px> <py>] [exponent <n>] [charge <m>] [type <type>] [momenta <k0x> <k0y>] [ads <mode>] [move <kind> <p...>] [compute <mode>] [cache_after <n>] [time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]] | <slot> <amp> <behaviour> expr \"<formula>\" [compute <mode>] [time ...] | <slot> load <file> <amp> <behaviour> [time load <file>]",
          .details = "Sets the value of one envelope slot declared by the active system (its `-- Envelopes --` section; the compact `--help` lists the declared slots). The first token is the slot name; join several slots with `+` to give them the same component. A slot may be given more than once to stack components. An undeclared slot name is an error.\nGrammar after the slot name:\nRequired (positional):\n  amp: Amplitude.\n  behaviour: How to combine with the slot's previous component. Combine operators: add, subtract, multiply, divide, replace, max, min, average. Modifiers (combine them with +): adaptive (scale by the value accumulated so far), complex (multiply by i), conjugate, real, imag. The FIRST component of a slot seeds it (it is copied, not combined with zero), so a lone multiply/adaptive/complex is well defined. replace RESETS the accumulator. Any non-add operator turns the whole slot into one ordered chain, evaluated left to right; the kernel no longer sums independent layers. The chain is materialized on the host once per step, so prefer add-only envelopes on performance-critical large grids; pure-add slots keep the cached/inline path. Precedence when several combine bits are given: replace > divide > multiply > subtract > add > max > min > average.\nOptional named keywords (any order):\n  width <wx> <wy>: Gaussian width in x and y. Omitting gives a point-like envelope.\n  pos <px> <py>: Center position. Default: 0 0.\n  exponent <n>: Gaussian exponent (larger = steeper). Default: 1.\n  charge <m>: Topological charge, adds phase winding e^(i*m*phi) with phi = atan2(rx, ry). Note the argument order: the tracker's winding integral therefore reports winding = -m for a charge-m vortex.\n  type <t>: Spatial shape flags joined with +. Shapes: gauss (default), sech, lorentz, disk, parabola, sinc, exp, lattice, cross. Modifiers: ring (multiply by r^2), outerExponent, normalize (divide the peak by sqrt(2*pi*wx*wy)), local. A later shape flag wins over gauss. Default: gauss (peak amplitude).\n  momenta <k0x> <k0y>: Momentum kick, multiplies envelope by exp(i*(k0x*(x-x0)+k0y*(y-y0))). Default: 0 0.\n  ads <mode>: Adaptive-scaling mode for this spatial component: no/none, auto, or a numeric value (optionally suffixed ps). Default: none.\n  move <kind> <p...>: Spatial movement over time, x/y. Kinds and their fixed parameters:\n      linear    <vx> <vy>          - drift (mum/ps)\n      orbit     <radius> <omega>   - circular centre motion (mum, 1/ps). The circle is centred at pos + (-r, 0) and STARTS at pos.\n      oscillate <ax> <ay> <omega>  - sinusoidal centre motion (mum, 1/ps). This is a straight LINE (x and y share one sin(wt)), not a Lissajous figure.\n      rotate    <omega>            - spin the profile about its centre (1/ps)\n      custom    t0,x0,y0,t1,x1,y1,...  - piecewise-linear (t,x,y) points, clamped outside the range\n                 (also: `custom load <file>` with 3 columns t x y)\n    A moving component cannot be cached: `compute cached` together with `move` is an INCOMPATIBLE combination, and move wins over the compute type (Phoenix warns once and uses device).\n  compute <mode>: How the slot's spatial envelope is evaluated: auto (default), cached or device. auto = cached unless a component moves, then device. cached fills the matrix once and loads it each step; device recomputes it inside the physics kernel every step (needed for movement). An explicit cached on a moving slot is rejected (warning) and resolved to device. A device-computed slot's stored matrix is a ZERO placeholder: its values only exist inside the kernel, so validating movement from the on-disk matrix is meaningless - use a point/cut tracker instead.\n  cache_after <n>: adaptive caching for a moving envelope. After n consecutive steps in which the envelope's spatial position is unchanged, its layers are filled once and switched to cached reads (the physics kernel is re-emitted). 0 disables it. Default 10. Only Auto slots; an explicit compute device/cached is left alone.\n  time [<kind>] [t0 <t>] [sigma <t>] [freq <f>]: Temporal envelope, positional and keyword forms. kind = iexp (default when a `time` clause is present; ~exp(i*freq*(t-t0))*gauss), cos (~gauss*(1+cos(freq*(t-t0)))/2), gauss (~gauss^freq, so the fourth value is a dimensionless POWER, not a frequency), constant. `t0` and `sigma` are ps; `freq` is 1/ps for iexp/cos. `sigma` must be > 0 for any non-constant kind; `t0` defaults to 0 and `freq` to 0. `time load <file>` reads a t,real,imag table. Several `time` clauses attach to the preceding spatial term; with no `time` clause the term is constant.\nFormula form: `expr \"<formula>\"` replaces width/pos/exponent/charge/type/momenta/ads/move by a formula in the grid coordinates (quote it). Variables: x, y (also coord_x, coord_y), r = sqrt(x^2+y^2), phi = atan2(y, x), all in mum from the grid centre on the node-centred grid (x = -L/2 + dx*col, dx = L/(N-1)), plus pi and e. Operators + - * / ^ (unary minus binds looser than ^, so -r^2 = -(r^2)); functions exp, sin, cos, sqrt, tanh, abs, step, sign, atan2, arg, min, max, pow, real, imag, conj. The value is amp*f(x,y), complex values allowed; behaviour and `time` clauses apply as for any component. The formula is evaluated on the host and the term is always a cached matrix (never inlined into the kernel). Example: `--envelope pump 100 add expr \"exp(-(x^2+y^2)/100)\"`.\nLoaded form: replace the spatial or the temporal parameters with `load ...` to read them from a file. A spatial load takes a matrix file; a temporal load takes a file with EXACTLY THREE whitespace-separated columns per line - `t real imag` (a leading # comment is allowed) - and the final temporal envelope is linearly interpolated between those points. A file with any other column count (including the old `t:value` spelling) is a hard error at startup, so a missing drive can never silently become a constant one.\nSpatial component: path, amp (the loaded envelope is multiplied by this), behaviour.\nTemporal component: path.",
          .examples = "--envelope pump 15 add width 10 10 (basic Gaussian at the origin)\n--envelope pump 15 add width 20 10 pos 50 0 type ring exponent 3 (steeper ring, asymmetric, shifted to x = 50)\n--envelope initial_state 1 add width 0.3 0.3 type local (local-mapped envelope spanning -1:1)\n--envelope pulse 1 add width 2 2 momenta 1.0 0.5 (Gaussian with momentum kick)\n--envelope pulse 1 add width 10 10 time iexp 200 50 0.1 (time-dependent, complex oscillator)\n--envelope pump 0.5 add width 5 5 time cos 100 20 0.05\n--envelope pump 15 add width 10 10 move linear 0.5 0 (drift along x; device-computed)\n--envelope pump 15 add width 10 10 move orbit 5 0.1 compute device (circular motion, forced device)\n--system gptetm --envelope initial_state_plus 1 add width 0.3 0.3 type local (a slot of the gptetm system)\n--system gptetm --envelope pump_plus+pump_minus 100 add width 8 8 type gauss+ring (one component in two slots)\n--envelope pulse load 'path/to/spatial/envelope' 1 add time load 'path/to/temporal/envelope'" },

    };

    return registry;
}

std::vector<ParameterDescriptor> systemParameters( const System::SystemDocument& doc ) {
    std::vector<ParameterDescriptor> out;
    out.reserve( doc.params.size() );
    for ( const System::ParameterDecl& d : doc.params ) {
        if ( d.derived_formula ) continue;

        const std::string name = d.name;
        ParameterDescriptor p;
        p.cli_key = intern( name );
        p.display_name = intern( name );
        p.tooltip = intern( !d.description.empty()
                                        ? d.description
                                        : ( "System parameter '" + name + "'" +
                                            ( d.unit.empty() ? std::string() : " [" + d.unit + "]" ) ) );
        if ( !d.description.empty() ) p.details = intern( d.description );
        if ( !d.examples.empty() ) {
            std::string joined;
            for ( std::size_t i = 0; i < d.examples.size(); ++i )
                joined += ( i ? "\n" : "" ) + d.examples[i];
            p.examples = intern( joined );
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
            if ( std::isfinite( d.range->min ) && std::isfinite( d.range->max ) ) {
                const double span = d.range->max - d.range->min;
                if ( span > 0.0 ) p.step = Type::real( span * 0.002 );
            }
        }
        if ( !d.set.empty() ) {
            std::string joined;
            for ( std::size_t i = 0; i < d.set.size(); ++i )
                joined += ( i ? " " : "" ) + d.set[i];
            p.choices = intern( joined );
        }
        if ( !d.unit.empty() ) p.unit = intern( d.unit );
        p.default_text = intern( d.default_text );
        p.get = [name]( SystemParameters& s ) { return s.systemValue( name ); };
        p.set = [name]( SystemParameters& s, const ParamValue& v ) { s.setSystemValue( name, v ); };
        out.push_back( std::move( p ) );
    }
    return out;
}

const std::vector<ParameterDescriptor>& all() {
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

const ParameterDescriptor* findParameter( const char* cli_key ) {
    if ( !cli_key ) return nullptr;
    for ( const auto& d : all() )
        if ( d.cli_key && std::strcmp( d.cli_key, cli_key ) == 0 ) return &d;
    return nullptr;
}

int applyParametersFromArgv( SystemParameters& sys, int argc, char** argv,
                                    bool include_restart_required ) {
    int applied = 0;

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
        if ( d.system_scoped ) continue;
        if ( !d.cli_arg ) continue;
        if ( d.requires_restart && !include_restart_required ) continue;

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
                else {
                    const ParamValue parsed = parseParamValue( d.type, argv[idx + 1] );
                    const double numeric = d.type == ParamType::Int ? double( std::get<int>( parsed ) )
                                         : d.type == ParamType::Real ? double( std::get<Type::real>( parsed ) ) : 0.0;
                    if ( d.min && ( d.type == ParamType::Int || d.type == ParamType::Real ) && numeric < double( *d.min ) )
                        throw std::runtime_error( std::string( "Invalid value for " ) + ( d.cli_key ? d.cli_key : "?" ) + ": "
                                                  + argv[idx + 1] + " is below the minimum " + CLIO::to_str( double( *d.min ) ) );
                    d.set( sys, parsed );
                }
            } catch ( const std::exception& ex ) {
                const bool already_described = std::string( ex.what() ).rfind( "Invalid value for", 0 ) == 0;
                if ( d.unit_dim >= 0 || already_described )
                    throw std::runtime_error( already_described ? std::string( ex.what() )
                                                                : std::string( "Invalid value for " )
                                                                  + ( d.cli_key ? d.cli_key : std::string( "?" ) ) + ": " + ex.what() );
                continue;
            }
        }
        ++applied;
    }
    return applied;
}

}

}
