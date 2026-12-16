/**
 * @file parse_output.cpp
 * @brief The `--process`/`--output`, `--fft` and `--filehandler` clause parsers of SystemParameters.
 * The `--process` grammar (`output ...` for file output, `<channel> ...` for processing channels;
 * `--process output <rest>` is an alias of `--process output <rest>`) is parsed by OutputClauseParser, one clause at a time.
 */

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "system/system_parameters.hpp"
#include "misc/matrix_io.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/cli_clause_helpers.hpp"

namespace PHOENIX {

using cli::appendSelectionToken;
using cli::closestMatch;
using cli::isBlockSeparator;
using cli::parseAtClause;
using cli::parseCadenceClause;
using cli::parseSizeBytes;

namespace {

const std::vector<std::string> kDefaultSelection = { "mat", "scalar" }; ///< Selection assumed when a clause only excludes names.

/**
 * @brief Resolves a matrix-file format token to its file extension.
 * @param[in] raw [const std::string&] Format token such as `npy`, `ash` or `txt`.
 * @return [std::string] The extension for the format.
 * @throws std::runtime_error on an unknown format.
 */
std::string normalizeFormat( const std::string& raw ) {
    Output::MatrixFormat fmt;
    if ( !Output::parseFormatToken( raw, fmt ) )
        throw std::runtime_error( "--process output type: unknown format '" + raw + "' (expected npy, ash or txt)." );
    return Output::extensionFor( fmt );
}

/**
 * @brief Parses a `precision` value.
 * @param[in] raw [const std::string&] Integer text, -1 meaning the format default.
 * @return [int] The precision.
 * @throws std::runtime_error when the text is not an integer in [-1, 1000000].
 */
int parsePrecision( const std::string& raw ) {
    char* end = nullptr;
    const long v = std::strtol( raw.c_str(), &end, 10 );
    if ( end == raw.c_str() || *end != '\0' || v < -1 || v > 1000000 )
        throw std::runtime_error( "--process output precision: expected an integer >= -1, got '" + raw + "'." );
    return (int)v;
}

/**
 * @brief Parses every `--process` and `--output` clause of a command line into a SystemParameters.
 * A file-output clause (`--process output ...`, alias `--process output ...`) is `[global] type|precision ...`,
 * `<WHAT> never`, or `[<PHASE>] [every <X>] [at <times>] [type <T>] [precision <P>] [<keys>]`. A channel
 * clause (`--process <channel> ...`) is `every <X> [exactly]`, `at <times> [exactly]` or `never`, repeated
 * for further channels. The per-clause cursor (`i`, `block_end`, `rule`) lives in the object so the
 * token handlers stay small.
 */
class OutputClauseParser {
public:
    /**
     * @brief Binds the parser to the parameters it fills.
     * @param[in,out] system [SystemParameters&] Receives the output schedule, plan and keys.
     * @param[in] arg_count [int] Argument count.
     * @param[in] arg_values [char**] Argument vector.
     */
    OutputClauseParser( SystemParameters& system, int arg_count, char** arg_values )
        : sys( system ), argc( arg_count ), argv( arg_values ) {}

    /**
     * @brief Parses every `--process` and `--output` (aliases `--fileoutput`, `--FO`) clause in order.
     * @throws std::runtime_error on a malformed clause.
     */
    void parse() {
        int search = 0;
        for ( ;; ) {
            const int oi = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "process", "output", "fileoutput", "FO" }, argc, argv, search, "--" );
            if ( oi == -1 ) break;
            block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, oi + 1 );
            i = oi + 1;
            i = nextNonSeparator( i );
            search = block_end;
            if ( i >= block_end ) continue;
            if ( std::string( argv[oi] ).find( "process" ) == std::string::npos ) {
                parseClause();
            } else if ( std::string( argv[i] ) == "output" ) {
                i = nextNonSeparator( i + 1 );
                if ( i < block_end ) parseClause();
            } else {
                parseChannelClause();
            }
        }
    }

    /**
     * @brief Fills the cadences and selection left unset once every clause is parsed.
     * An unconfigured `interval` or `matrices` phase falls back to `t_max / 50`, so this must
     * run after `--time` has been parsed.
     */
    void applyDefaults() {
        if ( sys.output_keys.empty() )
            sys.output_keys = kDefaultSelection;
        Cadence phase_default{ (Type::real)std::max( 0.01, (double)sys.t_max / 50.0 ), CadenceUnit::Picoseconds, true };
        phase_default.exact = true;
        OutputPlan& plan = sys.output_plan;
        if ( plan.interval.configured && plan.interval.enabled &&
             !sys.output_schedule.isOverridden( OutputChannel::Series ) )
            sys.output_schedule.set( OutputChannel::Series, phase_default );
        if ( plan.matrices.configured && plan.matrices.enabled &&
             !sys.output_schedule.isOverridden( OutputChannel::History ) )
            sys.output_schedule.set( OutputChannel::History, phase_default );
        if ( plan.interval.configured && plan.interval.enabled )
            plan.interval.cadence = sys.output_schedule.effective( OutputChannel::Series );
    }

    /**
     * @brief Whether a clause without a target set the global cadence.
     * @return [bool] true after a bare `--process output ... every <X>`.
     */
    bool cadenceGiven() const { return cadence_given; }

private:
    SystemParameters& sys;      ///< Parameters being filled.
    int               argc;     ///< Argument count.
    char**            argv;     ///< Argument vector.
    int               i = 0;    ///< Cursor into argv within the current clause.
    int               block_end = 0; ///< One past the last token of the current clause.
    OutputRule*       rule = nullptr; ///< Phase rule the current clause configures, or nullptr.
    bool              cadence_given = false; ///< A target-less clause set the global cadence.
    std::array<bool, kOutputChannelCount> taken{}; ///< Channels an explicit clause has already replaced the default of.

    /**
     * @brief Advances past config-file separator tokens.
     * @param[in] j [int] Index to start from.
     * @return [int] Index of the first non-separator token at or after @p j, or `block_end`.
     */
    int nextNonSeparator( int j ) const {
        while ( j < block_end && isBlockSeparator( argv[j] ) ) ++j;
        return j;
    }

    /**
     * @brief Reads the non-negative integer after a matrices sub-keyword.
     * @param[in] what [const char*] Sub-keyword name for error messages.
     * @return [int] The parsed value; the cursor moves past it.
     * @throws std::runtime_error when the value is missing, malformed or negative.
     */
    int readInt( const char* what ) {
        i = nextNonSeparator( i );
        if ( i >= block_end ) throw std::runtime_error( std::string( "--process output matrices " ) + what + " needs a value." );
        char* end = nullptr;
        const long v = std::strtol( argv[i], &end, 10 );
        if ( end == argv[i] || *end != '\0' || v < 0 )
            throw std::runtime_error( std::string( "--process output matrices " ) + what + " expects a non-negative integer." );
        ++i;
        return (int)v;
    }

    /**
     * @brief Names the phase rule a word selects.
     * @param[in] w [const std::string&] `initial`, `final`, `interval`, `matrices` or `at`.
     * @return [OutputRule*] The rule, or nullptr for any other word.
     */
    OutputRule* phaseRule( const std::string& w ) {
        if ( w == "initial" )  return &sys.output_plan.initial;
        if ( w == "final" )    return &sys.output_plan.final_rule;
        if ( w == "interval" ) return &sys.output_plan.interval;
        if ( w == "matrices" ) return &sys.output_plan.matrices;
        if ( w == "at" )       return &sys.output_plan.at_rule;
        return nullptr;
    }

    /**
     * @brief Throws the error for a processing-channel keyword used inside a file-output clause.
     * @param[in] from [int] Index of the channel keyword; the rest of the clause is quoted in the hint.
     * @throws std::runtime_error always, naming the `--process` spelling of the clause.
     */
    [[noreturn]] void rejectChannelInOutput( int from ) const {
        std::string rest;
        for ( int j = from; j < block_end; ++j ) {
            if ( isBlockSeparator( argv[j] ) ) continue;
            rest += ( rest.empty() ? "" : " " ) + std::string( argv[j] );
        }
        throw std::runtime_error( "--output: `" + std::string( argv[from] ) + "` is a processing channel, not a file output. "
                                  "Use `--process " + rest + "`." );
    }

    /**
     * @brief Replaces a channel's default by the explicit clause, on the first clause that names it.
     * @param[in] ch [OutputChannel] Channel a `--process` clause names.
     */
    void takeChannel( OutputChannel ch ) {
        bool& done = taken[static_cast<std::size_t>( static_cast<int>( ch ) )];
        if ( !done ) sys.output_schedule.takeOver( ch );
        done = true;
    }

    /**
     * @brief Switches an output phase off.
     * @param[in,out] target [OutputRule&] Phase rule to disable; disabling `matrices` also clears the history flag and disabling `at` drops its times.
     */
    void disablePhase( OutputRule& target ) {
        target.configured = true;
        target.enabled = false;
        if ( &target == &sys.output_plan.matrices ) sys.do_output_history_matrix = false;
        if ( &target == &sys.output_plan.at_rule ) sys.output_plan.at_times.clear();
    }

    /**
     * @brief Handles a bare `--process output never`: no file output at all.
     */
    void disableEverything() {
        sys.output_disabled = true;
        sys.output_keys = { "never" };
        sys.do_output_history_matrix = false;
        sys.output_plan.initial.configured = true;    sys.output_plan.initial.enabled = false;
        sys.output_plan.final_rule.configured = true; sys.output_plan.final_rule.enabled = false;
        sys.output_plan.interval.configured = false;
        sys.output_plan.matrices.configured = false;
        sys.output_plan.at_times.clear();
        for ( OutputChannel ch : { OutputChannel::Points, OutputChannel::Cuts, OutputChannel::Stats,
                                   OutputChannel::History, OutputChannel::Series } )
            sys.output_schedule.disable( ch );
    }

    /**
     * @brief Removes names from the global selection, recording unmatched ones as `not <name>`.
     * @param[in] names [const std::vector<std::string>&] Names to exclude.
     */
    void excludeKeys( const std::vector<std::string>& names ) {
        if ( sys.output_keys.empty() ) sys.output_keys = kDefaultSelection;
        for ( const std::string& w : names ) {
            auto it = std::find( sys.output_keys.begin(), sys.output_keys.end(), w );
            if ( it != sys.output_keys.end() ) { sys.output_keys.erase( it ); }
            else { sys.output_keys.push_back( "not" ); sys.output_keys.push_back( w ); }
        }
    }

    /**
     * @brief Parses one clause, dispatching on its first token.
     * @throws std::runtime_error on a malformed clause.
     */
    void parseClause() {
        const std::string first = argv[i];

        if ( first == "global" || first == "type" || first == "precision" ) {
            parseGlobal( first );
            return;
        }

        if ( first == "every" || ( !first.empty() && ( std::isdigit( (unsigned char)first[0] ) || first[0] == '.' ) ) )
            throw std::runtime_error( "--process output has moved the cadence after WHAT. "
                                      "Use `--process output <WHAT> every <X>` (e.g. `--process output all every 5ps`)." );
        if ( isOutputChannelToken( first ) ) rejectChannelInOutput( i );

        int last = block_end - 1;
        while ( last > i && isBlockSeparator( argv[last] ) ) --last;
        if ( first == "never" || ( last > i && std::string( argv[last] ) == "never" ) ) {
            parseNever();
            return;
        }

        selectTarget( first );
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            parseToken();
        }
    }

    /**
     * @brief Parses `at <times> [exactly]` of a file-output clause, appending to the `at` dump list.
     * @throws std::runtime_error on a malformed list.
     */
    void parseAtTimes() {
        ++i;
        i = parseAtClause( argv, i, block_end, "--process output", sys.output_plan.at_times );
    }

    /**
     * @brief Parses one `--process <channel> ...` clause: a channel keyword followed by `every`, `at` and `never` terms, repeated for further channels.
     * An explicit clause replaces the channel's default; `every` and `at` on one channel combine.
     * @throws std::runtime_error on an unknown channel, a term before any channel, or a misplaced `exactly`.
     */
    void parseChannelClause() {
        OutputChannel ch = OutputChannel::Gui;
        bool have_channel = false;
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            const std::string tok = argv[i];
            OutputChannel next_ch;
            if ( parseOutputChannel( tok, next_ch ) ) {
                ch = next_ch;
                have_channel = true;
                takeChannel( ch );
                ++i;
            } else if ( !have_channel ) {
                static const std::vector<std::string> kTargets = { "output", "gui", "points", "cuts", "stats", "history", "series", "stability", "snapshot" };
                const std::string near = closestMatch( tok, kTargets );
                throw std::runtime_error( "--process: unknown target '" + tok + "'; expected output, gui, points, cuts, stats, history, series, stability or snapshot"
                                          + ( near.empty() ? std::string() : " (did you mean `" + near + "`?)" ) + "." );
            } else if ( tok == "every" ) {
                bool found = false; Cadence parsed{};
                const int after = parseCadenceClause( argv, i, block_end, "--process", found, parsed );
                if ( !found ) throw std::runtime_error( std::string( "--process " ) + outputChannelName( ch ) + " every needs a cadence." );
                sys.output_schedule.set( ch, parsed );
                i = ( after <= i ) ? i + 1 : after;
            } else if ( tok == "at" ) {
                ++i;
                i = parseAtClause( argv, i, block_end, std::string( "--process " ) + outputChannelName( ch ),
                                   sys.output_schedule.at[static_cast<std::size_t>( static_cast<int>( ch ) )] );
            } else if ( tok == "never" ) {
                sys.output_schedule.disable( ch );
                ++i;
            } else if ( tok == "exactly" ) {
                throw std::runtime_error( "--process `exactly` must follow an `every <X>` cadence or an `at` list." );
            } else {
                throw std::runtime_error( std::string( "--process " ) + outputChannelName( ch ) + ": unexpected '" + tok
                                          + "'; expected `every <X>`, `at <times>`, `never` or another channel." );
            }
        }
    }

    /**
     * @brief Parses `--process output [global] type <fmt> | precision <n>`, which sets the file-handler defaults.
     * @param[in] first [const std::string&] First token of the clause.
     * @throws std::runtime_error on an unknown keyword or a missing value.
     */
    void parseGlobal( const std::string& first ) {
        if ( first == "global" ) ++i;
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            const std::string kw = argv[i];
            if ( kw == "type" ) {
                ++i;
                i = nextNonSeparator( i );
                if ( i >= block_end ) throw std::runtime_error( "--process output type needs a format (npy, ash, txt)." );
                sys.filehandler.outputFiletype = normalizeFormat( argv[i] );
                sys.filehandler.outputFiletypeExplicit = true;
                ++i;
            } else if ( kw == "precision" ) {
                ++i;
                i = nextNonSeparator( i );
                if ( i >= block_end ) throw std::runtime_error( "--process output precision needs an integer." );
                sys.filehandler.fileout_precision = parsePrecision( argv[i] );
                ++i;
            } else {
                throw std::runtime_error( "--process output global accepts only `type` and `precision`; got '" + kw + "'." );
            }
        }
    }

    /**
     * @brief Parses a clause that switches something off: `never`, `<PHASE> never` or `<names> never`.
     * @throws std::runtime_error when `never` is combined with a phase and further words, or names a processing channel.
     */
    void parseNever() {
        std::vector<std::string> words;
        for ( int j = i; j < block_end; ++j ) {
            if ( isBlockSeparator( argv[j] ) ) continue;
            if ( std::string( argv[j] ) == "never" ) continue;
            words.push_back( argv[j] );
        }
        if ( words.empty() ) {
            disableEverything();
            return;
        }
        if ( isOutputChannelToken( words[0] ) ) rejectChannelInOutput( i );
        if ( words.size() > 1 && std::find( words.begin(), words.end(), "at" ) != words.end() )
            throw std::runtime_error( "--process output: `never` cannot follow an `at` list; use `--process output at never`." );
        OutputRule* nrule = phaseRule( words[0] );
        if ( words.size() > 1 ) {
            if ( nrule )
                throw std::runtime_error(
                    "--process output " + words[0] + ": `never` must directly follow the output it "
                    "switches off, so give it its own clause (`--process output " + words[0] +
                    " never`). To exclude a single "
                    "matrix from an output, use `not`: `--process output " + words[0] +
                    " all not <name>`." );
            excludeKeys( words );
        } else if ( nrule ) {
            disablePhase( *nrule );
        } else {
            excludeKeys( words );
        }
    }

    /**
     * @brief Resolves the clause's target from its first token and consumes that token.
     * Sets `rule` for a phase and leaves it empty for a clause that configures the global
     * selection. A clause that contains an `at` list targets the `at` phase: the words before
     * `at` select the matrices of the dumps, and `at` itself is left for parseToken().
     * @param[in] first [const std::string&] First token of the clause.
     */
    void selectTarget( const std::string& first ) {
        rule = nullptr;
        if ( first == "initial" ) {
            rule = &sys.output_plan.initial; rule->configured = true; rule->enabled = true; ++i;
        } else if ( first == "final" ) {
            rule = &sys.output_plan.final_rule; rule->configured = true; rule->enabled = true; ++i;
        } else if ( first == "interval" ) {
            rule = &sys.output_plan.interval; rule->configured = true; rule->enabled = true; ++i;
        } else if ( first == "matrices" ) {
            rule = &sys.output_plan.matrices; rule->configured = true; rule->enabled = true;
            sys.do_output_history_matrix = true; ++i;
        } else {
            for ( int j = i; j < block_end; ++j ) {
                if ( std::string( argv[j] ) != "at" ) continue;
                rule = &sys.output_plan.at_rule; rule->configured = true; rule->enabled = true;
                break;
            }
        }
    }

    /**
     * @brief Parses the token at the cursor within a targeted clause.
     * @throws std::runtime_error on a token that is not valid for the clause's target.
     */
    void parseToken() {
        const std::string tok = argv[i];

        if ( isOutputChannelToken( tok ) ) {
            const int j = nextNonSeparator( i + 1 );
            if ( j < block_end && ( std::string( argv[j] ) == "every" || std::string( argv[j] ) == "at" || std::string( argv[j] ) == "never" ) )
                rejectChannelInOutput( i );
        }
        if ( tok == "at" ) {
            if ( rule != &sys.output_plan.at_rule )
                throw std::runtime_error( "--process output: `at` cannot follow a phase word; give it its own clause "
                                          "(`--process output [<selection>] at <times>`)." );
            parseAtTimes();
            return;
        }
        if ( tok == "every" ) { parseEvery(); return; }
        if ( tok == "exactly" )
            throw std::runtime_error( "--process output `exactly` must follow an `every <X>` cadence or an `at` list." );
        if ( tok == "type" || tok == "precision" ) { parseFormatOption( tok ); return; }
        if ( rule == &sys.output_plan.matrices && parseMatricesOption( tok ) ) return;
        if ( rule == &sys.output_plan.interval && tok == "matrices" ) { ++i; return; }

        if ( tok == "never" )
            throw std::runtime_error( "--process output `never` must be the last token of its clause "
                                      "(`--process output <WHAT> never`, or `never` alone)." );

        std::vector<std::string>& dst = rule ? rule->keys : sys.output_keys;
        if ( tok == "not" && dst.empty() ) dst = kDefaultSelection;
        appendSelectionToken( dst, tok );
        ++i;
    }

    /**
     * @brief Parses `every <X>[unit] ...` and applies it to the clause's target.
     * @throws std::runtime_error when no cadence follows `every`.
     */
    void parseEvery() {
        bool found = false; Cadence parsed{};
        const int after = parseCadenceClause( argv, i, block_end, "--process output", found, parsed );
        if ( !found ) throw std::runtime_error( "--process output every needs a cadence." );
        if ( rule == &sys.output_plan.at_rule )
            throw std::runtime_error( "--process output: `every` cannot be combined with `at` in one clause; "
                                      "use `--process output <selection> every <X>` and `--process output <selection> at <times>` separately." );
        if ( rule == &sys.output_plan.matrices ) {
            rule->cadence = parsed;
            sys.output_schedule.set( OutputChannel::History, parsed );
        } else if ( rule == &sys.output_plan.interval ) {
            rule->cadence = parsed;
            sys.output_schedule.set( OutputChannel::Series, parsed );
        } else if ( rule ) {
            rule->cadence = parsed;
        } else {
            sys.output_schedule.global = parsed; cadence_given = true; sys.output_cadence_explicit = true;
        }
        i = ( after <= i ) ? i + 1 : after;
    }

    /**
     * @brief Parses `type <fmt>` or `precision <n>` for the clause's phase, or for the global default.
     * @param[in] tok [const std::string&] `type` or `precision`.
     * @throws std::runtime_error on a missing value or a bad value.
     */
    void parseFormatOption( const std::string& tok ) {
        ++i;
        i = nextNonSeparator( i );
        if ( i >= block_end )
            throw std::runtime_error( "--process output " + tok + " needs a value." );
        const std::string val = argv[i++];
        if ( tok == "type" ) {
            const std::string fmt = normalizeFormat( val );
            if ( rule ) { rule->format = fmt; rule->format_set = true; }
            else { sys.output_plan.global_format = fmt; sys.output_plan.global_format_set = true; }
        } else {
            const int precision = parsePrecision( val );
            if ( rule ) { rule->precision = precision; rule->precision_set = true; }
            else { sys.output_plan.global_precision = precision; sys.output_plan.global_precision_set = true; }
        }
    }

    /**
     * @brief Parses the sub-keywords that only `matrices` accepts: `zone`, `interval`, `downsample`, `time`, `end`, `batch`.
     * @param[in] tok [const std::string&] Token at the cursor.
     * @return [bool] true when the token was one of those keywords and has been consumed.
     * @throws std::runtime_error on a missing or invalid value.
     */
    bool parseMatricesOption( const std::string& tok ) {
        if ( tok == "zone" ) {
            ++i;
            sys.history_matrix_start_x = (Type::uint32)readInt( "zone start x" );
            sys.history_matrix_end_x   = (Type::uint32)readInt( "zone end x" );
            sys.history_matrix_start_y = (Type::uint32)readInt( "zone start y" );
            sys.history_matrix_end_y   = (Type::uint32)readInt( "zone end y" );
            return true;
        }
        if ( tok == "interval" || tok == "downsample" ) {
            ++i;
            const int nx = readInt( tok == "interval" ? "interval" : "downsample x" );
            int ny = nx;
            const int j = nextNonSeparator( i );
            if ( j < block_end && argv[j][0] != '-' ) {
                char* end = nullptr;
                const long v = std::strtol( argv[j], &end, 10 );
                if ( end != argv[j] && *end == '\0' && v >= 0 ) { ny = (int)v; i = j + 1; }
            }
            sys.history_matrix_output_increment_x = (Type::uint32)std::max( 1, nx );
            sys.history_matrix_output_increment_y = (Type::uint32)std::max( 1, ny );
            sys.history_matrix_output_increment = sys.history_matrix_output_increment_x;
            return true;
        }
        if ( tok == "time" || tok == "end" ) {
            ++i;
            i = nextNonSeparator( i );
            if ( i >= block_end ) throw std::runtime_error( "--process output matrices " + tok + " needs a time value." );
            const Type::real v = sys.parseQuantityArg( argv[i], Units::Dim::Time, ("--process output matrices " + tok).c_str() );
            if ( v < Type::real( 0 ) )
                throw std::runtime_error( "--process output matrices " + tok + " must be >= 0." );
            if ( tok == "time" ) sys.output_history_start_time = v;
            else                  sys.output_history_end_time = v;
            ++i;
            return true;
        }
        if ( tok == "batch" ) {
            ++i;
            i = nextNonSeparator( i );
            if ( i >= block_end ) throw std::runtime_error( "--process output matrices batch needs a name." );
            sys.output_plan.batch = argv[i++];
            return true;
        }
        return false;
    }
};

}

bool SystemParameters::parseOutputClauses( int argc, char** argv ) {
    output_schedule = OutputSchedule{};
    output_keys.clear();
    output_disabled = false;
    output_plan = OutputPlan{};
    output_cadence_explicit = false;

    OutputClauseParser parser( *this, argc, argv );
    parser.parse();
    parser.applyDefaults();
    return parser.cadenceGiven();
}

std::vector<AtTime> SystemParameters::atDumpTimes() const {
    std::vector<AtTime> times;
    if ( output_disabled || ( output_plan.at_rule.configured && !output_plan.at_rule.enabled ) ) return times;
    const bool start_written = initialOutputEnabled() && initialOutputKeys() == atOutputKeys();
    const bool end_written   = finalOutputEnabled() && finalOutputKeys() == atOutputKeys();
    for ( const AtTime& a : output_plan.at_times ) {
        const Type::real t = resolveAtTime( a, t_max );
        if ( start_written && t <= Type::real( 0 ) ) continue;
        if ( end_written && t >= t_max ) continue;
        times.push_back( a );
    }
    return times;
}

void SystemParameters::finalizeHistoryZone() {
    if ( !output_plan.matrices.configured || !output_plan.matrices.enabled ) {
        history_matrix_output_increment = 1u;
        history_matrix_output_increment_x = 1u;
        history_matrix_output_increment_y = 1u;
        history_matrix_start_x = 0;
        history_matrix_start_y = 0;
        history_matrix_end_x = p.N_c;
        history_matrix_end_y = p.N_r;
        do_output_history_matrix = false;
        output_history_start_time = 0.0;
    } else {
        if ( history_matrix_end_x == 0 ) history_matrix_end_x = p.N_c;
        if ( history_matrix_end_y == 0 ) history_matrix_end_y = p.N_r;
        if ( history_matrix_output_increment_x == 0 ) history_matrix_output_increment_x = 1u;
        if ( history_matrix_output_increment_y == 0 ) history_matrix_output_increment_y = 1u;
        history_matrix_output_increment = history_matrix_output_increment_x;
        do_output_history_matrix = true;
    }
}

void SystemParameters::parseFftClause( int argc, char** argv ) {
    const int fi = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "fft" }, argc, argv, "--" );
    if ( fi != -1 ) {
        fft_cadence = { 1.0, CadenceUnit::Iterations, true };
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, fi + 1 );
        bool have_cadence = false;
        Cadence parsed{};
        parseCadenceClause( argv, fi + 1, block_end, "--fft", have_cadence, parsed );
        if ( have_cadence ) fft_cadence = parsed;
    }
}

void SystemParameters::parseFilehandlerClause( int argc, char** argv ) {
    int flag_idx = PHOENIX::CLIO::findInArgvLast( std::vector<std::string>{ "-filehandler", "--filehandler" }, argc, argv );
    if ( flag_idx != -1 ) {
        const int block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, flag_idx + 1 );
        int threads = -1;
        std::string lru_text;
        for ( int i = flag_idx + 1; i < block_end; ) {
            const int before = i;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "threads", threads, "filehandler" ) ) continue;
            if ( PHOENIX::CLIO::matchKeyword( argv, block_end, i, "lru", lru_text, "filehandler" ) ) continue;
            if ( i == before ) {
                PHOENIX::print::warn( "Unknown --filehandler keyword '" + std::string( argv[i] ) + "' ignored" );
                i++;
            }
        }

        if ( threads >= 1 ) {
            filehandler.setReadThreadCount( (std::size_t)threads );
        } else if ( threads != -1 ) {
            PHOENIX::print::warn( "--filehandler threads must be >= 1 — using 2" );
        }
        if ( !lru_text.empty() ) {
            const size_t bytes = parseSizeBytes( lru_text );
            if ( bytes > 0 ) {
                filehandler.setMatrixCacheLimit( bytes );
            } else {
                PHOENIX::print::warn( "Invalid --filehandler lru value '" + lru_text + "' — using default 2 GB" );
            }
        }

        PHOENIX::print::info( "FileHandler read pool: threads=" + std::to_string( filehandler.readThreadCount() ) +
                             "  cache-limit=" + std::to_string( filehandler.matrixCacheLimit() / ( 1024ull * 1024 ) ) + " MB" );
    }
}

}
