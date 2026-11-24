/**
 * @file parse_output.cpp
 * @brief The `--output`, `--fft` and `--filehandler` clause parsers of SystemParameters.
 * The `--output` grammar is parsed by OutputClauseParser, one clause at a time.
 */

#include <algorithm>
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
using cli::isBlockSeparator;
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
        throw std::runtime_error( "--output type: unknown format '" + raw + "' (expected npy, ash or txt)." );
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
        throw std::runtime_error( "--output precision: expected an integer >= -1, got '" + raw + "'." );
    return (int)v;
}

/**
 * @brief Parses every `--output` clause of a command line into a SystemParameters.
 * One clause is `--output [global] type|precision ...`, `--output <WHAT> never`, or
 * `--output [<PHASE>|<CHANNEL>] [every <X>] [type <T>] [precision <P>] [<keys>]`. The
 * per-clause cursor (`i`, `block_end`, `rule`, `channel`) lives in the object so the token
 * handlers stay small.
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
     * @brief Parses every `--output` (alias `--fileoutput`, `--FO`) clause in order.
     * @throws std::runtime_error on a malformed clause.
     */
    void parse() {
        int search = 0;
        for ( ;; ) {
            const int oi = PHOENIX::CLIO::findInArgv(
                std::vector<std::string>{ "output", "fileoutput", "FO" }, argc, argv, search, "--" );
            if ( oi == -1 ) break;
            block_end = PHOENIX::CLIO::keywordBlockEnd( argc, argv, oi + 1 );
            i = oi + 1;
            i = nextNonSeparator( i );
            search = block_end;
            if ( i < block_end ) parseClause();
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
     * @return [bool] true after a bare `--output ... every <X>`.
     */
    bool cadenceGiven() const { return cadence_given; }

private:
    SystemParameters& sys;      ///< Parameters being filled.
    int               argc;     ///< Argument count.
    char**            argv;     ///< Argument vector.
    int               i = 0;    ///< Cursor into argv within the current clause.
    int               block_end = 0; ///< One past the last token of the current clause.
    OutputRule*       rule = nullptr; ///< Phase rule the current clause configures, or nullptr.
    bool              is_channel = false; ///< The current clause targets a measurement channel.
    OutputChannel     channel = OutputChannel::Gui; ///< Channel the current clause targets.
    bool              cadence_given = false; ///< A target-less clause set the global cadence.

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
        if ( i >= block_end ) throw std::runtime_error( std::string( "--output matrices " ) + what + " needs a value." );
        char* end = nullptr;
        const long v = std::strtol( argv[i], &end, 10 );
        if ( end == argv[i] || *end != '\0' || v < 0 )
            throw std::runtime_error( std::string( "--output matrices " ) + what + " expects a non-negative integer." );
        ++i;
        return (int)v;
    }

    /**
     * @brief Names the phase rule a word selects.
     * @param[in] w [const std::string&] `initial`, `final`, `interval` or `matrices`.
     * @return [OutputRule*] The rule, or nullptr for any other word.
     */
    OutputRule* phaseRule( const std::string& w ) {
        if ( w == "initial" )  return &sys.output_plan.initial;
        if ( w == "final" )    return &sys.output_plan.final_rule;
        if ( w == "interval" ) return &sys.output_plan.interval;
        if ( w == "matrices" ) return &sys.output_plan.matrices;
        return nullptr;
    }

    /**
     * @brief Switches a measurement channel off.
     * @param[in] ch [OutputChannel] Channel to disable.
     */
    void disableChannel( OutputChannel ch ) {
        sys.output_schedule.set( ch, Cadence{ 0.0, CadenceUnit::Seconds, false } );
    }

    /**
     * @brief Switches an output phase off.
     * @param[in,out] target [OutputRule&] Phase rule to disable; disabling `matrices` also clears the history flag.
     */
    void disablePhase( OutputRule& target ) {
        target.configured = true;
        target.enabled = false;
        if ( &target == &sys.output_plan.matrices ) sys.do_output_history_matrix = false;
    }

    /**
     * @brief Handles a bare `--output never`: no file output at all.
     */
    void disableEverything() {
        sys.output_disabled = true;
        sys.output_keys = { "never" };
        sys.do_output_history_matrix = false;
        sys.output_plan.initial.configured = true;    sys.output_plan.initial.enabled = false;
        sys.output_plan.final_rule.configured = true; sys.output_plan.final_rule.enabled = false;
        sys.output_plan.interval.configured = false;
        sys.output_plan.matrices.configured = false;
        for ( OutputChannel ch : { OutputChannel::Points, OutputChannel::Cuts, OutputChannel::Stats,
                                   OutputChannel::History, OutputChannel::Series } )
            disableChannel( ch );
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
            throw std::runtime_error( "--output has moved the cadence after WHAT. "
                                      "Use `--output <WHAT> every <X>` (e.g. `--output all every 5ps`)." );

        int last = block_end - 1;
        while ( last > i && isBlockSeparator( argv[last] ) ) --last;
        if ( first == "never" || ( last > i && std::string( argv[last] ) == "never" ) ) {
            parseNever();
            return;
        }

        if ( first == "at" ) {
            parseAt();
            return;
        }

        selectTarget( first );
        while ( i < block_end ) {
            if ( isBlockSeparator( argv[i] ) ) { ++i; continue; }
            parseToken();
        }
    }

    /**
     * @brief Parses `--output at <t>`: one full-matrix dump when the run reaches time @p t.
     * @throws std::runtime_error on a missing, negative or trailing token.
     */
    void parseAt() {
        ++i;
        i = nextNonSeparator( i );
        if ( i >= block_end ) throw std::runtime_error( "--output at needs a time value, e.g. `--output at 50ps`." );
        const Type::real t = sys.parseQuantityArg( argv[i], Units::Dim::Time, "--output at" );
        if ( t < Type::real( 0 ) ) throw std::runtime_error( "--output at must be >= 0." );
        ++i;
        i = nextNonSeparator( i );
        if ( i < block_end )
            throw std::runtime_error( "--output at takes a single time; repeat the clause for more (`--output at 10ps --output at 20ps`)." );
        sys.output_at_times.push_back( t );
        std::sort( sys.output_at_times.begin(), sys.output_at_times.end() );
        sys.output_at_times.erase( std::unique( sys.output_at_times.begin(), sys.output_at_times.end() ), sys.output_at_times.end() );
    }

    /**
     * @brief Parses `--output [global] type <fmt> | precision <n>`, which sets the file-handler defaults.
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
                if ( i >= block_end ) throw std::runtime_error( "--output type needs a format (npy, ash, txt)." );
                sys.filehandler.outputFiletype = normalizeFormat( argv[i] );
                sys.filehandler.outputFiletypeExplicit = true;
                ++i;
            } else if ( kw == "precision" ) {
                ++i;
                i = nextNonSeparator( i );
                if ( i >= block_end ) throw std::runtime_error( "--output precision needs an integer." );
                sys.filehandler.fileout_precision = parsePrecision( argv[i] );
                ++i;
            } else {
                throw std::runtime_error( "--output global accepts only `type` and `precision`; got '" + kw + "'." );
            }
        }
    }

    /**
     * @brief Parses a clause that switches something off: `never`, `<PHASE> never`, `<CHANNEL> never` or `<names> never`.
     * @throws std::runtime_error when `never` is combined with a phase or channel and further words.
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
        OutputRule*   nrule = phaseRule( words[0] );
        OutputChannel nchan{};
        const bool    is_ch = parseOutputChannel( words[0], nchan );
        if ( words.size() > 1 ) {
            if ( nrule || is_ch )
                throw std::runtime_error(
                    "--output " + words[0] + ": `never` must directly follow the output it "
                    "switches off, so give it its own clause (`--output " + words[0] +
                    " never`, or `--output stats never` for a channel). To exclude a single "
                    "matrix from an output, use `not`: `--output " + words[0] +
                    " all not <name>`." );
            excludeKeys( words );
        } else if ( nrule ) {
            disablePhase( *nrule );
        } else if ( is_ch ) {
            disableChannel( nchan );
        } else {
            excludeKeys( words );
        }
    }

    /**
     * @brief Resolves the clause's target from its first token and consumes that token.
     * Sets `rule` for a phase, `is_channel`/`channel` for a measurement channel, and leaves both
     * empty for a clause that configures the global selection.
     * @param[in] first [const std::string&] First token of the clause.
     */
    void selectTarget( const std::string& first ) {
        rule = nullptr;
        is_channel = false;
        channel = OutputChannel::Gui;
        if ( first == "initial" ) {
            rule = &sys.output_plan.initial; rule->configured = true; rule->enabled = true; ++i;
        } else if ( first == "final" ) {
            rule = &sys.output_plan.final_rule; rule->configured = true; rule->enabled = true; ++i;
        } else if ( first == "interval" ) {
            rule = &sys.output_plan.interval; rule->configured = true; rule->enabled = true; ++i;
        } else if ( first == "matrices" ) {
            rule = &sys.output_plan.matrices; rule->configured = true; rule->enabled = true;
            sys.do_output_history_matrix = true; ++i;
        } else if ( parseOutputChannel( first, channel ) ) {
            is_channel = true; ++i;
        }
    }

    /**
     * @brief Parses the token at the cursor within a targeted clause.
     * @throws std::runtime_error on a token that is not valid for the clause's target.
     */
    void parseToken() {
        const std::string tok = argv[i];

        if ( switchChannel( tok ) ) return;
        if ( tok == "every" ) { parseEvery(); return; }
        if ( tok == "exactly" )
            throw std::runtime_error( "--output `exactly` must follow an `every <X>` cadence." );
        if ( tok == "type" || tok == "precision" ) { parseFormatOption( tok ); return; }
        if ( rule == &sys.output_plan.matrices && parseMatricesOption( tok ) ) return;
        if ( rule == &sys.output_plan.interval && tok == "matrices" ) { ++i; return; }

        if ( is_channel )
            throw std::runtime_error( "--output channel '" + tok + "' is not a channel keyword; use `every <X>` after a channel." );
        if ( tok == "never" )
            throw std::runtime_error( "--output `never` must be the last token of its clause "
                                      "(`--output <WHAT> never`, or `never` alone)." );

        std::vector<std::string>& dst = rule ? rule->keys : sys.output_keys;
        if ( tok == "not" && dst.empty() ) dst = kDefaultSelection;
        appendSelectionToken( dst, tok );
        ++i;
    }

    /**
     * @brief Handles a channel name inside the clause, which retargets the following `every`.
     * @param[in] tok [const std::string&] Token at the cursor.
     * @return [bool] true when the token was a channel name and has been consumed.
     */
    bool switchChannel( const std::string& tok ) {
        if ( is_channel ) {
            OutputChannel next_ch;
            if ( parseOutputChannel( tok, next_ch ) ) { channel = next_ch; ++i; return true; }
        }
        if ( !rule && !is_channel ) {
            OutputChannel possible;
            if ( parseOutputChannel( tok, possible ) ) {
                const int j = nextNonSeparator( i + 1 );
                if ( j < block_end && std::string( argv[j] ) == "every" ) {
                    is_channel = true; channel = possible; ++i; return true;
                }
            }
        }
        return false;
    }

    /**
     * @brief Parses `every <X>[unit] ...` and applies it to the clause's target.
     * @throws std::runtime_error when no cadence follows `every`.
     */
    void parseEvery() {
        bool found = false; Cadence parsed{};
        const int after = parseCadenceClause( argv, i, block_end, "--output", found, parsed );
        if ( !found ) throw std::runtime_error( "--output every needs a cadence." );
        if ( is_channel ) sys.output_schedule.set( channel, parsed );
        else if ( rule == &sys.output_plan.matrices ) {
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
     * @throws std::runtime_error on a measurement channel, a missing value or a bad value.
     */
    void parseFormatOption( const std::string& tok ) {
        if ( is_channel )
            throw std::runtime_error( "--output type/precision applies to matrix outputs, not a measurement channel." );
        ++i;
        i = nextNonSeparator( i );
        if ( i >= block_end )
            throw std::runtime_error( "--output " + tok + " needs a value." );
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
            if ( i >= block_end ) throw std::runtime_error( "--output matrices " + tok + " needs a time value." );
            const Type::real v = sys.parseQuantityArg( argv[i], Units::Dim::Time, ("--output matrices " + tok).c_str() );
            if ( v < Type::real( 0 ) )
                throw std::runtime_error( "--output matrices " + tok + " must be >= 0." );
            if ( tok == "time" ) sys.output_history_start_time = v;
            else                  sys.output_history_end_time = v;
            ++i;
            return true;
        }
        if ( tok == "batch" ) {
            ++i;
            i = nextNonSeparator( i );
            if ( i >= block_end ) throw std::runtime_error( "--output matrices batch needs a name." );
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
