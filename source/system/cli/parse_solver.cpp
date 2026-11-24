/**
 * @file parse_solver.cpp
 * @brief The `--solver` clause parser of SystemParameters.
 */

#include <stdexcept>
#include <string>
#include "system/system_parameters.hpp"
#include "dsl/stencil_emitter.hpp"
#include "solver/iterator_info.hpp"
#include "misc/string_util.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief True when a token is a value rather than a flag or a config-file separator.
 * @param[in] t [const char*] Argument token; a null pointer counts as empty.
 * @return [bool] true for a non-empty token that does not start with `-` and is not blank.
 */
bool isValueToken( const char* t ) {
    const std::string s( t ? t : "" );
    return !s.empty() && s[0] != '-' && s.find_first_not_of( " \t" ) != std::string::npos;
}

/**
 * @brief Resolves a scheme name to its registered spelling, ignoring case.
 * @param[in] name [const std::string&] Scheme name as typed, e.g. `rk4`.
 * @return [std::string] The registered key, e.g. `RK4`.
 * @throws std::runtime_error Listing the registered schemes when @p name matches none of them.
 */
std::string canonicalSchemeName( const std::string& name ) {
    const auto& schemes = IteratorInfoRegistry::registry();
    const std::string wanted = Str::toLower( name );
    std::string available;
    for ( const auto& [key, info] : schemes ) {
        if ( Str::toLower( key ) == wanted ) return key;
        available += ( available.empty() ? "" : ", " ) + key;
    }
    if ( schemes.empty() ) return name;
    throw std::runtime_error( "Unknown solver '" + name + "'. Available schemes: " + available + "." );
}

/**
 * @brief Parses a non-negative integer, warning when the text is not one.
 * @param[in] t [const char*] Token to parse.
 * @param[in] what [const char*] Keyword name for the warning.
 * @param[out] out [Type::uint32&] Receives the value on success.
 * @return [bool] true when @p out was set.
 */
bool parseCount( const char* t, const char* what, Type::uint32& out ) {
    const std::string s( t ? t : "" );
    std::size_t consumed = 0;
    try {
        const long long v = std::stoll( s, &consumed );
        if ( consumed == s.size() && !s.empty() && v >= 0 ) {
            out = Type::uint32( v );
            return true;
        }
    } catch ( const std::exception& ) {
    }
    PHOENIX::print::warn( std::string( "--solver " ) + what + ": expected a non-negative integer, got '" + s + "'; ignored." );
    return false;
}

/**
 * @brief Parses the keywords that follow `--solver <scheme>` into a SystemParameters.
 * The keyword cursor `k` is passed by reference to the handlers so a keyword that takes
 * values consumes them.
 */
class SolverClauseParser {
public:
    /**
     * @brief Binds the parser to the parameters it fills.
     * @param[in,out] system [SystemParameters&] Receives the solver choices.
     * @param[in] arg_count [int] Argument count.
     * @param[in] arg_values [char**] Argument vector.
     */
    SolverClauseParser( SystemParameters& system, int arg_count, char** arg_values )
        : sys( system ), argc( arg_count ), argv( arg_values ) {}

    /**
     * @brief Parses the clause that starts at `--solver`.
     * Resets the execution mode and the adaptive flag first, so a later `--solver` replaces an
     * earlier choice instead of merging with it. The scheme name is matched case-insensitively.
     * @param[in] solver_idx [int] Index of the `--solver` token.
     * @throws std::runtime_error When the scheme name is not registered.
     */
    void parse( int solver_idx ) {
        sys.execution_mode          = ExecutionMode::Fused;
        sys.execution_mode_explicit = false;
        sys.use_adaptive_timestep   = false;

        if ( solver_idx + 1 < argc && isValueToken( argv[solver_idx + 1] ) )
            sys.iterator = canonicalSchemeName( argv[solver_idx + 1] );
        else
            PHOENIX::print::warn( "--solver given without a scheme; keeping '" + sys.iterator + "'." );

        for ( int k = solver_idx + 2; k < argc && isValueToken( argv[k] ); ++k )
            parseKeyword( k );

        if ( sys.fused_tile_explicit && sys.execution_mode == ExecutionMode::Sequential ) {
            PHOENIX::print::warn( "--solver tile is only used by fused/auto execution; ignoring it for the sequential path." );
            sys.fused_tile_explicit = false;
        }
        logSummary();
    }

    /**
     * @brief Whether `tol` was given and parsed.
     * @return [bool] true when the tolerance came from the command line.
     */
    bool tolGiven() const { return tol_given; }

private:
    SystemParameters& sys;            ///< Parameters being filled.
    int               argc;           ///< Argument count.
    char**            argv;           ///< Argument vector.
    bool              tol_given = false; ///< `--solver ... tol <t>` was parsed.

    /**
     * @brief True when argv has a value token directly after index @p k.
     * @param[in] k [int] Index of the keyword.
     * @return [bool] true when `argv[k + 1]` exists and is a value token.
     */
    bool hasValue( int k ) const { return k + 1 < argc && isValueToken( argv[k + 1] ); }

    /**
     * @brief Reads the two values after a `subgrid` or `tile` keyword.
     * @param[in] k [int] Index of the keyword.
     * @param[in] what [const char*] Keyword name for warnings.
     * @param[out] c [Type::uint32&] First value.
     * @param[out] r [Type::uint32&] Second value.
     * @return [bool] true when both values were parsed.
     */
    bool pairOk( int k, const char* what, Type::uint32& c, Type::uint32& r ) const {
        if ( k + 2 >= argc || !isValueToken( argv[k + 1] ) || !isValueToken( argv[k + 2] ) ) {
            PHOENIX::print::warn( std::string( "--solver " ) + what + " needs two values; ignored." );
            return false;
        }
        const bool ok_c = parseCount( argv[k + 1], what, c );
        const bool ok_r = parseCount( argv[k + 2], what, r );
        return ok_c && ok_r;
    }

    /**
     * @brief Dispatches the keyword at @p k to its handler.
     * @param[in,out] k [int&] Index of the keyword; advanced past any values it consumes.
     */
    void parseKeyword( int& k ) {
        const std::string kw = argv[k];
        if ( kw == "adaptive" )       sys.use_adaptive_timestep = true;
        else if ( kw == "tol" )       parseTolerance( k );
        else if ( kw == "min" )       parseDtLimit( k, sys.dt_min, "min", "solver minimum dt" );
        else if ( kw == "max" )       parseDtLimit( k, sys.dt_max, "max", "solver maximum dt" );
        else if ( kw == "blocksize" ) parseBlockSize( k );
        else if ( kw == "subgrid" )   parseSubgrid( k );
        else if ( kw == "tile" )      parseTile( k );
        else if ( kw == "nobatch" ) {
            sys.batch_mode     = BatchMode::Off;
            sys.batch_explicit = true;
        }
        else if ( kw == "hamilton" )  parseHamilton( k );
        else if ( kw == "batch" )     parseBatch( k );
        else {
            ExecutionMode mode;
            if ( parseExecutionMode( kw, mode ) ) {
                sys.execution_mode = mode;
                sys.execution_mode_explicit = true;
            } else
                PHOENIX::print::warn( "Unknown --solver keyword '" + kw + "'; ignored." );
        }
    }

    /**
     * @brief Parses `tol <t>`, which also turns adaptive stepping on.
     * @param[in,out] k [int&] Index of the keyword.
     */
    void parseTolerance( int& k ) {
        if ( hasValue( k ) ) {
            bool parsed = true;
            try {
                sys.tolerance = (Type::real)std::stod( argv[k + 1] );
            } catch ( const std::exception& ) {
                parsed = false;
                PHOENIX::print::warn( std::string( "--solver tol: expected a number, got '" ) + argv[k + 1] + "'; ignored." );
            }
            if ( parsed ) {
                tol_given                 = true;
                sys.use_adaptive_timestep = true;
            }
            ++k;
        } else {
            PHOENIX::print::warn( "--solver tol needs a value; ignored." );
        }
    }

    /**
     * @brief Parses `min <dt>` or `max <dt>`, which also turn adaptive stepping on.
     * An explicit `max` also sets `dt_max_explicit`, so the solver keeps it instead of deriving the
     * scheme's stability bound.
     * @param[in,out] k [int&] Index of the keyword.
     * @param[out] limit [Type::real&] Receives the timestep bound.
     * @param[in] keyword [const char*] Keyword name for the warning.
     * @param[in] label [const char*] Quantity label for unit-conversion messages.
     */
    void parseDtLimit( int& k, Type::real& limit, const char* keyword, const char* label ) {
        if ( hasValue( k ) ) {
            limit = sys.parseQuantityArg( argv[k + 1], Units::Dim::Time, label );
            if ( &limit == &sys.dt_max ) sys.dt_max_explicit = true;
            sys.use_adaptive_timestep = true;
            ++k;
        } else {
            PHOENIX::print::warn( std::string( "--solver " ) + keyword + " needs a time value; ignored." );
        }
    }

    /**
     * @brief Parses `blocksize <n>`.
     * @param[in,out] k [int&] Index of the keyword.
     */
    void parseBlockSize( int& k ) {
        Type::uint32 v = sys.block_size;
        if ( hasValue( k ) && parseCount( argv[k + 1], "blocksize", v ) ) {
            sys.block_size          = v;
            sys.block_size_explicit = true;
            ++k;
        }
    }

    /**
     * @brief Parses `subgrid <columns> <rows>`.
     * @param[in,out] k [int&] Index of the keyword.
     */
    void parseSubgrid( int& k ) {
        Type::uint32 c = 0, r = 0;
        if ( pairOk( k, "subgrid", c, r ) ) {
            sys.p.subgrids_columns = c;
            sys.p.subgrids_rows    = r;
            sys.subgrids_explicit  = true;
            k += 2;
        }
    }

    /**
     * @brief Parses `tile <columns> <rows>`.
     * @param[in,out] k [int&] Index of the keyword.
     */
    void parseTile( int& k ) {
        Type::uint32 c = 0, r = 0;
        if ( pairOk( k, "tile", c, r ) ) {
            sys.fused_tile_c        = c;
            sys.fused_tile_r        = r;
            sys.fused_tile_explicit = true;
            k += 2;
        }
    }

    /**
     * @brief Parses `hamilton <stencil>`.
     * @param[in,out] k [int&] Index of the keyword.
     */
    void parseHamilton( int& k ) {
        if ( hasValue( k ) ) {
            const std::string canonical = PHOENIX::DSL::canonicalHamiltonianStencil( argv[k + 1] );
            if ( canonical.empty() ) {
                PHOENIX::print::warn( std::string( "--solver hamilton: expected 5cell | 9cell | 9cell4th, got '" ) +
                                      argv[k + 1] + "'; ignored." );
            } else {
                sys.hamilton_stencil          = canonical;
                sys.hamilton_stencil_explicit = true;
                ++k;
            }
        } else {
            PHOENIX::print::warn( "--solver hamilton needs a stencil name (5cell | 9cell | 9cell4th); ignored." );
        }
    }

    /**
     * @brief Parses `batch <N> | auto | nobatch | off`.
     * @param[in,out] k [int&] Index of the keyword.
     */
    void parseBatch( int& k ) {
        if ( !hasValue( k ) ) {
            PHOENIX::print::warn( "--solver batch needs <N> | auto | nobatch; ignored." );
            return;
        }
        const std::string arg = argv[k + 1];
        if ( arg == "auto" ) {
            sys.batch_mode     = BatchMode::Auto;
            sys.batch_explicit = true;
            ++k;
        } else if ( arg == "nobatch" || arg == "off" ) {
            sys.batch_mode     = BatchMode::Off;
            sys.batch_explicit = true;
            ++k;
        } else {
            Type::uint32 v = 0;
            if ( parseCount( argv[k + 1], "batch", v ) ) {
                sys.batch_mode     = ( v == 0 ) ? BatchMode::Off : BatchMode::Fixed;
                sys.batch_steps    = v;
                sys.batch_explicit = true;
                ++k;
            }
        }
    }

    /**
     * @brief Logs the solver choices that were given explicitly.
     */
    void logSummary() const {
        std::string log = "Solver: " + sys.iterator + " (" + executionModeName( sys.execution_mode );
        if ( sys.use_adaptive_timestep ) log += ", adaptive";
        if ( tol_given )                 log += ", tol " + PHOENIX::CLIO::to_str( sys.tolerance );
        if ( sys.block_size_explicit )   log += ", blocksize " + std::to_string( sys.block_size );
        if ( sys.subgrids_explicit )     log += ", subgrid " + std::to_string( sys.p.subgrids_columns ) + "x" + std::to_string( sys.p.subgrids_rows );
        if ( sys.fused_tile_explicit )   log += ", tile " + std::to_string( sys.fused_tile_c ) + "x" + std::to_string( sys.fused_tile_r );
        if ( sys.hamilton_stencil_explicit ) log += ", hamilton " + sys.hamilton_stencil;
        if ( sys.batch_explicit ) {
            log += ", batch ";
            log += ( sys.batch_mode == BatchMode::Off ) ? std::string( "off" )
                 : ( sys.batch_mode == BatchMode::Auto ) ? std::string( "auto" )
                                                         : std::to_string( sys.batch_steps );
        }
        log += ")";
        PHOENIX::print::info( log );
    }
};

}

void SystemParameters::parseSolverClause( int argc, char** argv ) {
    p.subgrids_columns = 0;
    p.subgrids_rows = 0;
    bool solver_tol_given = false;
    const int solver_idx = PHOENIX::CLIO::findInArgvLast( "--solver", argc, argv );
    if ( solver_idx != -1 ) {
        SolverClauseParser parser( *this, argc, argv );
        parser.parse( solver_idx );
        solver_tol_given = parser.tolGiven();
    }

    if ( use_adaptive_timestep ) {
        PHOENIX::print::info( "Adaptive timestep enabled (tolerance "
                              + PHOENIX::CLIO::to_str( tolerance )
                              + ( solver_tol_given ? "" : " [default; pass --solver <scheme> adaptive tol <t> to change]" ) + ")" );
    }
}

}
