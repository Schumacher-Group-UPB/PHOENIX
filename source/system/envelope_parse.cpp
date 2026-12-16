/**
 * @file envelope_parse.cpp
 * @brief Command-line parsing of envelope slots and the unit-aware quantity reader.
 */

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/envelope.hpp"

namespace {

using Env = PHOENIX::Envelope;

/**
 * @brief One temporal clause as written on the command line.
 */
struct TemporalSpec {
    std::string type = "iexp"; ///< Temporal kind keyword, or `constant`.
    PHOENIX::Type::real t0 = 0; ///< Centre time in ps.
    PHOENIX::Type::real sigma = 0; ///< Width in ps.
    PHOENIX::Type::real freq = 0; ///< Frequency in 1/ps, or the power of a Gauss profile.
    std::string load_path; ///< Source file of a loaded temporal profile; empty for a generated one.
};

/**
 * @brief The parameters of one generated spatial term, collected from its keywords.
 */
struct SpatialSpec {
    PHOENIX::Type::real width_x = 0; ///< Width along x.
    PHOENIX::Type::real width_y = 0; ///< Width along y.
    PHOENIX::Type::real pos_x = 0; ///< Centre x.
    PHOENIX::Type::real pos_y = 0; ///< Centre y.
    PHOENIX::Type::real exponent = 1.0; ///< Profile exponent.
    PHOENIX::Type::real k0_x = 0.0; ///< Momentum along x.
    PHOENIX::Type::real k0_y = 0.0; ///< Momentum along y.
    std::string charge = "none"; ///< Topological charge text.
    std::string type = "gauss"; ///< Spatial shape keyword, possibly several joined by `+`.
    std::vector<TemporalSpec> temporals; ///< Temporal clauses in the order written.
    Env::AdsMode ads_mode = Env::AdsMode::None; ///< Adaptive time-stepping mode of the term.
    PHOENIX::Type::real ads_value = 0.0; ///< Timestep in ps for `AdsMode::Value`.
    Env::Move move = Env::Move::None; ///< Motion kind of the term.
    PHOENIX::Type::real move_p[4] = { 0.0, 0.0, 0.0, 0.0 }; ///< Motion parameters.
    std::vector<PHOENIX::Type::real> move_points; ///< Flat (t, x, y) triples of a custom motion.
    std::string move_path; ///< Source file of a custom motion.
    std::string expr; ///< Formula of an `expr` term.
    bool has_expr = false; ///< An `expr` keyword was given (its formula may still be empty, which is an error).
    std::string shape_keyword; ///< Last shape-only keyword given (width, pos, ...), to reject it next to `expr`.
};

/**
 * @brief Parses a custom-move spec into flat (t, x, y) triples.
 * @param[in] spec [const std::string&] Values separated by commas, whitespace or semicolons.
 * @return [std::vector<PHOENIX::Type::real>] The parsed numbers in order.
 */
std::vector<PHOENIX::Type::real> parseMovePoints( const std::string& spec ) {
    std::vector<PHOENIX::Type::real> out;
    std::string cur;
    auto flush = [&]() {
        if ( cur.empty() ) return;
        out.push_back( (PHOENIX::Type::real)std::strtod( cur.c_str(), nullptr ) );
        cur.clear();
    };
    for ( char ch : spec ) {
        if ( ch == ',' || ch == ' ' || ch == '\t' || ch == ';' )
            flush();
        else
            cur.push_back( ch );
    }
    flush();
    return out;
}

/**
 * @brief Cursor over the argument vector that parses the clauses of one envelope slot.
 * Every method advances `index` exactly as far as the clause it consumes.
 */
class SlotParser {
   public:
    int index = 0; ///< Position in the argument vector.

    /**
     * @brief Binds the parser to an argument vector and a slot name.
     * @param[in] argc_ [int] Argument count.
     * @param[in] argv_ [char**] Argument vector.
     * @param[in] key_ [const std::string&] Slot name used as the prefix of every parameter name in messages.
     */
    SlotParser( int argc_, char** argv_, const std::string& key_ ) : argc( argc_ ), argv( argv_ ), key( key_ ) {}

    /**
     * @brief Reads the next token as a number; the whole token must be numeric (`2x` is an error).
     * @param[in] name [const std::string&] Parameter name used in the message.
     * @return [PHOENIX::Type::real] The value; zero when the arguments are exhausted.
     * @throws std::runtime_error When the token is not a number.
     */
    PHOENIX::Type::real readNumber( const std::string& name ) {
        const std::string text = PHOENIX::CLIO::getNextStringInput( argv, argc, name, index );
        if ( text.empty() ) return 0.0;
        char* end = nullptr;
        const double value = std::strtod( text.c_str(), &end );
        if ( end == text.c_str() || *end != '\0' )
            throw std::runtime_error( "Envelope " + key + ": '" + text + "' is not a number (" + name + ")." );
        return (PHOENIX::Type::real)value;
    }

    /**
     * @brief Parses one spatial term written as `load <path> <amp> <behaviour>` and appends it.
     * @param[in,out] ret [Env&] Envelope receiving the term.
     */
    void parseLoadedTerm( Env& ret ) {
        auto path = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_path", index );
        PHOENIX::print::debug( "Queuing envelope '" + key + "' to be loaded from file: '" + path + "'", PHOENIX::print::Style::Secondary );
        PHOENIX::Type::real amp = readNumber( key + "_amp" );
        auto sbehavior = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_behaviour", index );
        ret.addSpacial( path, amp, sbehavior );
    }

    /**
     * @brief Parses one generated spatial term with its keyword clauses and appends it with its temporals.
     * @param[in,out] ret [Env&] Envelope receiving the term, its motion and its temporal components.
     * @throws std::runtime_error When the behaviour is followed by something that is not a keyword.
     */
    void parseNamedTerm( Env& ret ) {
        PHOENIX::Type::real amp = readNumber( key + "_amp" );
        auto sbehavior = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_behaviour", index );

        const auto syntax_peek = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_syntax_peek", index );
        const bool is_keyword = ( syntax_peek == "width" || syntax_peek == "pos" ||
                                  syntax_peek == "exponent" || syntax_peek == "charge" || syntax_peek == "type" ||
                                  syntax_peek == "momenta" || syntax_peek == "time" || syntax_peek == "ads" ||
                                  syntax_peek == "move" || syntax_peek == "compute" || syntax_peek == "cache_after" ||
                                  syntax_peek == "expr" );
        if ( !is_keyword && !syntax_peek.empty() && syntax_peek[0] != '-' )
            throw std::runtime_error( "Envelope " + key + ": expected a keyword after the behaviour, got '" + syntax_peek +
                                      "'. Envelope parameters are named (width, pos, exponent, charge, type, momenta, ads, "
                                      "time, move, compute, cache_after, expr), e.g. `--envelope " + key + " 1 add width 10 10 pos 0 0`." );
        if ( !is_keyword && !syntax_peek.empty() ) index--;

        SpatialSpec s;
        if ( is_keyword ) parseKeyword( syntax_peek, s, ret );
        while ( is_keyword ) {
            auto kw = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_kw", index );
            if ( !parseKeyword( kw, s, ret ) ) {
                index--;
                break;
            }
        }

        if ( s.has_expr ) {
            if ( !s.shape_keyword.empty() )
                throw std::runtime_error( "Envelope " + key + ": an `expr` term is evaluated in absolute coordinates and cannot be combined with `" +
                                          s.shape_keyword + "`; put the shape into the formula." );
            ret.addSpacialExpression( s.expr, amp, sbehavior );
        } else {
            ret.addSpacial( amp, s.width_x, s.width_y, s.pos_x, s.pos_y, s.exponent, s.type, sbehavior, s.charge, s.k0_x, s.k0_y, s.ads_mode, s.ads_value );
        }
        if ( s.move != Env::Move::None )
            ret.addMove( s.move, s.move_p[0], s.move_p[1], s.move_p[2], s.move_p[3], std::move( s.move_points ), s.move_path );
        PHOENIX::print::debug( "Added spatial component to envelope '" + key + "'", PHOENIX::print::Style::Secondary );

        if ( s.temporals.empty() ) {
            ret.addTemporal( 0, 0, 0, "constant" );
        } else {
            for ( const TemporalSpec& ts : s.temporals )
                addTemporalSpec( ret, ts );
        }
    }

    /**
     * @brief Parses the `time ...` clauses that follow a loaded spatial term.
     * Appends a constant temporal component when none is present.
     * @param[in] time [bool] False to ignore `time` clauses.
     * @param[in,out] ret [Env&] Envelope receiving the temporal components.
     */
    void parseTrailingTemporals( bool time, Env& ret ) {
        bool temporal_seen = false;
        while ( true ) {
            auto next = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_next", index );
            if ( not time or next != "time" ) {
                index--;
                break;
            }
            temporal_seen = true;
            TemporalSpec ts;
            parseTemporalClause( ts );
            if ( !ts.load_path.empty() )
                PHOENIX::print::debug( "Queuing temporal envelope '" + key + "' to be loaded from file: '" + ts.load_path + "'", PHOENIX::print::Style::Secondary );
            addTemporalSpec( ret, ts );
        }
        if ( !temporal_seen )
            ret.addTemporal( 0, 0, 0, "constant" );
    }

   private:
    int argc; ///< Argument count.
    char** argv; ///< Argument vector.
    const std::string& key; ///< Slot name used as the prefix of every parameter name in messages.

    /**
     * @brief Appends a parsed temporal clause to the envelope.
     * @param[in,out] ret [Env&] Envelope receiving the component.
     * @param[in] ts [const TemporalSpec&] Clause to append; a loaded one is queued by path.
     */
    void addTemporalSpec( Env& ret, const TemporalSpec& ts ) {
        if ( !ts.load_path.empty() ) {
            ret.addTemporal( ts.load_path );
        } else {
            ret.addTemporal( ts.t0, ts.sigma, ts.freq, ts.type );
            PHOENIX::print::debug( "Added temporal component '" + ts.type + "' to envelope '" + key + "'", PHOENIX::print::Style::Secondary );
        }
    }

    /**
     * @brief Parses the body of a `time` clause: `load <path>`, or an optional kind with named or positional values.
     * @param[in,out] ts [TemporalSpec&] Receives the parsed clause.
     * @throws std::runtime_error When the kind is unknown or a generated profile has no positive sigma.
     */
    void parseTemporalClause( TemporalSpec& ts ) {
        auto peek = [&]() -> std::string {
            return ( index < argc && argv[index] ) ? std::string( argv[index] ) : std::string();
        };
        auto next = [&]() -> std::string {
            return PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_time", index );
        };

        const std::string first = peek();
        if ( first == "load" ) {
            ++index;
            ts.load_path = next();
            return;
        }
        if ( !first.empty() && first[0] != '-' && Env::TemporalFromString.count( first ) ) {
            ts.type = first;
            ++index;
        }

        bool saw_keyword = false;
        while ( index < argc && argv[index] && argv[index][0] != '-' ) {
            const std::string kw = argv[index];
            if ( kw == "t0" ) {
                ++index;
                ts.t0 = Env::readQuantity( argv, argc, key + "_t0", index, "ps" );
                saw_keyword = true;
            } else if ( kw == "sigma" ) {
                ++index;
                ts.sigma = Env::readQuantity( argv, argc, key + "_sigma", index, "ps" );
                saw_keyword = true;
            } else if ( kw == "freq" ) {
                ++index;
                ts.freq = Env::readQuantity( argv, argc, key + "_freq", index, "1/ps" );
                saw_keyword = true;
            } else if ( kw == "type" ) {
                ++index;
                ts.type = next();
                saw_keyword = true;
            } else {
                break;
            }
        }

        if ( !saw_keyword && index < argc && argv[index] && argv[index][0] != '-' && argv[index][0] != ' ' ) {
            ts.t0 = Env::readQuantity( argv, argc, key + "_t0", index, "ps" );
            ts.sigma = Env::readQuantity( argv, argc, key + "_sigma", index, "ps" );
            ts.freq = Env::readQuantity( argv, argc, key + "_freq", index, "1/ps" );
        }

        if ( !Env::TemporalFromString.count( ts.type ) && ts.type != "constant" )
            throw std::runtime_error( "Envelope " + key + ": unknown temporal kind '" + ts.type
                                      + "' (expected iexp, cos, gauss or constant)." );
        if ( ts.type != "constant" && ts.sigma <= 0 )
            throw std::runtime_error( "Envelope " + key + ": time " + ts.type
                                      + " needs `sigma <width>` > 0 (or use `time constant`)." );
    }

    /**
     * @brief Parses the value of an `ads` clause: a mode keyword or a timestep in ps.
     * @param[in,out] s [SpatialSpec&] Receives `ads_mode` and `ads_value`.
     * @throws std::runtime_error When the value is neither a keyword nor a number.
     */
    void parseAds( SpatialSpec& s ) {
        auto ads_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_ads", index );
        if ( ads_str.size() >= 2 && ads_str.substr( ads_str.size() - 2 ) == "ps" )
            ads_str.erase( ads_str.size() - 2 );
        const auto ads_it = Env::AdsModeFromString.find( ads_str );
        if ( ads_it != Env::AdsModeFromString.end() ) {
            s.ads_mode = ads_it->second;
        } else {
            s.ads_mode = Env::AdsMode::Value;
            try {
                s.ads_value = std::stod( ads_str );
            } catch ( const std::exception& ) {
                std::string valid;
                for ( const auto& entry : Env::AdsModeFromString )
                    valid += ( valid.empty() ? "" : ", " ) + entry.first;
                throw std::runtime_error( "Envelope " + key + ": unknown ads value '" + ads_str +
                                          "' (expected a timestep in ps or one of: " + valid + ")." );
            }
        }
    }

    /**
     * @brief Parses the value of a `move` clause: the kind, its parameters and, for a custom move, the path or points.
     * An unknown kind is reported through `print::error` and leaves the term without motion.
     * @param[in,out] s [SpatialSpec&] Receives the motion fields.
     */
    void parseMove( SpatialSpec& s ) {
        const std::string kind_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_move_kind", index );
        auto move_it = Env::MoveFromString.find( kind_str );
        if ( move_it == Env::MoveFromString.end() ) {
            PHOENIX::print::error( "Envelope " + key + ": unknown move kind '" + kind_str +
                                   "' (none|linear|orbit|oscillate|rotate)" );
            return;
        }
        s.move = move_it->second;
        const char* units[4] = { "", "", "", "" };
        switch ( s.move ) {
            case Env::Move::Linear:    units[0] = "mum/ps"; units[1] = "mum/ps"; break;
            case Env::Move::Orbit:     units[0] = "mum";    units[1] = "1/ps";   break;
            case Env::Move::Oscillate: units[0] = "mum";    units[1] = "mum";    units[2] = "1/ps"; break;
            case Env::Move::Rotate:    units[0] = "1/ps";   break;
            case Env::Move::None:      break;
        }
        const int arity = envelopeMoveArity( s.move );
        for ( int a = 0; a < arity; ++a )
            s.move_p[a] = Env::readQuantity( argv, argc, key + "_move_p" + std::to_string( a ), index, units[a] );
        if ( s.move == Env::Move::Custom ) {
            const std::string spec = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_move_custom", index );
            if ( spec == "load" ) {
                s.move_path = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_move_custom_path", index );
            } else {
                s.move_points = parseMovePoints( spec );
                if ( s.move_points.empty() || s.move_points.size() % 3 != 0 )
                    PHOENIX::print::error( "Envelope " + key
                        + ": custom move needs a comma-separated list of t,x,y triples" );
            }
        }
    }

    /**
     * @brief Parses one keyword of a spatial term and its values.
     * @param[in] kw [const std::string&] The keyword.
     * @param[in,out] s [SpatialSpec&] Term fields the keyword writes to.
     * @param[in,out] ret [Env&] Envelope receiving the slot-level `compute` and `cache_after` settings.
     * @return [bool] False when @p kw is not a term keyword; nothing is consumed in that case.
     */
    bool parseKeyword( const std::string& kw, SpatialSpec& s, Env& ret ) {
        if ( kw == "width" || kw == "pos" || kw == "exponent" || kw == "charge" || kw == "type" || kw == "momenta" || kw == "ads" || kw == "move" )
            s.shape_keyword = kw;
        if ( kw == "width" ) {
            s.width_x = Env::readQuantity( argv, argc, key + "_width_x", index, "mum" );
            s.width_y = Env::readQuantity( argv, argc, key + "_width_y", index, "mum" );
        } else if ( kw == "pos" ) {
            s.pos_x = Env::readQuantity( argv, argc, key + "_X", index, "mum" );
            s.pos_y = Env::readQuantity( argv, argc, key + "_Y", index, "mum" );
        } else if ( kw == "exponent" ) {
            s.exponent = readNumber( key + "_exponent" );
        } else if ( kw == "charge" ) {
            s.charge = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_m", index );
        } else if ( kw == "type" ) {
            s.type = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_type", index );
        } else if ( kw == "momenta" ) {
            s.k0_x = Env::readQuantity( argv, argc, key + "_k0_x", index, "1/mum" );
            s.k0_y = Env::readQuantity( argv, argc, key + "_k0_y", index, "1/mum" );
        } else if ( kw == "expr" ) {
            s.expr = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_expr", index );
            s.has_expr = true;
        } else if ( kw == "time" ) {
            TemporalSpec ts;
            parseTemporalClause( ts );
            if ( !ts.load_path.empty() )
                PHOENIX::print::debug( "Queuing temporal envelope '" + key + "' to be loaded from file: '" + ts.load_path + "'", PHOENIX::print::Style::Secondary );
            s.temporals.push_back( std::move( ts ) );
        } else if ( kw == "ads" ) {
            parseAds( s );
        } else if ( kw == "move" ) {
            parseMove( s );
        } else if ( kw == "compute" ) {
            const std::string mode_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_compute", index );
            auto mode_it = Env::ComputeModeFromString.find( mode_str );
            if ( mode_it == Env::ComputeModeFromString.end() )
                PHOENIX::print::error( "Envelope " + key + ": unknown compute mode '" + mode_str +
                                       "' (auto|cached|device)" );
            else
                ret.compute_mode = mode_it->second;
        } else if ( kw == "cache_after" ) {
            const std::string n = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_cache_after", index );
            ret.cache_after_steps = std::max( 0, std::atoi( n.c_str() ) );
        } else {
            return false;
        }
        return true;
    }
};

}

PHOENIX::Envelope PHOENIX::Envelope::fromCommandlineArguments( int argc, char** argv, const std::string& key, const bool time ) {
    return fromCommandlineArguments( argc, argv, std::vector<std::string>{ key }, time );
}

const PHOENIX::Units::UnitSystem* PHOENIX::Envelope::s_units_ = nullptr;

void PHOENIX::Envelope::setUnitSystem( const PHOENIX::Units::UnitSystem* units ) { s_units_ = units; }

PHOENIX::Type::real PHOENIX::Envelope::readQuantity( char** argv, int argc, const std::string& name,
                                                     int& index, const char* unitExpr ) {
    const std::string text = PHOENIX::CLIO::getNextStringInput( argv, argc, name, index );
    if ( !s_units_ ) return (PHOENIX::Type::real)std::strtod( text.c_str(), nullptr );
    std::string     err;
    auto            expected = s_units_->parse( unitExpr, err );
    if ( !expected ) return (PHOENIX::Type::real)std::strtod( text.c_str(), nullptr );
    double                 out = 0.0;
    PHOENIX::Units::Conversion conv;
    if ( !PHOENIX::Units::parseQuantity( *s_units_, text, *expected, out, err, &conv ) ) {
        PHOENIX::print::error( "Envelope " + name + ": " + err );
        return (PHOENIX::Type::real)std::strtod( text.c_str(), nullptr );
    }
    if ( conv.applied )
        PHOENIX::print::info( "Unit conversion: " + name + " = " + conv.input + "  ->  "
                                  + PHOENIX::Units::formatNumber( out ) + " " + expected->toString(),
                              PHOENIX::print::Style::Secondary );
    return (PHOENIX::Type::real)out;
}

PHOENIX::Envelope PHOENIX::Envelope::fromCommandlineArguments( int argc, char** argv, const std::vector<std::string>& all_keys, const bool time ) {
    PHOENIX::Envelope ret;
    const auto& key = all_keys.front();
    SlotParser parser( argc, argv, key );

    while ( ( parser.index = PHOENIX::CLIO::findInArgv( all_keys, argc, argv, parser.index, "--" ) ) != -1 ) {
        PHOENIX::print::debug( "Parsing envelope '" + key + "'", PHOENIX::print::Style::Secondary );
        if ( PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_load", ++parser.index ) == "load" ) {
            parser.parseLoadedTerm( ret );
        } else {
            parser.index--;
            parser.parseNamedTerm( ret );
            continue;
        }

        PHOENIX::print::debug( "Added spatial component to envelope '" + key + "'", PHOENIX::print::Style::Secondary );
        parser.parseTrailingTemporals( time, ret );
    }

    ret.finalizeLayers( key );

    return ret;
}
