/**
 * @file envelope_print.cpp
 * @brief Textual forms of an envelope: the console summary and the round-trippable runstring.
 */

#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/escape_sequences.hpp"
#include "misc/print.hpp"
#include "misc/shortest_real.hpp"
#include "system/envelope.hpp"

namespace {

const char* const kMoveNames[] = { "none", "linear", "orbit", "oscillate", "rotate", "custom" }; ///< Move keyword per `Envelope::Move` value.

/**
 * @brief Quotes a formula so it is one token that survives tokenizing and flag detection.
 * The text is always quoted, and a leading `-` is shielded with a space so it is never read as a
 * flag; the parser trims the formula again.
 * @param[in] formula [const std::string&] Formula text.
 * @return [std::string] The quoted token.
 */
std::string quoteFormula( const std::string& formula ) {
    const std::string text = ( !formula.empty() && formula.front() == '-' ) ? " " + formula : formula;
    const std::string quoted = PHOENIX::CLIO::quoteArg( text );
    return quoted.front() == '"' ? quoted : "\"" + quoted + "\"";
}

}

std::string PHOENIX::Envelope::toString() const {
    auto os = std::ostringstream();
    auto gs = groupSize();
    std::string b = "";
    if ( gs > 1 ) {
        os << " Spatial Buffers (layers): " << gs << std::endl;
        b = "  ";
    }
    for ( int g = 0; g < gs; g++ ) {
        if ( gs > 1 ) {
            os << "  Buffer " << g << " - contains " << sizeOfGroup( g );
            os << ( sizeOfGroup( g ) == 1 ? " Spatial Envelope." : " Spatial Envelopes." ) << std::endl;
        }
        for ( int j = 0; j < (int)temporal.size(); j++ ) {
            if ( ( j < (int)temporal_layer.size() ? temporal_layer[(size_t)j] : 0 ) != g )
                continue;
            if ( temporal[j] & PHOENIX::Envelope::Temporal::Constant )
                os << b << "  Constant Temporal Envelope" << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::Loaded )
                os << b << "  Loaded Temporal Envelope from '" << load_path_temporal[j] << "'" << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::IExp )
                os << b << "  Temporal Envelope: IExp with t0 = " << t0[j] << ", sigma = " << sigma[j] << ", freq = " << freq[j] << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::Cos )
                os << b << "  Temporal Envelope: Cos with t0 = " << t0[j] << ", sigma = " << sigma[j] << ", freq = " << freq[j] << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::Gauss )
                os << b << "  Temporal Envelope: Gauss with t0 = " << t0[j] << ", sigma = " << sigma[j] << ", power = " << freq[j] << std::endl;
        }
        for ( int i = 0; i < size(); i++ ) {
            if ( group_identifier[i] != g )
                continue;
            const std::string unit = type[i] & PHOENIX::Envelope::EnvType::Local ? "%" : "mum";
            if ( i < (int)expr.size() && !expr[i].empty() ) {
                os << b << "  Spatial Envelope " << i << ":" << std::endl
                   << "    " << b << "Generated from formula:" << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Amplitude: ", std::to_string( amp[i] ), "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Formula f(x, y): ", expr[i], "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Behavior: ", s_behavior[i], "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl;
            } else if ( load_path[i] == "" ) {
                os << b << "  Spatial Envelope " << i << ":" << std::endl
                   << "    " << b << "Generated from Parameters:" << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Amplitude: ", std::to_string( amp[i] ), "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Width X: ", std::to_string( width_x[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Width Y: ", std::to_string( width_y[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "At X: ", std::to_string( x[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "At Y: ", std::to_string( y[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Momentum k0_x: ", std::to_string( k0_x[i] ), "1/mum", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Momentum k0_y: ", std::to_string( k0_y[i] ), "1/mum", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Gauss Exponent: ", std::to_string( exponent[i] ), "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Type: ", s_type[i], "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Behavior: ", s_behavior[i], "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl;
                if ( i < (int)move_kind.size() && move_kind[i] != Move::None ) {
                    os << b << "    " << EscapeSequence::GRAY
                       << PHOENIX::print::unifyLength( "Move: ", kMoveNames[(int)move_kind[i]], "", 25, 25, 25, " " )
                       << EscapeSequence::RESET << std::endl;
                }
                if ( resolvedComputeMode() == ComputeMode::Device )
                    os << b << "    " << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Compute: ", "device (inline)", "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl;
            } else {
                os << b << "  Envelope " << i << ":" << std::endl << b << EscapeSequence::GRAY << "     Loaded from: " << load_path[i] << EscapeSequence::RESET << std::endl << b << EscapeSequence::GRAY << "     Scaling Amp: " << amp[i] << EscapeSequence::RESET << std::endl << b << EscapeSequence::GRAY << "     Behavior: " << s_behavior[i] << EscapeSequence::RESET << std::endl;
            }
        }
    }
    return os.str();
}

std::string PHOENIX::Envelope::toRunstring( const std::string& key, bool envelope_grammar ) const {
    if ( size() == 0 )
        return "";

    std::ostringstream ss;
    PHOENIX::useShortestReals( ss );

    const std::string flag = envelope_grammar ? "--envelope " + key : "--" + key;
    bool compute_emitted = false;

    const auto emitSlotKeywords = [&]() {
        if ( compute_emitted ) return;
        if ( compute_mode != ComputeMode::Auto )
            ss << " compute " << ( compute_mode == ComputeMode::Device ? "device" : "cached" );
        if ( cache_after_steps != 10 )
            ss << " cache_after " << cache_after_steps;
        compute_emitted = true;
    };
    const auto emitTemporals = [&]( int term ) {
        for ( int j = 0; j < (int)temporal.size(); j++ ) {
            if ( ( j < (int)temporal_term.size() ? temporal_term[(std::size_t)j] : 0 ) != term )
                continue;
            if ( temporal[j] & PHOENIX::Envelope::Temporal::Loaded )
                ss << " time load " << PHOENIX::CLIO::quoteArg( load_path_temporal[j] );
            else
                ss << " time " << s_temp[j] << " t0 " << t0[j] << " sigma " << sigma[j] << " freq " << freq[j];
        }
    };

    for ( int i = 0; i < size(); i++ ) {
        if ( load_path[i] != "" ) {
            ss << flag << " load " << PHOENIX::CLIO::quoteArg( load_path[i] ) << " " << amp[i] << " " << s_behavior[i];
        } else if ( i < (int)expr.size() && !expr[i].empty() ) {
            ss << flag << " " << amp[i] << " " << s_behavior[i] << " expr " << quoteFormula( expr[i] );
            emitSlotKeywords();
        } else {
            ss << flag << " " << amp[i] << " " << s_behavior[i];
            ss << " width " << width_x[i] << " " << width_y[i];
            ss << " pos " << x[i] << " " << y[i];
            if ( exponent[i] != 1.0 )
                ss << " exponent " << exponent[i];
            if ( m[i] != 0 )
                ss << " charge " << m[i];
            ss << " type " << s_type[i];
            if ( k0_x[i] != 0.0 || k0_y[i] != 0.0 )
                ss << " momenta " << k0_x[i] << " " << k0_y[i];
            if ( i < (int)ads_mode.size() ) {
                if ( ads_mode[i] == AdsMode::Auto )
                    ss << " ads auto";
                else if ( ads_mode[i] == AdsMode::Value )
                    ss << " ads " << ads_value[i];
            }
            if ( i < (int)move_kind.size() && move_kind[i] != Move::None ) {
                ss << " move " << kMoveNames[(int)move_kind[i]];
                if ( move_kind[i] == Move::Custom ) {
                    const bool from_file = i < (int)move_custom_path.size() && !move_custom_path[i].empty();
                    if ( from_file ) {
                        ss << " load " << PHOENIX::CLIO::quoteArg( move_custom_path[i] );
                    } else if ( i < (int)move_points.size() ) {
                        std::ostringstream pts;
                        PHOENIX::useShortestReals( pts );
                        for ( std::size_t k = 0; k < move_points[i].size(); ++k ) {
                            if ( k ) pts << ",";
                            pts << move_points[i][k];
                        }
                        ss << " " << PHOENIX::CLIO::quoteArg( pts.str() );
                    }
                } else {
                    const int arity = envelopeMoveArity( move_kind[i] );
                    const Type::real pv[4] = { move_p1[i], move_p2[i], move_p3[i], move_p4[i] };
                    for ( int a = 0; a < arity; ++a )
                        ss << " " << pv[a];
                }
            }
            emitSlotKeywords();
        }

        emitTemporals( i );

        ss << "\n";
    }
    return ss.str();
}
