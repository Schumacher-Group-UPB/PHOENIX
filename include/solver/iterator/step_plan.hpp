#pragma once

/**
 * @file step_plan.hpp
 * @brief Declarative integrator description and the generated stage sequence.
 *
 * Host-only and backend-neutral: it pulls in nothing but the tableau and the
 * BufferRole enum, so it compiles in a CUDA-free build.
 */

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "solver/iterator/butcher_tableau.hpp"
#include "solver/state_components.hpp"

namespace PHOENIX {

/**
 * @brief How an embedded adaptive pair adds its error-estimate stage.
 * @note `NoExtraStage`'s solution row already covers every stage; `ExtraStage` evaluates one
 * further stage beyond it.
 */
enum class EmbeddedShape { None, ExtraStage, NoExtraStage };

/**
 * @brief Everything needed to generate a scheme's stage sequence.
 *
 * `fixed_stages` / `fixed_weights` capture the fixed-step solution row, which for an embedded
 * pair stops at the last stage that contributes to the main solution.
 */
struct SchemeSpec {
    RKTableau tableau;                  ///< the coefficients
    EmbeddedShape shape = EmbeddedShape::None; ///< embedded-pair flavour
    bool adaptive = false;              ///< true for embedded adaptive schemes
    double adaptive_power = 0.0;        ///< adaptTimeStep exponent; 0 = derive 1/(embedded_order + 1) from the tableau
    int fixed_stages = 0;               ///< solution-row length; 0 = derive
    std::vector<double> fixed_weights;  ///< solution weights; empty = firstN(b, fixed_stages)

    /**
     * @brief The number of stages the main solution row spans.
     * @return [int] Stage count of the solution row.
     */
    int solutionStages() const {
        if ( fixed_stages > 0 ) return fixed_stages;
        return shape == EmbeddedShape::ExtraStage ? tableau.stages() - 1 : tableau.stages();
    }

    /**
     * @brief Highest K stage index.
     * @return [int] the highest K stage index the scheme dispatches.
     */
    int maxStage() const {
        return shape == EmbeddedShape::ExtraStage ? tableau.stages() : solutionStages();
    }

    /**
     * @brief Fixed-step solution weights.
     * @return [std::vector<double>] the fixed-step solution weights (defaults to firstN(b, solutionStages())).
     */
    std::vector<double> solutionWeights() const {
        if ( !fixed_weights.empty() ) return fixed_weights;
        return RKTableau::firstN( tableau.b, std::size_t( solutionStages() ) );
    }
};

/**
 * @brief One action in a generated stage sequence.
 */
enum class StageVerb {
    CalculateK,      ///< evaluate the RHS into k-stage `index`
    IntermediateSum, ///< `buffer = current + dt*sum(weights . k)` for the next stage
    FinalSum,        ///< `current += dt*sum(weights . k)`, completing the step
    Error,           ///< accumulate the embedded error estimate
};

/**
 * @brief One generated stage action.
 */
struct StageAction {
    StageVerb verb = StageVerb::CalculateK; ///< which verb to dispatch
    int index = 0;                          ///< stage index (1-based); 0 for Error
    double w = 0.0;                         ///< stage abscissa (CalculateK only)
    BufferRole role = BufferRole::Current;  ///< input side (CalculateK only)
    std::vector<double> weights;            ///< Butcher row (sums only)
};

/**
 * @brief An ordered, executable stage sequence.
 */
struct StepPlan {
    bool adaptive = false;            ///< true when generated for the adaptive path
    std::vector<StageAction> actions; ///< the sequence, in execution order
};

inline constexpr int kMaxStagesSupported = 16; ///< The highest stage index the runtime verb dispatch supports. @note NSRK78 uses 13; the bound is 16 to leave headroom, and buildPlan throws above it.

/**
 * @brief Generate the stage sequence for a scheme.
 * Fixed: K1..K(S-1) each followed by an intermediate sum on the next Butcher row, then KS and the
 * final sum. Adaptive without an extra stage: an intermediate sum on b, then the error row.
 * Adaptive with an extra stage: the fixed prefix, an intermediate sum on the fixed weights, one
 * further K, the error row, and the fixed weights summed again. Tableau rows are 1-based and a[1]
 * is unused, so the row for the stage after `i` is a[i+1].
 * @param[in] spec [const SchemeSpec&] The scheme description.
 * @param[in] adaptive [bool] true for the adaptive path; ignored when the scheme is not adaptive.
 * @throws std::invalid_argument When the tableau is empty or malformed, needs more than kMaxStagesSupported stages, or has a `c` row shorter than the solution row.
 * @return [StepPlan] The ordered action list.
 */
inline StepPlan buildPlan( const SchemeSpec& spec, bool adaptive ) {
    const RKTableau& t = spec.tableau;
    const int s = spec.solutionStages();
    const bool want_adaptive = adaptive && spec.adaptive;

    if ( t.c.empty() || t.b.empty() || s < 1 )
        throw std::invalid_argument( "buildPlan: malformed tableau (empty c/b or no stages)" );
    if ( spec.maxStage() > kMaxStagesSupported )
        throw std::invalid_argument( "buildPlan: scheme needs " + std::to_string( spec.maxStage() )
                                     + " stages, exceeding kMaxStagesSupported (" + std::to_string( kMaxStagesSupported ) + ")" );
    if ( (int)t.c.size() < s )
        throw std::invalid_argument( "buildPlan: tableau c is shorter than the solution row" );

    StepPlan plan;
    plan.adaptive = want_adaptive;

    const auto calculate = [&]( int index ) {
        StageAction a;
        a.verb = StageVerb::CalculateK;
        a.index = index;
        a.w = t.c[std::size_t( index - 1 )];
        a.role = index == 1 ? BufferRole::Current : BufferRole::Buffer;
        plan.actions.push_back( std::move( a ) );
    };
    const auto intermediate = [&]( int index, std::vector<double> weights ) {
        StageAction a;
        a.verb = StageVerb::IntermediateSum;
        a.index = index;
        a.weights = std::move( weights );
        plan.actions.push_back( std::move( a ) );
    };
    const auto final = [&]( int index, std::vector<double> weights ) {
        StageAction a;
        a.verb = StageVerb::FinalSum;
        a.index = index;
        a.weights = std::move( weights );
        plan.actions.push_back( std::move( a ) );
    };
    const auto error = [&]( std::vector<double> weights ) {
        StageAction a;
        a.verb = StageVerb::Error;
        a.weights = std::move( weights );
        plan.actions.push_back( std::move( a ) );
    };
    const auto rowFor = [&]( int index ) -> std::vector<double> {
        const std::size_t at = std::size_t( index ) + 1;
        if ( at >= t.a.size() ) return {};
        return t.a[at];
    };

    for ( int i = 1; i <= s - 1; ++i ) {
        calculate( i );
        intermediate( i, rowFor( i ) );
    }
    calculate( s );

    if ( !want_adaptive ) {
        final( s, spec.solutionWeights() );
        return plan;
    }

    switch ( spec.shape ) {
        case EmbeddedShape::ExtraStage: {
            const std::vector<double> w = spec.solutionWeights();
            intermediate( s, w );
            calculate( spec.maxStage() );
            error( t.errorRow() );
            intermediate( s, w );
            break;
        }
        case EmbeddedShape::NoExtraStage:
        case EmbeddedShape::None:
        default:
            intermediate( s, t.b );
            error( t.errorRow() );
            break;
    }
    return plan;
}

}
