#pragma once

/**
 * @file step_plan.hpp
 * @brief Declarative integrator description and generated stage sequence.
 *
 * The single source of truth for a Runge-Kutta scheme is its Butcher tableau
 * (include/solver/iterator/butcher_tableau.hpp) plus a small `SchemeSpec`
 * policy. `buildPlan()` turns those into an ordered `StepPlan` of stage
 * actions, which an ExecutionStrategy then runs (global-intermediate or
 * local/fused). No scheme hand-unrolls its stage sequence any more.
 *
 * HOST-ONLY and backend-neutral: this header pulls in nothing but the tableau
 * and the BufferRole enum, so it compiles in a CUDA-free build and in the
 * host-only integrator plan test.
 *
 * @par The generated sequences (verified against the pre-D1 hand-unrolled code)
 * Fixed:
 * @code
 *   for i in 1..S-1: CalculateK{i, c[i-1], i==1?Current:Buffer}
 *                    IntermediateSum{i, a[i+1]}
 *   CalculateK{S, c[S-1], S==1?Current:Buffer}
 *   FinalSum{S, fixed_weights}
 * @endcode
 * Adaptive, no extra stage (CashKarp / Fehlberg / NSRK78): the fixed prefix,
 * then `IntermediateSum{S, b}; Error{errorRow()}`.
 *
 * Adaptive, extra stage (Dormand-Prince / Bogacki-Shampine): the fixed prefix,
 * then `IntermediateSum{S, fixed_weights}; CalculateK{K, c[K-1], Buffer};
 * Error{errorRow()}; IntermediateSum{S, fixed_weights}` (the trailing re-sum is
 * preserved for functional equivalence with the pre-D1 code).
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
 *
 * - `None`         — fixed-step only, no embedded pair.
 * - `NoExtraStage` — the solution row already covers every stage (CashKarp,
 *                    Fehlberg, NSRK78).
 * - `ExtraStage`   — one further stage beyond the solution row is evaluated for
 *                    the error estimate (Dormand-Prince, Bogacki-Shampine).
 */
enum class EmbeddedShape { None, ExtraStage, NoExtraStage };

/**
 * @brief Everything needed to generate a scheme's stage sequence.
 *
 * The tableau is the numeric source of truth. `fixed_stages` / `fixed_weights`
 * capture the fixed-step solution row, which for an embedded pair stops at the
 * last stage that contributes to the main solution (`firstN(b, s_main)`).
 * `adaptive_power` is the exponent `adaptTimeStep` uses (per-scheme data today:
 * 1/4, 1/3, 1/8, ...).
 */
struct SchemeSpec {
    RKTableau tableau;                  ///< the coefficients
    EmbeddedShape shape = EmbeddedShape::None; ///< embedded-pair flavour
    bool adaptive = false;              ///< true for embedded adaptive schemes
    double adaptive_power = 1.0;        ///< adaptTimeStep exponent
    int fixed_stages = 0;               ///< solution-row length; 0 = derive
    std::vector<double> fixed_weights;  ///< solution weights; empty = firstN(b, fixed_stages)

    /**
     * @brief The number of stages the main solution row spans.
     *
     * `ExtraStage` evaluates one stage beyond this for the error estimate, so the
     * fixed solution stops at `tableau.stages() - 1`; every other shape uses the
     * full solution row.
     */
    int solutionStages() const {
        if ( fixed_stages > 0 ) return fixed_stages;
        return shape == EmbeddedShape::ExtraStage ? tableau.stages() - 1 : tableau.stages();
    }

    /** @return the highest K stage index the scheme dispatches. */
    int maxStage() const {
        return shape == EmbeddedShape::ExtraStage ? tableau.stages() : solutionStages();
    }

    /** @return the fixed-step solution weights (defaults to firstN(b, solutionStages())). */
    std::vector<double> solutionWeights() const {
        if ( !fixed_weights.empty() ) return fixed_weights;
        return RKTableau::firstN( tableau.b, std::size_t( solutionStages() ) );
    }
};

/** @brief One action in a generated stage sequence. */
enum class StageVerb {
    CalculateK,      ///< evaluate the RHS into k-stage `index`
    IntermediateSum, ///< `buffer = current + dt*sum(weights . k)` for the next stage
    FinalSum,        ///< `current += dt*sum(weights . k)`, completing the step
    Error,           ///< accumulate the embedded error estimate
};

/** @brief One generated stage action. */
struct StageAction {
    StageVerb verb = StageVerb::CalculateK; ///< which verb to dispatch
    int index = 0;                          ///< stage index (1-based); 0 for Error
    double w = 0.0;                         ///< stage abscissa (CalculateK only)
    BufferRole role = BufferRole::Current;  ///< input side (CalculateK only)
    std::vector<double> weights;            ///< Butcher row (sums only)
};

/** @brief An ordered, executable stage sequence. */
struct StepPlan {
    bool adaptive = false;            ///< true when generated for the adaptive path
    std::vector<StageAction> actions; ///< the sequence, in execution order
};

/**
 * @brief The highest stage index the runtime verb dispatch supports.
 *
 * NSRK78 uses 13; the bound is 16 to leave headroom. `buildPlan` throws when a
 * scheme exceeds it, so an unsupported scheme fails loudly at construction.
 */
inline constexpr int kMaxStagesSupported = 16;

/**
 * @brief Generate the stage sequence for a scheme.
 *
 * @param spec      the scheme description.
 * @param adaptive  true for the adaptive path, false for the fixed-step path.
 *                  Ignored (treated as false) when the scheme is not adaptive.
 * @return          the ordered action list.
 * @throws std::invalid_argument when the tableau is malformed or the stage
 *         count exceeds kMaxStagesSupported.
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
    // a[stage] builds stage `stage` from K1..K(stage-1); it is 1-based and a[1]
    // is unused, so the row for the stage after `i` is a[i+1].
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

} // namespace PHOENIX
