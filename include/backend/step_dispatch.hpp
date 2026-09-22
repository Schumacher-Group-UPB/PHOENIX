#pragma once

/**
 * @file step_dispatch.hpp
 * @brief Runtime-index bridge to the compile-time templated RK step verbs.
 *
 * The Dispatcher's RK step verbs (`calculateK<Index>`, `intermediateSumK<Index>`,
 * `finalSumK<Index>`) are templated on the stage index, because that index is
 * what derives the halo ring count and bounds the weight pack at compile time.
 * A generated `StepPlan` (include/solver/iterator/step_plan.hpp) instead carries
 * its stage index as runtime data, so a scheme can be executed without
 * hand-written template instantiations per scheme.
 *
 * This header closes that gap with a bounded `switch`-style dispatch over
 * `1..kMaxStagesSupported`. The dispatch is a free function template on the
 * target, so the real `Dispatcher` satisfies it (its member verbs are called
 * through the template) and a test can substitute a fake target that records
 * the verb call order. Nothing here depends on a backend, a solver or a device:
 * it pulls in the plan types and the standard library only, so it is
 * host-compiler safe.
 *
 * @par Cost
 * The switch runs only while a plan RECORDS (once per re-record), never on
 * replay — the recorded graph/command buffer replays the launches directly.
 * There is therefore no hot-path cost, and `replayPlan` must never route
 * through here.
 *
 * @par Target concept
 * A target must expose the same four verbs as `Dispatcher`:
 * @code
 *   template <Index> void calculateK( double w, BufferRole input_role );
 *   template <Index> void intermediateSumK( const std::vector<double>& weights );
 *   template <Index> void finalSumK( const std::vector<double>& weights );
 *   void errorK( const std::vector<double>& weights );   // index-free
 * @endcode
 */

#include <stdexcept>
#include <string>

#include "solver/iterator/step_plan.hpp"

namespace PHOENIX {

namespace StepDispatchDetail {

/**
 * @brief Invoke one generated action on a target at a COMPILE-TIME stage index.
 *
 * The verb is selected by the action's `StageVerb`; `CalculateK` forwards the
 * abscissa `w` and the input `role`, the two sums forward their weight row, and
 * `Error` is index-free. Only ever reached through dispatchStage(), which
 * resolves the runtime index to @p Index first.
 */
template <int Index, typename Target>
inline void dispatchVerb( Target& target, const StageAction& action ) {
    switch ( action.verb ) {
        case StageVerb::CalculateK:
            target.template calculateK<Index>( action.w, action.role );
            break;
        case StageVerb::IntermediateSum:
            target.template intermediateSumK<Index>( action.weights );
            break;
        case StageVerb::FinalSum:
            target.template finalSumK<Index>( action.weights );
            break;
        case StageVerb::Error:
            target.errorK( action.weights );
            break;
    }
}

/**
 * @brief Recursively match the action's runtime index against a compile-time
 *        stage index, then dispatch at that instantiation.
 *
 * Depth is bounded by kMaxStagesSupported (16), so the recursion is fully
 * inlined and has no runtime cost beyond the comparison chain. Falling off the
 * end throws — an unsupported index fails loudly instead of silently no-op'ing.
 */
template <int Index, typename Target>
inline void dispatchIndexed( Target& target, const StageAction& action ) {
    if ( action.index == Index ) {
        dispatchVerb<Index>( target, action );
        return;
    }
    if constexpr ( Index < kMaxStagesSupported ) {
        dispatchIndexed<Index + 1>( target, action );
    } else {
        throw std::runtime_error( "dispatchStage: stage index " + std::to_string( action.index ) +
                                  " exceeds kMaxStagesSupported (" + std::to_string( kMaxStagesSupported ) + ")" );
    }
}

} // namespace StepDispatchDetail

/**
 * @brief Dispatch one generated stage action to a target's step verb.
 *
 * @param target  any object satisfying the target concept above (a `Dispatcher`
 *                or a test fake).
 * @param action  the action to execute. `Error` is index-free; every other verb
 *                requires `action.index` in `1..kMaxStagesSupported`.
 * @throws std::runtime_error when the action's index is out of range.
 */
template <typename Target>
inline void dispatchStage( Target& target, const StageAction& action ) {
    if ( action.verb == StageVerb::Error ) {
        target.errorK( action.weights );
        return;
    }
    if ( action.index < 1 || action.index > kMaxStagesSupported ) {
        throw std::runtime_error( "dispatchStage: stage index " + std::to_string( action.index ) +
                                  " is out of range 1.." + std::to_string( kMaxStagesSupported ) );
    }
    StepDispatchDetail::dispatchIndexed<1>( target, action );
}

/**
 * @brief Dispatch every action of a generated plan, in order.
 *
 * @param target  the dispatch target.
 * @param plan    the generated sequence to execute.
 */
template <typename Target>
inline void dispatchPlan( Target& target, const StepPlan& plan ) {
    for ( const StageAction& action : plan.actions ) {
        dispatchStage( target, action );
    }
}

} // namespace PHOENIX
