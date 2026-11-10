#pragma once

/**
 * @file step_dispatch.hpp
 * @brief Runtime-index bridge to the compile-time templated RK step verbs.
 *
 * The Dispatcher's step verbs are templated on the stage index; this maps a generated
 * StepPlan's runtime index onto kMaxStagesSupported instantiations. It runs only while a
 * plan records, never on replay, and is host-compiler safe.
 */

#include <stdexcept>
#include <string>

#include "solver/iterator/step_plan.hpp"

namespace PHOENIX {

namespace StepDispatchDetail {

template <int Index, typename Target>
/**
 * @brief Invokes one generated action on a target at a compile-time stage index.
 * @tparam Index TODO
 * @tparam Target TODO
 * @param[in,out] target [Target&] TODO
 * @param[in] action [const StageAction&] TODO
 * @note The verb is selected by the action's StageVerb; this is reached only through
 * dispatchStage(), which resolves the runtime index first.
 */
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

template <int Index, typename Target>
/**
 * @brief Matches the action's runtime index against a compile-time one, then dispatches.
 * @tparam Index TODO
 * @tparam Target TODO
 * @param[in,out] target [Target&] TODO
 * @param[in] action [const StageAction&] TODO
 * @throws std::runtime_error TODO
 * @note Depth is bounded by kMaxStagesSupported, so the chain inlines away. Falling off the
 * end throws rather than no-op'ing.
 */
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

}

template <typename Target>
/**
 * @brief Dispatches one generated stage action to a target's step verb.
 * @tparam Target TODO
 * @param[in,out] target [Target&] A `Dispatcher` or a test fake.
 * @param[in] action [const StageAction&] `Error` is index-free; every other verb needs `action.index` in
 * 1..kMaxStagesSupported.
 * @throws std::runtime_error TODO
 * @par Target concept
 * @code template <Index> void calculateK( double w, BufferRole input_role );
 *   template <Index> void intermediateSumK( const std::vector<double>& weights );
 *   template <Index> void finalSumK( const std::vector<double>& weights );
 *   void errorK( const std::vector<double>& weights );
 * @endcode
 */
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

template <typename Target>
/**
 * @brief Dispatches every action of @p plan, in order.
 * @tparam Target TODO
 * @param[in,out] target [Target&] TODO
 * @param[in] plan [const StepPlan&] TODO
 */
inline void dispatchPlan( Target& target, const StepPlan& plan ) {
    for ( const StageAction& action : plan.actions ) {
        dispatchStage( target, action );
    }
}

}
