#pragma once

/**
 * @file envelope_compute.hpp
 * @brief Builds `DSL::EnvSlotSpec`s from the live envelopes.
 *
 * The single bridge between the host `Envelope` model and the DSL envelope emitter. A slot
 * is expressible when none of its terms is file-loaded.
 */

#include <map>
#include <string>
#include <vector>

#include "system/system_parameters.hpp"
#include "system/envelope.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::System {

/**
 * @brief The grid geometry the generated envelope helpers decode into.
 * @param[in] sys [const SystemParameters&] Parameters supplying the grid size, spacing and extent.
 * @return [DSL::EnvGeometry] The full-grid geometry; the helpers take the subgrid origin at run time through
 * the `phx_env_origin` binding.
 */
DSL::EnvGeometry envelopeGeometry( const SystemParameters& sys );

/**
 * @brief Fills one `EnvSlotSpec` from a finalized envelope.
 * Returns false for a file-loaded term (the cache matrix lives on the host) and for
 * a temporal operator chain with a `time load` component. A temporal chain carries
 * each term's non-constant temporal components and its layer is always inlined, so
 * its time dependence is evaluated from `t` in the kernel; a separable chain carries
 * none, because its temporal factor is applied through the slot's temporal amplitude.
 * Otherwise, per layer, `device` inlines everything while `auto` inlines only the
 * moving layers; the decision uses the resolved mode, so a moving layer is never
 * frozen at t=0.
 * @param[in] env [const Envelope&] Finalized envelope to describe.
 * @param[in] slot [const std::string&] Envelope slot name the spec is generated for.
 * @param[in] types [const std::vector<DSL::VectorType>&] Vector types the helper is emitted for.
 * @param[in] ceiling [DSL::PrecisionCeiling] Highest precision the helper may use.
 * @param[in,out] out [DSL::EnvSlotSpec&] Receives the spec on success.
 * @return [bool] false when the slot has no layers, uses a file-loaded or formula term, or is a
 * temporal chain with a `time load` component.
 */
bool envelopeComputeSpec( const Envelope& env, const std::string& slot,
                          const std::vector<DSL::VectorType>& types,
                          DSL::PrecisionCeiling ceiling, DSL::EnvSlotSpec& out );

/**
 * @brief Collects the specs of every slot that still has an inlined layer.
 * @param[in] sys [const SystemParameters&] System whose envelope slots are scanned.
 * @param[in] forced [const std::map<std::string, std::vector<bool>>*] Optional per-slot, per-layer force-cached flags from the adaptive detector;
 * a set entry flips that layer from inline to cached, and a slot left with no inline layer
 * is dropped.
 * @return [std::vector<DSL::EnvSlotSpec>] The inline specs; empty when no slot is device-computed.
 */
std::vector<DSL::EnvSlotSpec> inlineEnvelopeSpecs( const SystemParameters& sys,
                                                   const std::map<std::string, std::vector<bool>>* forced = nullptr );

}

