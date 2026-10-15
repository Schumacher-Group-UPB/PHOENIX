#pragma once

/**
 * @file envelope_compute.hpp
 * @brief Build `DSL::EnvSlotSpec`s from the live envelopes.
 *
 * The single bridge between the host `Envelope` model and the DSL envelope
 * emitter: it serializes every expressible envelope slot into the plain-data
 * spec the emitter renders (both inline and as the fill kernel). A slot is
 * expressible when none of its terms is file-loaded; the behaviour rules
 * (add/multiply/replace/adaptive/complex) are reproduced by the generator.
 */

#include <string>
#include <vector>

#include "system/system_parameters.hpp"
#include "system/envelope.hpp"
#include "dsl/kernel_format.hpp"

namespace PHOENIX::System {

/**
 * @brief The grid geometry the generated envelope helpers decode into.
 * @param sys  the live system.
 * @return     the full-grid geometry (the helpers take the subgrid origin at
 *             run time through the `phx_env_origin` binding).
 */
DSL::EnvGeometry envelopeGeometry( const SystemParameters& sys );

/**
 * @brief Serialize one envelope into an `EnvSlotSpec`.
 * @param env      the (already finalized) envelope.
 * @param slot     the matrix/slot name.
 * @param types    the target matrix's declared type union.
 * @param ceiling  the run's precision ceiling.
 * @param out      receives the spec on success.
 * @return         false when the slot has no layers or uses a file-loaded term
 *                 (not expressible in the DSL generator).
 */
bool envelopeComputeSpec( const Envelope& env, const std::string& slot,
                          const std::vector<DSL::VectorType>& types,
                          DSL::PrecisionCeiling ceiling, DSL::EnvSlotSpec& out );

/**
 * @brief Every slot whose resolved compute mode is `Device` (inline).
 * @param sys  the live system (envelope registry + geometry + precision).
 * @return     the inline specs; empty when no slot is device-computed.
 */
std::vector<DSL::EnvSlotSpec> inlineEnvelopeSpecs( const SystemParameters& sys );

} // namespace PHOENIX::System
