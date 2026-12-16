#pragma once

/**
 * @file spirv_opcount.hpp
 * @brief Static instruction mix of a SPIR-V module.
 */

#include <cstddef>
#include <cstdint>

#include "misc/kernel_cost.hpp"

namespace PHOENIX::VK {

/**
 * @brief Counts loads, stores, float ops and transcendentals in @p words.
 * Requires the SPIR-V magic in the first word and stops on a zero-length
 * instruction, so a truncated or corrupt module yields zeros or a partial count
 * rather than a misread stream or an endless loop. Every `OpExtInst` counts as a
 * transcendental, so the cheap GLSL.std.450 calls overstate that bucket slightly.
 * @param[in] words [const std::uint32_t*] SPIR-V module words.
 * @param[in] word_count [std::size_t] Number of 32-bit words in @p words.
 * @return [KernelCostStore::Cost] The cost store, with the byte fields left zero since memory traffic is a per-launch
 * property of the bindings rather than of the code.
 * @note The counts are per thread and pre-optimiser: the driver still lowers this to the GPU's
 * ISA and optimises aggressively. Use them for arithmetic intensity and relative comparison,
 * never as absolute FLOPs.
 */
KernelCostStore::Cost countSpirvOps( const std::uint32_t* words, std::size_t word_count );

}
