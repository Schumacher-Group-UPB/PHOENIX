#pragma once

/**
 * @file spirv_opcount.hpp
 * @brief Static instruction mix of a SPIR-V module.
 *
 * SPIR-V is a flat stream of words: a 5-word header, then instructions whose
 * first word packs {opcode in the low 16 bits, total word length in the high
 * 16}. That means the whole module can be walked without decoding any operand,
 * which is all an opcode histogram needs. Same traversal the binding-layout
 * reflection uses (vk_kernel_layout.cpp).
 *
 * The counts are PER THREAD and PRE-OPTIMIZER: the driver's SPIR-V compiler
 * still has to lower this to the GPU's real ISA, and it optimizes aggressively.
 * Use them for arithmetic intensity and relative comparison, not as FLOPs.
 */

#include <cstddef>
#include <cstdint>

#include "misc/kernel_cost.hpp"

namespace PHOENIX::VK {

/**
 * @brief Counts loads/stores/float-ops/transcendentals in `words`. The byte fields of
 * the result are left at zero — traffic is a per-launch property of the
 * bindings, not of the code.
 */
KernelCostStore::Cost countSpirvOps( const std::uint32_t* words, std::size_t word_count );

} // namespace PHOENIX::VK
