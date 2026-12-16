#pragma once

/**
 * @file ptx_opcount.hpp
 * @brief Static instruction mix of a PTX module.
 */

#include <string>

#include "misc/kernel_cost.hpp"

namespace PHOENIX {

/**
 * @brief Counts loads, stores, float ops and transcendentals in @p ptx.
 * Walks the text line by line and reads the first token, skipping indentation and an optional
 * predicate guard. Directives, labels and comments are not instructions. Only global and generic
 * memory traffic is counted, since ld.param and ld.shared never touch DRAM and would drown out the
 * real loads; a fused multiply-add counts as two operations.
 * @param[in] ptx [const std::string&] PTX assembly text of one kernel.
 * @return [KernelCostStore::Cost] The cost store, with the byte fields left zero since memory traffic is a per-launch
 * property of the bindings rather than of the code.
 * @note The counts are per thread and pre-ptxas: ptxas reassociates, folds and fuses mul+add into
 * FFMA, so the SASS that runs will not match. Use them for arithmetic intensity and for comparing
 * kernels, never as absolute FLOPs.
 */
KernelCostStore::Cost countPtxOps( const std::string& ptx );

}
