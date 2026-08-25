#pragma once

// Static instruction mix of a PTX module.
//
// PTX is one instruction per line, and the opcode is the first token after any
// predicate — so a histogram needs no real parser, just a per-line first-token
// read. That is the whole reason this is worth doing on the CUDA side at all.
//
// The counts are PER THREAD and PRE-PTXAS. ptxas is a full optimizing compiler:
// it reassociates, folds, and fuses mul+add into FFMA, so the SASS that actually
// runs will not match these numbers. Use them for arithmetic intensity and for
// comparing kernels against each other, never as absolute FLOPs.

#include <string>

#include "misc/kernel_cost.hpp"

namespace PHOENIX {

// Counts loads/stores/float-ops/transcendentals in `ptx`. The byte fields are
// left at zero — traffic is a per-launch property of the bindings, not the code.
KernelCostStore::Cost countPtxOps( const std::string& ptx );

} // namespace PHOENIX
