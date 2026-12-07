#pragma once

/**
 * @file kernel_compiled.hpp
 * @brief Records of the compile pipeline: an installed kernel, its arglists and the async requests.
 *
 * Backend-neutral. Every buffer a recorded graph re-reads on replay (arglists, scalar buffers) is
 * reachable from a CompiledKernel owned by KernelRuntime.
 */

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "backend/buffer.hpp"
#include "backend/kernel_key.hpp"
#include "backend/kernel_program.hpp"
#include "core/types.hpp"
#include "dsl/kernel_args.hpp"
#include "dsl/kernel_format.hpp"
#include "misc/kernel_cost.hpp"

namespace PHOENIX {

/**
 * @brief One installed kernel: the emitted DSL kernel, its launchable program and the device
 * scalar buffers its unbaked scalars live in.
 */
struct CompiledKernel {
    /**
     * @brief Take ownership of an emitted kernel and its compiled program.
     * @param[in] m [DSL::DslKernel] The emitted DSL kernel, geometry and flags baked.
     * @param[in] p [std::unique_ptr<KernelProgram>] The compiled program; ownership moves in.
     */
    CompiledKernel( DSL::DslKernel m, std::unique_ptr<KernelProgram> p )
        : meta( std::move( m ) ), program( std::move( p ) ) {}
    DSL::DslKernel meta; ///< the emitted DSL kernel (geometry + flags baked)
    std::unique_ptr<KernelProgram> program; ///< the launchable compiled program
    int level = 0; ///< Refinement level the kernel was emitted for; its scalar slots read that level's grid and time values.
    Type::uint32 scalar_slot_count = 1; ///< Scalar slots the buffers are sized for: one per substep the kernel has been launched with (1 for a run without refinement).
    std::string identity; ///< The compiled kernel's identity (cacheKey + geometry + emitted-source hash, see KernelRuntime::kernel()). Distinct baked variants share an entry name but NOT an identity, and the arglist cache is keyed on it: an arglist built from the old variant's scalar buffers must never be served to the new one.
    std::map<DSL::VectorType, std::unique_ptr<Buffer>> scalar_buffers; ///< Per-vector device buffers holding the kernel's unbaked scalars in declaration order, `scalar_slot_count` consecutive copies (one per slot; PersistentDevice).
    std::map<DSL::VectorType, std::vector<std::string>> scalar_slots; ///< Per-vector scalar slot layout: for each type, the declared scalar names in index order.
    std::map<DSL::VectorType, std::vector<std::uint8_t>> last_scalar_bytes; ///< Last packed scalar bytes per vector — the device side is only refreshed when the values actually changed (dt moves every adaptive step; the physics constants do not).
    bool scalars_dirty = true; ///< true when the device scalars must be refreshed
    KernelCostStore::Cost cost; ///< The compile's static op counts, carried so every launch can report them alongside the traffic it computes from the bindings.
    bool cost_published = false; ///< Set once the traffic has been computed and published. The cost of a kernel is fixed by its bindings and its compiled code, so doing this per launch was pure overhead in the benchmark hot path -- an O(bindings^2) name match plus a mutex, hundreds of times per step.
};

/**
 * @brief The arglists of one kernel and binding set, one per subgrid.
 */
struct ArgSlot {
    std::map<Type::uint32, std::unique_ptr<DSL::KernelArgList>> by_subgrid; ///< one arglist per subgrid
};

/**
 * @brief One queued compile: enough to drive the worker without touching solver
 * state (safest: the worker never reads solver_).
 */
struct AsyncRequest {
    std::string full_key; ///< identity of the requested compiled kernel
    std::string family_geo; ///< family+geometry key the request installs into
    bool baked = false; ///< whether -bake is in effect for this compile
    bool dump_cuda = false; ///< whether --jit debug cuda was requested
    bool dump_asm = false; ///< whether --jit debug asm was requested
    bool verbose = false; ///< --jit verbose: append the compile time to the note
    KernelKey key; ///< the codegen key of the requested kernel
    DSL::DslKernel meta; ///< the emitted DSL kernel to compile
};

/**
 * @brief A finished compile, installed by the solver thread via
 * KernelRuntime::installReadyKernels (or taken directly on the first-use wait path).
 */
struct AsyncResult {
    std::string full_key; ///< identity of the finished compiled kernel
    std::string family_geo; ///< family+geometry key it installs into
    std::unique_ptr<CompiledKernel> kernel; ///< the finished compiled kernel
    std::string note; ///< The "JIT compiled ..." line, printed by the SOLVER thread when the result is installed. The worker must not touch std::cout: it would interleave with the progress bar the solver thread is drawing.
};

}
