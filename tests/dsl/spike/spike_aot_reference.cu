// spike_aot_reference.cu — production AOT `gp_scalar` launch (B234 subplan 12).
// See spike_aot_reference.hpp for the interface. nvcc-only (solver headers).
//
// NOTE (spike finding, 2026-08-18): in Debug builds, nvcc -O0 under MSVC
// miscompiles device-side field reads into the by-value `KernelArguments`
// param for some kernels (the param bytes arrive correctly in the kernel —
// verified via a raw byte dump — but typed field accesses can read wrong
// offsets). The harness detects this (aot_prod vs vector agreement) and
// excludes the AOT reference when it is unusable. Release builds (host /O2,
// device -O0, no /RTC1) are expected to be unaffected.

#include "spike_aot_reference.hpp"

#include <cuda_runtime.h>

#include "kernel/kernel_gp_compute.cuh"
#include "solver/solver.hpp"

#include <cstdint>

namespace PHOENIX::DSL::Spike {

void launchAotReference( const AotConfig& cfg, const void* in, void* out, void* stream ) {
    // -- Minimal KernelArguments: the scalar non-reservoir path reads only
    // -- io.in_wf_plus / io.out_wf_plus and args.p.*; every other pointer set
    // -- to null is never dereferenced by the templated kernel. Value-init
    // -- (braces) zeroes the whole struct so no indeterminate bytes travel in
    // -- the by-value kernel-parameter copy.
    Solver::KernelArguments args{};
    args.pulse_pointers     = Solver::TemporalEvelope::Pointers{ nullptr, nullptr, 0 };
    args.pump_pointers      = Solver::TemporalEvelope::Pointers{ nullptr, nullptr, 0 };
    args.potential_pointers = Solver::TemporalEvelope::Pointers{ nullptr, nullptr, 0 };
    args.time               = nullptr; // scalar path does not read args.time
    args.dev_ptrs           = MatrixContainer::Pointers{};
    args.p                  = SystemParameters::KernelParameters{};

    SystemParameters::KernelParameters& p = args.p;
    p.halo_size           = Type::uint32( cfg.halo );
    p.subgrid_N_c         = Type::uint32( cfg.N_c );
    p.subgrid_N_r         = Type::uint32( cfg.N_r );
    p.subgrid_row_offset  = Type::uint32( cfg.N_c + 2 * cfg.halo );
    p.m_eff_scaled        = cfg.m_eff_scaled;
    p.m2_over_dx2_p_dy2   = cfg.m2_over_dx2_p_dy2;
    p.one_over_dy2        = cfg.one_over_dy2;
    p.one_over_dx2        = cfg.one_over_dx2;
    p.one_over_h_bar_s    = cfg.one_over_h_bar_s;
    p.g_c                 = cfg.g_c;
    p.gamma_c             = cfg.gamma_c;

    Solver::InputOutput io{};
    io.in_wf_plus  = static_cast<Type::complex*>( const_cast<void*>( in ) );
    io.out_wf_plus = static_cast<Type::complex*>( out );

    // K1 stage of an RK solver: current_halo = halo_size - Index = 1 - 1 = 0.
    const Type::real w = 1.0;
    const Type::uint32 current_halo = 0;
    const dim3 block( 256, 1, 1 );
    const dim3 grid( ( cfg.N_c * cfg.N_r + block.x - 1 ) / block.x, 1, 1 );

    Kernel::Compute::gp_scalar<false, false, false, false, false, false>
        <<<grid, block, 0, static_cast<cudaStream_t>( stream )>>>( 0, w, current_halo, args, io );
}

} // namespace PHOENIX::DSL::Spike
