// Vulkan half of the autotuner (include/backend/vulkan/autotuner_vulkan.hpp).

#include "backend/vulkan/autotuner_vulkan.hpp"

#include <algorithm>
#include <chrono>
#include <vector>

#include "backend/vulkan/vk_context.hpp"
#include "solver/solver_access.hpp"

namespace PHOENIX {

namespace {

double nowUs() {
    using clock = std::chrono::steady_clock;
    return double( std::chrono::duration_cast<std::chrono::nanoseconds>( clock::now().time_since_epoch() ).count() ) / 1000.0;
}

} // namespace

Type::uint32 AutotunerVulkan::maxThreadsPerBlock() const {
    // Already probed when the device was enumerated
    // (VkPhysicalDeviceLimits::maxComputeWorkGroupInvocations); re-querying here
    // would risk naming a different device than the run actually uses.
    const unsigned int limit = context_.capabilities().max_workgroup_invocations;
    // 1024 is the floor every Vulkan 1.1+ implementation guarantees, so it is the
    // safe answer if the probe came back empty rather than a guess that could
    // admit an unlaunchable candidate.
    return limit > 0 ? Type::uint32( limit ) : Type::uint32( 1024 );
}

double AutotunerVulkan::submitBaselineUs() {
    if ( submit_baseline_us_ >= 0.0 ) return submit_baseline_us_;

    // An empty command buffer: everything a real launch pays EXCEPT the kernel.
    std::vector<double> us;
    us.reserve( 32 );
    for ( int i = 0; i < 8; ++i ) // warm the queue/driver before measuring
        context_.oneTimeSubmit( []( const vk::raii::CommandBuffer& ) {} );
    for ( int i = 0; i < 32; ++i ) {
        const double t0 = nowUs();
        context_.oneTimeSubmit( []( const vk::raii::CommandBuffer& ) {} );
        us.push_back( nowUs() - t0 );
    }
    submit_baseline_us_ = medianOf( std::move( us ) );
    return submit_baseline_us_;
}

double AutotunerVulkan::timeKernel( const std::function<void()>& launch ) {
    const auto& cfg = solverSystem( solver_ ).autotune;
    const int warmup = std::max( 0, cfg.warmup );
    const int reps = std::max( 1, cfg.reps );

    // Why wall-clock minus a measured baseline, rather than a raw wall clock:
    //
    // With no plan recording, every launch goes through Context::oneTimeSubmit,
    // which submits a one-shot command buffer and blocks on a fence. That round
    // trip costs on the order of 100 us on Windows — comparable to the kernels
    // being timed. It is NOT part of the real run, where the whole step is one
    // recorded command buffer submitted once, so leaving it in would measure the
    // driver instead of the GPU.
    //
    // It also does not cancel out between candidates: timeCandidate() combines
    // the physics, summation and halo measurements with candidate-dependent
    // multipliers (subgrid count, stage count), so a constant per-launch offset
    // is scaled differently per candidate and would bias the tuner toward fewer
    // subgrids. Subtracting it is what makes the comparison meaningful.
    //
    // A GPU timestamp query would be more direct, but the timestamps have to be
    // written into the SAME command buffer as the dispatch, and the neutral
    // KernelRuntime::launch seam does not let a caller supply one. Worth doing
    // when the submit path is reworked for pipelining; not worth a back channel
    // through the seam now.
    const double baseline = submitBaselineUs();

    // The warm-up is not just cache priming: the first launch of a variant also
    // pays its pipeline creation and descriptor-set allocation, and clocks need
    // a moment to reach their boost state.
    for ( int i = 0; i < warmup; ++i ) launch();

    std::vector<double> us;
    us.reserve( reps );
    for ( int i = 0; i < reps; ++i ) {
        const double t0 = nowUs();
        launch(); // submits and waits, so this is complete GPU work
        us.push_back( nowUs() - t0 );
    }

    // Clamp rather than allow negatives: a kernel faster than the submit jitter
    // would otherwise produce a negative proxy and win every comparison.
    return std::max( 0.01, medianOf( std::move( us ) ) - baseline );
}

} // namespace PHOENIX
