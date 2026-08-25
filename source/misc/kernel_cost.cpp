#include "misc/kernel_cost.hpp"

#include <mutex>

namespace {

std::map<std::string, PHOENIX::KernelCostStore::Cost> costs;
double peak_bandwidth_gbs = 0.0;
std::mutex costs_mutex;

} // namespace

void PHOENIX::KernelCostStore::record( const std::string& name, const Cost& cost ) {
    std::lock_guard lock( costs_mutex );
    // launches_per_step is measured elsewhere (by the timing drain, which is the
    // only place that sees a whole step), so a re-compile publishing fresh byte
    // and op counts must not blank it.
    const std::uint32_t launches = costs[name].launches_per_step;
    costs[name] = cost;
    costs[name].launches_per_step = launches;
}

void PHOENIX::KernelCostStore::recordLaunchesPerStep( const std::string& name, std::uint32_t launches ) {
    std::lock_guard lock( costs_mutex );
    costs[name].launches_per_step = launches;
}

std::map<std::string, PHOENIX::KernelCostStore::Cost> PHOENIX::KernelCostStore::snapshot() {
    std::lock_guard lock( costs_mutex );
    return costs;
}

void PHOENIX::KernelCostStore::clear() {
    std::lock_guard lock( costs_mutex );
    costs.clear();
    // The measured bandwidth is a property of the DEVICE, not of the run's
    // samples, so it deliberately survives a clear of the per-kernel data.
}

void PHOENIX::KernelCostStore::setPeakBandwidthGBs( double gbs ) {
    std::lock_guard lock( costs_mutex );
    peak_bandwidth_gbs = gbs;
}

double PHOENIX::KernelCostStore::peakBandwidthGBs() {
    std::lock_guard lock( costs_mutex );
    return peak_bandwidth_gbs;
}
