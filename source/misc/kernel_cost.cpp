/**
 * @file kernel_cost.cpp
 * @brief Process-wide storage for the per-kernel cost model.
 */

#include "misc/kernel_cost.hpp"

#include <mutex>

namespace {

std::map<std::string, PHOENIX::KernelCostStore::Cost> costs; ///< Cost per kernel label; guarded by costs_mutex.
double peak_bandwidth_gbs = 0.0; ///< Achievable device bandwidth in GB/s; 0 when not measured; guarded by costs_mutex.
std::mutex costs_mutex; ///< Guards costs and peak_bandwidth_gbs.

}

void PHOENIX::KernelCostStore::record( const std::string& name, const Cost& cost ) {
    std::lock_guard lock( costs_mutex );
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
}

void PHOENIX::KernelCostStore::setPeakBandwidthGBs( double gbs ) {
    std::lock_guard lock( costs_mutex );
    peak_bandwidth_gbs = gbs;
}

double PHOENIX::KernelCostStore::peakBandwidthGBs() {
    std::lock_guard lock( costs_mutex );
    return peak_bandwidth_gbs;
}
