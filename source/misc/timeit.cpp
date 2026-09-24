#include "misc/timeit.hpp"

#include <mutex>

namespace {

std::map<std::string, std::vector<double>> times;
std::map<std::string, double>              times_total;
size_t                                    times_bytes = 0;
double                                    wall_elapsed_s = 0.0;
double                                    preparation_s  = 0.0;
double                                    wall_start_sim = 0.0;
std::size_t                               wall_start_iter = 0;
std::mutex                                times_mutex;

} // namespace

double PHOENIX::TimeIt::get( std::string name ) {
    std::lock_guard lock( times_mutex );
    if ( times[name].size() == 0 )
        return 0;
    return times[name].back();
}

double PHOENIX::TimeIt::totalRuntime() {
    std::lock_guard lock( times_mutex );
    double total = 0;
    for ( const auto& [key, value] : times_total ) {
        total += value;
    }
    return total;
}

void PHOENIX::TimeIt::setWallElapsed( double seconds ) {
    std::lock_guard lock( times_mutex );
    wall_elapsed_s = seconds;
}

double PHOENIX::TimeIt::wallElapsed() {
    std::lock_guard lock( times_mutex );
    return wall_elapsed_s;
}

void PHOENIX::TimeIt::setPreparation( double seconds ) {
    std::lock_guard lock( times_mutex );
    preparation_s = seconds;
}

double PHOENIX::TimeIt::preparationSeconds() {
    std::lock_guard lock( times_mutex );
    return preparation_s;
}

void PHOENIX::TimeIt::setWallStartSim( double sim_time ) {
    std::lock_guard lock( times_mutex );
    wall_start_sim = sim_time;
}

double PHOENIX::TimeIt::wallStartSim() {
    std::lock_guard lock( times_mutex );
    return wall_start_sim;
}

void PHOENIX::TimeIt::setWallStartIter( std::size_t iteration ) {
    std::lock_guard lock( times_mutex );
    wall_start_iter = iteration;
}

std::size_t PHOENIX::TimeIt::wallStartIter() {
    std::lock_guard lock( times_mutex );
    return wall_start_iter;
}

void PHOENIX::TimeIt::toFile( std::ofstream& file ) {
    std::lock_guard lock( times_mutex );
    file << "iteration ";
    for ( const auto& [key, total] : times ) {
        (void)total;
        file << key << " ";
    }
    file << std::endl;
    // A run that sampled no iteration (e.g. a resume that already sits at t_max)
    // has an empty map: writing the header only is correct. Dereferencing
    // times.begin() here was undefined behaviour and produced a runaway file.
    if ( times.empty() ) return;
    const std::size_t samples = times.begin()->second.size();
    for ( std::size_t index = 0; index < samples; index++ ) {
        file << index << " ";
        for ( const auto& [key, value] : times ) {
            // Kernels can be added mid-run, so a map entry may be shorter than
            // the first one; pad rather than read out of range.
            file << ( index < value.size() ? value[index] : 0.0 ) << " ";
        }
        file << std::endl;
    }
}

void PHOENIX::TimeIt::addTime( const std::string& name, double duration ) {
    std::lock_guard lock( times_mutex );
    if ( not times.count( name ) )
        times_total[name] = 0;
    times[name].emplace_back( duration );
    times_total[name] += duration;
    times_bytes += sizeof( double );
}

void PHOENIX::TimeIt::clear() {
    std::lock_guard lock( times_mutex );
    times.clear();
    times_total.clear();
    times_bytes   = 0;
    wall_elapsed_s = 0.0;
    preparation_s  = 0.0;
    wall_start_sim = 0.0;
    wall_start_iter = 0;
}

size_t PHOENIX::TimeIt::memoryBytes() {
    std::lock_guard lock( times_mutex );
    return times_bytes;
}

std::map<std::string, std::vector<double>> PHOENIX::TimeIt::snapshot() {
    std::lock_guard lock( times_mutex );
    return times;
}

std::map<std::string, std::vector<double>>& PHOENIX::TimeIt::getTimes() {
    return times;
}

std::map<std::string, double>& PHOENIX::TimeIt::getTimesTotal() {
    return times_total;
}
