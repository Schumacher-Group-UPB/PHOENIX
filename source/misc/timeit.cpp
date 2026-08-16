#include "misc/timeit.hpp"

#include <mutex>

namespace {

std::map<std::string, std::vector<double>> times;
std::map<std::string, double>              times_total;
size_t                                    times_bytes = 0;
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

void PHOENIX::TimeIt::toFile( std::ofstream& file ) {
    std::lock_guard lock( times_mutex );
    file << "iteration ";
    for ( const auto& [key, total] : times ) {
        file << key << " ";
    }
    file << std::endl;
    for ( auto index = 0; index < times.begin()->second.size(); index++ ) {
        file << index << " ";
        for ( const auto& [key, value] : times ) {
            file << value[index] << " ";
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
    times_bytes = 0;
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
