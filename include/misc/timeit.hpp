#pragma once
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <chrono>
#include <fstream>

namespace PHOENIX::TimeIt {

double get( std::string name );

double totalRuntime();

void toFile( std::ofstream& file );

void addTime( const std::string& name, double duration );

void clear();

// Total bytes of per-sample data currently stored (used by the benchmark
// cache-size cap). Roughly sizeof(double) per stored sample.
size_t memoryBytes();

// Snapshot of the per-kernel sample series. The instrumentation store is
// written by the solver thread (addTime) and read by the GUI/export code, so
// all reads on another thread must go through this thread-safe copy.
std::map<std::string, std::vector<double>> snapshot();

// Legacy accessors — only safe from the thread that calls addTime (single
// instrumentation thread). Prefer snapshot() for cross-thread reads.
std::map<std::string, std::vector<double>>& getTimes();
std::map<std::string, double>& getTimesTotal();

} // namespace PHOENIX::TimeIt

// build a macro that takes a function as an argument, calls the function and then returns the runtime of said function
#define TimeThis( func, name )                                                                                                           \
    {                                                                                                                                    \
        auto _timethis_start = std::chrono::high_resolution_clock::now();                                                                \
        func;                                                                                                                            \
        auto _timethis_end = std::chrono::high_resolution_clock::now();                                                                  \
        auto _timethis_duration = std::chrono::duration_cast<std::chrono::nanoseconds>( _timethis_end - _timethis_start ).count() / 1E9; \
        PHOENIX::TimeIt::addTime( name, _timethis_duration );                                                                            \
    }
