#pragma once
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <chrono>
#include <cstddef>
#include <fstream>

/**
 * @file timeit.hpp
 * @brief Per-kernel timing instrumentation.
 *
 * The store is written by the solver thread (addTime) and read by the GUI and
 * the exporter, which must use the thread-safe snapshot().
 */

/** @brief Process-wide per-kernel timing store. */
namespace PHOENIX::TimeIt {

/** @brief Last recorded duration for @p name, or 0 when it has no samples. */
double get( std::string name );

/** @brief Sum of all recorded durations (NOT wall time — see addTime call sites). */
double totalRuntime();

/**
 * @brief Publish the steady-state wall elapsed time for the run.
 *
 * Written by the solver thread on every output step, after the first step's
 * preparation has been excluded. This is the authoritative "wall clock" the
 * progress rate, the summary and the exporters read; it is a stored value, so
 * it stays frozen once the solver thread stops (unlike reading a live clock).
 */
void setWallElapsed( double seconds );

/** @brief Published steady-state wall elapsed time, or 0 before the first write. */
double wallElapsed();

/**
 * @brief Publish the one-time preparation cost of the run.
 *
 * The first output step, which absorbs first-use JIT compilation and warm-up.
 * Reported separately from, and excluded from, the steady-state wall elapsed.
 */
void setPreparation( double seconds );

/** @brief Published preparation cost, or 0 before the first write. */
double preparationSeconds();

/**
 * @brief Publish the simulation time at which the steady-state window begins.
 *
 * Together with @ref wallElapsed this lets the summary report a rate over the
 * steady window only (the first output step is preparation).
 */
void setWallStartSim( double sim_time );

/** @brief Simulation time at the steady-state origin, or 0 before the first write. */
double wallStartSim();

/**
 * @brief Publish the iteration count at which the steady-state window begins.
 *
 * The first output step's iterations are preparation, not part of the steady
 * window, so a rate over that window must subtract this from the run's total.
 */
void setWallStartIter( std::size_t iteration );

/** @brief Iteration count at the steady-state origin, or 0 before the first write. */
std::size_t wallStartIter();

/** @brief Writes the per-sample series as a whitespace-separated table to @p file. */
void toFile( std::ofstream& file );

/** @brief Records one sample of @p duration seconds under @p name. */
void addTime( const std::string& name, double duration );

/** @brief Drops all samples. */
void clear();

/**
 * @brief Total bytes of per-sample data currently stored (used by the benchmark
 * cache-size cap). Roughly sizeof(double) per stored sample.
 */
size_t memoryBytes();

/**
 * @brief Thread-safe copy of the per-kernel sample series; use this for any read on
 * a thread other than the one calling addTime.
 */
std::map<std::string, std::vector<double>> snapshot();

/**
 * @brief Live-series accessors — only safe from the thread that calls addTime
 * (single instrumentation thread). Prefer snapshot() for cross-thread reads.
 */
std::map<std::string, std::vector<double>>& getTimes();
std::map<std::string, double>& getTimesTotal();

} // namespace PHOENIX::TimeIt

/** @brief Times one evaluation of @p func, recording the elapsed seconds under @p name. */
#define TimeThis( func, name )                                                                                                           \
    {                                                                                                                                    \
        auto _timethis_start = std::chrono::high_resolution_clock::now();                                                                \
        func;                                                                                                                            \
        auto _timethis_end = std::chrono::high_resolution_clock::now();                                                                  \
        auto _timethis_duration = std::chrono::duration_cast<std::chrono::nanoseconds>( _timethis_end - _timethis_start ).count() / 1E9; \
        PHOENIX::TimeIt::addTime( name, _timethis_duration );                                                                            \
    }
