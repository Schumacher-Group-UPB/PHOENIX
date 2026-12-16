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
 * Written by the solver thread, read through the thread-safe snapshot().
 */

/**
 * @brief Process-wide per-kernel timing store.
 */
namespace PHOENIX::TimeIt {

/**
 * @brief Last recorded duration for @p name, or 0 when it has no samples.
 * @param[in] name [std::string] Kernel label.
 * @return [double] Most recent duration in seconds, or 0 when @p name has no samples.
 */
double get( std::string name );

/**
 * @brief Sum of all recorded durations (NOT wall time — see addTime call sites).
 * @return [double] Total in seconds, summed over every kernel.
 */
double totalRuntime();

/**
 * @brief Publishes the steady-state wall elapsed time for the run.
 * @param[in] seconds [double] Steady-state wall time in seconds.
 * @note Stored rather than read live, so it stays frozen once the solver thread stops.
 */
void setWallElapsed( double seconds );

/**
 * @brief Published steady-state wall elapsed time, or 0 before the first write.
 * @return [double] Wall time in seconds.
 */
double wallElapsed();

/**
 * @brief Publishes the one-time preparation cost of the run.
 * @param[in] seconds [double] Preparation time in seconds.
 * @note The first output step, which absorbs first-use JIT compilation and warm-up, and is
 * excluded from the steady-state wall elapsed.
 */
void setPreparation( double seconds );

/**
 * @brief Published preparation cost, or 0 before the first write.
 * @return [double] Preparation time in seconds.
 */
double preparationSeconds();

/**
 * @brief Stores the simulation time at the start of the steady-state window.
 * @param[in] sim_time [double] Simulation time at the window start.
 */
void setWallStartSim( double sim_time );

/**
 * @brief Simulation time at the steady-state origin, or 0 before the first write.
 * @return [double] Simulation time at the window start.
 */
double wallStartSim();

/**
 * @brief Publishes the iteration count at which the steady-state window begins.
 * @param[in] iteration [std::size_t] Solver iteration count at the window start.
 */
void setWallStartIter( std::size_t iteration );

/**
 * @brief Iteration count at the steady-state origin, or 0 before the first write.
 * @return [std::size_t] Solver iteration count at the window start.
 */
std::size_t wallStartIter();

/**
 * @brief Writes the per-sample series as a whitespace-separated table to @p file.
 * A run that sampled nothing has an empty map, so only the header is written.
 * Kernels may also be added mid-run, leaving later entries shorter than the
 * first; those samples are padded with zeros instead of being read out of range.
 * @param[in,out] file [std::ofstream&] Open output stream receiving the table; one header line, then one row per sample index.
 */
void toFile( std::ofstream& file );

/**
 * @brief Appends one duration to the series and to the running total.
 * @param[in] name [const std::string&] Kernel label; a new series is created when absent.
 * @param[in] duration [double] Elapsed time of the call in seconds.
 */
void addTime( const std::string& name, double duration );

/**
 * @brief Drops the samples, the totals and the wall-clock window marks.
 */
void clear();

/**
 * @brief Total bytes of per-sample data stored, roughly sizeof(double) per sample.
 * @return [size_t] Bytes of sample data recorded since the last clear().
 */
size_t memoryBytes();

/**
 * @brief Thread-safe copy of the per-kernel sample series; use this off the addTime thread.
 * @return [std::map<std::string, std::vector<double>>] Copy of every kernel's samples in seconds, keyed by kernel label.
 */
std::map<std::string, std::vector<double>> snapshot();

/**
 * @brief Live-series accessors; safe only from the thread that calls addTime.
 * @return [std::map<std::string, std::vector<double>>&] Reference to the live sample series in seconds, keyed by kernel label; not locked.
 * @warning Intended for the thread that calls addTime.
 */
std::map<std::string, std::vector<double>>& getTimes();
/**
 * @brief Live-series accessors; safe only from the thread that calls addTime.
 * @return [std::map<std::string, double>&] Reference to the live running total in seconds, keyed by kernel label; not locked.
 * @warning Intended for the thread that calls addTime.
 */
std::map<std::string, double>& getTimesTotal();

}

/**
 * @brief Times one evaluation of @p func, recording the elapsed seconds under @p name.
 */
#define TimeThis( func, name )                                                                                                           \
    {                                                                                                                                    \
        auto _timethis_start = std::chrono::high_resolution_clock::now();                                                                \
        func;                                                                                                                            \
        auto _timethis_end = std::chrono::high_resolution_clock::now();                                                                  \
        auto _timethis_duration = std::chrono::duration_cast<std::chrono::nanoseconds>( _timethis_end - _timethis_start ).count() / 1E9; \
        PHOENIX::TimeIt::addTime( name, _timethis_duration );                                                                            \
    }
