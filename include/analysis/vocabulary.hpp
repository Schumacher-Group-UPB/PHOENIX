#pragma once

/**
 * @file vocabulary.hpp
 * @brief The keyword tables of the analysis clauses, shared by the parsers, the runstring writer and the GUI.
 */

#include <array>

#include "analysis/spectrum.hpp"

namespace PHOENIX::Analysis {

inline constexpr std::array<const char*, 4> kWindowFnNames = { "gauss", "hann", "blackman", "flat" }; ///< `win` keywords, indexed by WindowFnType.
inline constexpr std::array<const char*, 5> kObservableReducers = { "sum", "mean", "max", "min", "absmax" }; ///< Observable reducers.
inline constexpr std::array<const char*, 2> kObservableKeys = { "scalar", "analysis" }; ///< Observable destinations: `scalar.txt` column or analysis CSV.
inline constexpr std::array<const char*, 3> kNoiseTypeNames = { "uniform", "gauss", "perlin" }; ///< Initial-state noise distributions (`--initRandom`), also the envelope editor's noise layers.

}
