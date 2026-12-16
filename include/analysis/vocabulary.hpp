#pragma once

/**
 * @file vocabulary.hpp
 * @brief The keyword tables of the analysis clauses, shared by the parsers, the runstring writer and the GUI.
 */

#include <array>
#include <string>

#include "analysis/spectrum.hpp"

namespace PHOENIX::Analysis {

inline constexpr std::array<const char*, 4> kWindowFnNames = { "gauss", "hann", "blackman", "flat" }; ///< `win` keywords, indexed by WindowFnType.
inline constexpr std::array<const char*, 6> kObservableReducers = { "sum", "mean", "max", "min", "absmax", "field" }; ///< Observable reducers; `field` keeps the whole grid instead of reducing it (the declaration also accepts `none`).
inline constexpr std::array<const char*, 2> kObservableKeys = { "scalar", "analysis" }; ///< Observable destinations: `scalar.txt` column or analysis CSV.
inline constexpr std::array<const char*, 3> kNoiseTypeNames = { "uniform", "gauss", "perlin" }; ///< Initial-state noise distributions (`--initRandom`), also the envelope editor's noise layers.

/**
 * @brief Whether a reducer name selects the field output.
 * @param[in] reducer [const std::string&] Reducer name as stored on an ObservableSpec.
 * @return [bool] True for `field` or `none`.
 */
inline bool isFieldReducer( const std::string& reducer ) { return reducer == "field" || reducer == "none"; }

}
