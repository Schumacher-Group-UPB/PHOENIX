#pragma once

/**
 * @file iterator_info.hpp
 * @brief Host-safe iterator metadata registry.
 *
 * Populated by REGISTER_SOLVER at static-init time; host-only code reads this
 * instead of including solver_factory.hpp. Keep it free of CUDA headers.
 */

#include <map>
#include <string>

namespace PHOENIX {

/**
 * @brief Metadata about one registered iterator, safe to read on the host.
 */
struct IteratorInfo {
    std::string description; ///< human-readable scheme description
    bool is_adaptive;        ///< true for embedded adaptive schemes
};

namespace IteratorInfoRegistry {

/**
 * @brief Process-wide registry of iterator metadata, keyed by scheme name.
 * @return [std::map<std::string, IteratorInfo>&] the process-wide iterator metadata registry.
 */
inline std::map<std::string, IteratorInfo>& registry() {
    static std::map<std::string, IteratorInfo> reg;
    return reg;
}

/**
 * @brief Register one iterator's metadata under @p key.
 * @param[in] key [const std::string&] The `--solver` scheme key.
 * @param[in] description [std::string] Human-readable scheme description.
 * @param[in] is_adaptive [bool] true for embedded adaptive schemes.
 */
inline void register_iterator( const std::string& key, std::string description, bool is_adaptive ) {
    registry()[key] = IteratorInfo{ std::move( description ), is_adaptive };
}

}
}
