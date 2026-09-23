#pragma once

#include <map>
#include <string>

/**
 * @file iterator_info.hpp
 * @brief Host-safe iterator metadata registry.
 *
 * Populated by REGISTER_SOLVER (in solver_factory.hpp) at static-init time in
 * the nvcc-compiled iterator translation units. Host-only code (help/summary
 * printing, GUI) reads this instead of including solver_factory.hpp / solver.hpp,
 * which pull in device-only headers. Keep this header free of any CUDA/thrust
 * includes.
 */
namespace PHOENIX {

/** Metadata about one registered iterator, safe to read on the host. */
struct IteratorInfo {
    std::string description; ///< human-readable scheme description
    bool is_adaptive;        ///< true for embedded adaptive schemes
};

namespace IteratorInfoRegistry {

/** @return the process-wide iterator metadata registry. */
inline std::map<std::string, IteratorInfo>& registry() {
    static std::map<std::string, IteratorInfo> reg;
    return reg;
}

/**
 * @brief Register one iterator's metadata under @p key.
 * @param key          the `--solver` scheme key.
 * @param description  human-readable scheme description.
 * @param is_adaptive  true for embedded adaptive schemes.
 */
inline void register_iterator( const std::string& key, std::string description, bool is_adaptive ) {
    registry()[key] = IteratorInfo{ std::move( description ), is_adaptive };
}

} // namespace IteratorInfoRegistry
} // namespace PHOENIX
