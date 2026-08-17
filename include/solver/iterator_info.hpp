#pragma once

#include <map>
#include <string>

// Host-safe iterator metadata registry.
//
// Populated by REGISTER_SOLVER (in solver_factory.hpp) at static-init time in
// the nvcc-compiled iterator translation units. Host-only code (help/summary
// printing, GUI) reads this instead of including solver_factory.hpp / solver.hpp,
// which pull in device-only headers (cuda_macro.cuh, cuda_matrix.cuh, ...).
// Keep this header free of any CUDA/thrust includes.
namespace PHOENIX {

struct IteratorInfo {
    std::string description;
    bool is_adaptive;
};

namespace IteratorInfoRegistry {

inline std::map<std::string, IteratorInfo>& registry() {
    static std::map<std::string, IteratorInfo> reg;
    return reg;
}

inline void register_iterator( const std::string& key, std::string description, bool is_adaptive ) {
    registry()[key] = IteratorInfo{ std::move( description ), is_adaptive };
}

} // namespace IteratorInfoRegistry
} // namespace PHOENIX
