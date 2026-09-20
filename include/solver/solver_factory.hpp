#pragma once

#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "solver/solver.hpp"
#include "solver/iterator_info.hpp"

// Include all the solvers here
#include "solver/iterator/runge_kutta.cuh"
#include "solver/iterator/bogacki.cuh"
#include "solver/iterator/cash_karp.cuh"
#include "solver/iterator/midpoint.cuh"
#include "solver/iterator/heun.cuh"
#include "solver/iterator/houwen_wray.cuh"
#include "solver/iterator/newton.cuh"
#include "solver/iterator/nsrk78.cuh"
#include "solver/iterator/ssprk3.cuh"
#include "solver/iterator/nystroem.cuh"
#include "solver/iterator/fehlberg.cuh"
#include "solver/iterator/dormand_prince.cuh"

#include <unordered_map>
#include <memory>
#include <functional>
#include <string>
#include <vector>
#include <stdexcept>
#include <utility>
#include <type_traits>

namespace PHOENIX {

class SolverFactory {
   public:
    using Creator = std::function<std::unique_ptr<Solver>( SystemParameters& )>;

    using Adaptive = std::true_type;
    using Fixed = std::false_type;

    struct Info {
        std::string description;
        bool is_adaptive;
    };
    struct SolverInfo {
        Info info;
        Creator creator;
    };

    // Register a solver with key, description, and creation function
    static void register_solver( const std::string& key, const std::string& description, const bool is_adaptive, Creator creator ) {
        registry_[key] = SolverInfo{ {description, is_adaptive}, std::move( creator ) };
    }

    // Create a solver based on the iterator name in system parameters.
    //
    // SSFM is capability-gated by the active system document (D-C1-22): it is
    // only available when the document declares all three SSFM kernel blocks.
    // A system without them rejects `--iterator SSFM` with a clear error rather
    // than silently falling back to another iterator.
    static std::unique_ptr<Solver> create( SystemParameters& system ) {
        const auto& key = system.iterator;
        if ( key == "SSFM" && !System::activeDocument().hasSsfm() ) {
            std::string available;
            for ( const auto& [k, info] : available_solvers() ) {
                if ( !available.empty() ) available += ", ";
                available += k;
            }
            throw std::invalid_argument(
                "Iterator 'SSFM' is unavailable for system '" + System::activeDocument().name
                + "': it declares no SSFM kernel blocks. Available iterators: " + available );
        }
        auto it = registry_.find( key );
        if ( it != registry_.end() ) {
            return it->second.creator( system );
        }
        throw std::invalid_argument( "Unknown solver: " + key );
    }

    // List of available solver keys and their descriptions. SSFM is omitted
    // when the active system declares no SSFM kernel blocks (D-C1-22).
    static std::map<std::string, Info> available_solvers() {
        std::map<std::string, Info> result;
        const bool ssfm_ok = System::activeDocument().hasSsfm();
        for ( const auto& [key, el] : registry_ ) {
            if ( key == "SSFM" && !ssfm_ok ) continue;
            result[key] = el.info;
        }
        return result;
    }

   private:
    static inline std::unordered_map<std::string, SolverInfo> registry_;
};

// Registration macro. Registers the concrete creator with SolverFactory (device
// side) AND the host-safe metadata registry (see iterator_info.hpp) so host-only
// code (help/summary) can list iterators without pulling in device headers.
#define REGISTER_SOLVER( KEY, CLASS, ADAPTIVE, DESCRIPTION )                                                                                                       \
    namespace {                                                                                                                                                    \
    struct CLASS##Registrator {                                                                                                                                    \
        CLASS##Registrator() {                                                                                                                                     \
            PHOENIX::SolverFactory::register_solver( KEY, DESCRIPTION, ADAPTIVE,[]( PHOENIX::SystemParameters & sys ) { return std::make_unique<CLASS>( sys ); } ); \
            PHOENIX::IteratorInfoRegistry::register_iterator( KEY, DESCRIPTION, ADAPTIVE );                                                                       \
        }                                                                                                                                                          \
    };                                                                                                                                                             \
    static CLASS##Registrator reg_##CLASS;                                                                                                                         \
    }

} // namespace PHOENIX
