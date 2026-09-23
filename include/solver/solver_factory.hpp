#pragma once

/**
 * @file solver_factory.hpp
 * @brief Registration and creation of the concrete time-stepping schemes.
 *
 * Concrete iterators register themselves through REGISTER_SOLVER; the factory
 * creates the one named by system.iterator. The macro also registers host-safe
 * metadata (iterator_info.hpp) so help/summary code can list iterators without
 * pulling in device headers.
 */

#include "system/system_parameters.hpp"
#include "system/definition/active_system.hpp"
#include "solver/solver.hpp"
#include "solver/iterator_info.hpp"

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

/**
 * @brief Factory and registry for the concrete Solver subclasses.
 *
 * An iterator registers itself at static initialization time under its
 * `--solver` scheme key; create() instantiates the one the run selected.
 */
class SolverFactory {
   public:
    /** Instantiates the registered scheme. */
    using Creator = std::function<std::unique_ptr<Solver>( SystemParameters& )>;

    using Adaptive = std::true_type;
    using Fixed = std::false_type;

    /** Host-safe metadata about one registered scheme. */
    struct Info {
        std::string description; ///< human-readable scheme description
        bool is_adaptive;        ///< true for embedded adaptive schemes
    };
    /** A registered scheme: its metadata and its creator. */
    struct SolverInfo {
        Info info;         ///< host-safe scheme metadata
        Creator creator;   ///< instantiates the scheme
    };

    /** Register a scheme under @p key with its description and adaptivity. */
    static void register_solver( const std::string& key, const std::string& description, const bool is_adaptive, Creator creator ) {
        registry_[key] = SolverInfo{ {description, is_adaptive}, std::move( creator ) };
    }

    /**
     * @brief Instantiate the scheme named by system.iterator.
     *
     * SSFM is capability-gated by the active system document: it is only
     * available when the document declares all three SSFM kernel blocks. A
     * system without them rejects `--solver SSFM` with a clear error rather
     * than silently falling back to another iterator.
     *
     * @param system  the run's parameters.
     * @return        the constructed scheme.
     * @throws std::invalid_argument when the key is unknown or the scheme is
     *         unavailable for the active system.
     */
    static std::unique_ptr<Solver> create( SystemParameters& system ) {
        // `sequential` is installed by the Solver constructor from
        // system.execution_mode (subplan 06). The fused strategy lands in
        // subplan 08; reject the mode here first, with a scheme-aware message,
        // rather than silently running sequential.
        if ( system.execution_mode == ExecutionMode::Fused ) {
            throw std::invalid_argument(
                "Fused execution ('--solver " + system.iterator + " fused') is not yet available; "
                "use '--solver " + system.iterator + " sequential'." );
        }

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

    /**
     * @brief List of available solver keys and their descriptions.
     *
     * SSFM is omitted when the active system declares no SSFM kernel blocks.
     * @return the keyed metadata of every selectable scheme.
     */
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
    static inline std::unordered_map<std::string, SolverInfo> registry_; ///< keyed scheme registry
};

/**
 * @brief Registration macro for a concrete iterator.
 *
 * Registers the concrete creator with SolverFactory (device side) AND the
 * host-safe metadata registry (see iterator_info.hpp) so host-only code
 * (help/summary) can list iterators without pulling in device headers.
 */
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
