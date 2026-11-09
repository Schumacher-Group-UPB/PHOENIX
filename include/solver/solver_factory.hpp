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
#include "misc/print.hpp"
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
        const auto& key = system.iterator;

        // Fused execution (D1 subplan 08) is fixed-step only. SSFM has no fused
        // variant at all, and an embedded-pair scheme only falls back when the
        // run actually uses adaptive stepping; a fixed-step run of an adaptive
        // tableau still gets the fused path (D-D1-4). `auto` (D-D1-9) is only
        // meaningful where fused is possible, so here it also collapses to
        // sequential. The FusedTiledStrategy also gates this at runtime for a
        // directly constructed solver.
        if ( system.execution_mode == ExecutionMode::Fused || system.execution_mode == ExecutionMode::Auto ) {
            const auto info = registry_.find( key );
            const bool adaptive_scheme = info != registry_.end() && info->second.info.is_adaptive;
            if ( key == "SSFM" || ( adaptive_scheme && system.use_adaptive_timestep ) ) {
                // Fused is the DEFAULT mode, so this fallback is the normal path
                // for SSFM and adaptive runs. Say which path actually runs (the
                // parse-time banner only echoes what was requested).
                if ( system.execution_mode == ExecutionMode::Fused )
                    PHOENIX::print::info(
                        std::string( "Execution: sequential path (" ) +
                        ( key == "SSFM" ? "SSFM is a global spectral method" : "adaptive stepping is variable-step" ) +
                        "; fused needs a fixed-step plan)." );
                system.execution_mode = ExecutionMode::Sequential;
            }
        }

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
        // SSFM propagates through the FFT, i.e. in a PERIODIC box: it has no
        // halo and therefore never sees `--boundary zero`/`absorber`. A wall in
        // the runstring is silently periodic for the spectral step, which is a
        // different model from the one the same run gets with an RK scheme, so
        // say so once instead of leaving the mismatch to the physics.
        if ( key == "SSFM" && !( system.p.boundary_x.isPeriodic() && system.p.boundary_y.isPeriodic() ) )
            PHOENIX::print::warn(
                "SSFM is a spectral method in a periodic box: the requested '" +
                std::string( boundaryKindName( system.p.boundary_x.kind ) ) + "'/'" +
                boundaryKindName( system.p.boundary_y.kind ) +
                "' boundary is not applied (the FFT wraps). Use --boundary periodic for this run, or an "
                "RK/adaptive scheme for a wall/absorber." );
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
