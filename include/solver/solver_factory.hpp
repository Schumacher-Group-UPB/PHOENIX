#pragma once

/**
 * @file solver_factory.hpp
 * @brief Registration and creation of the concrete time-stepping schemes.
 *
 * Iterators register themselves through REGISTER_SOLVER; the factory creates the
 * one named by system.iterator.
 */

#include <cmath>
#include <limits>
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
#include <cmath>
#include <limits>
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
 * An iterator registers itself at static initialization time under its `--solver` scheme key.
 */
class SolverFactory {
   public:
    /**
     * @brief Instantiates the registered scheme.
     */
    using Creator = std::function<std::unique_ptr<Solver>( SystemParameters& )>;

    /**
     * @brief Marker type selecting an adaptive-step scheme registration.
     */
    using Adaptive = std::true_type;
    /**
     * @brief Marker type selecting a fixed-step scheme registration.
     */
    using Fixed = std::false_type;

    /**
     * @brief Host-safe metadata about one registered scheme.
     */
    struct Info {
        std::string description; ///< human-readable scheme description
        bool is_adaptive;        ///< true for embedded adaptive schemes
    };
    /**
     * @brief A registered scheme: its metadata and its creator.
     */
    struct SolverInfo {
        Info info;         ///< host-safe scheme metadata
        Creator creator;   ///< instantiates the scheme
    };

    /**
     * @brief Register a scheme under @p key with its description and adaptivity.
     * @param[in] key [const std::string&] Scheme key, matched against `system.iterator`.
     * @param[in] description [const std::string&] Human-readable scheme description.
     * @param[in] is_adaptive [const bool] `true` when the scheme provides adaptive time stepping.
     * @param[in] creator [Creator] Factory that instantiates the scheme.
     */
    static void register_solver( const std::string& key, const std::string& description, const bool is_adaptive, Creator creator ) {
        registry_[key] = SolverInfo{ {description, is_adaptive}, std::move( creator ) };
    }

    /**
     * @brief Rejects a Dirichlet value or Neumann flux the working precision cannot hold.
     * The wall constants are baked into the kernels as literals of the working type, so a value (or flux times
     * cell size) beyond the type's range would overflow to infinity and fail late in kernel emission.
     * @param[in] system [const SystemParameters&] Boundaries, spacings and precision.
     * @throws std::invalid_argument naming the axis and the offending quantity.
     */
    static void checkWallValuesFinite( const SystemParameters& system ) {
        const double limit = system.precision == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::max()
                                                                              : (double)std::numeric_limits<float>::max();
        const auto check = [&]( const BoundarySpec& b, double spacing, const char* axis ) {
            const double v = b.isDirichlet() ? (double)b.value : ( b.isNeumann() ? (double)b.value * spacing : 0.0 );
            if ( std::isfinite( v ) && std::abs( v ) <= limit ) return;
            throw std::invalid_argument( std::string( "--boundary " ) + boundaryKindName( b.kind ) + " value " + boundaryValueText( (double)b.value ) +
                                         " on the " + axis + " axis is out of range for the working precision (" +
                                         ( b.isNeumann() ? "flux times cell size must stay below " : "magnitude must stay below " ) +
                                         boundaryValueText( limit ) + ")." );
        };
        check( system.p.boundary_x, (double)system.p.dx, "x" );
        check( system.p.boundary_y, (double)system.p.dy, "y" );
    }

    /**
     * @brief Warns when the reflected FFT length has a prime factor above 7; identical messages for both axes are printed once.
     * Such lengths run through a Bluestein-type FFT whose fp32 round-off is biased, so the norm drifts.
     * @param[in] p [const SystemParameters::Params&] Grid and boundaries; only reflected axes are examined.
     * @note The message names the nearest smaller and larger interior size whose extended length is smooth.
     */
    template <typename Params>
    static void warnRoughSpectralLength( const Params& p ) {
        const auto largestPrime = []( Type::uint32 v ) {
            Type::uint32 big = 1;
            for ( Type::uint32 q = 2; q * q <= v; ++q )
                for ( ; v % q == 0; v /= q ) big = q;
            return v > 1 ? v : big;
        };
        std::string last;
        const auto check = [&]( const BoundarySpec& b, Type::uint32 n, const char* axis ) {
            SpectralExtension e;
            if ( !b.spectralExtension( e ) || e == SpectralExtension::Periodic ) return;
            if ( largestPrime( spectralLength( e, n ) ) <= 7 ) return;
            const auto smooth = [&]( Type::uint32 m ) { return largestPrime( spectralLength( e, m ) ) <= 7; };
            Type::uint32 lo = n - n % 2, hi = n + n % 2;
            while ( lo > 2 && !smooth( lo ) ) lo -= 2;
            while ( !smooth( hi ) ) hi += 2;
            const std::string text =
                std::string( "SSFM wall on the " ) + axis + " axis: the reflected FFT length " + std::to_string( spectralLength( e, n ) ) +
                " has a prime factor above 7, so fp32 round-off drifts the norm (about 1e-6 per step). Use --precision fp64, or a nearby even N "
                "with a smooth extended length: " + std::to_string( lo ) + " or " + std::to_string( hi ) + ".";
            if ( text.substr( text.find( "reflected" ) ) != last ) PHOENIX::print::warn( text );
            last = text.substr( text.find( "reflected" ) );
        };
        check( p.boundary_x, p.N_c, "x" );
        check( p.boundary_y, p.N_r, "y" );
    }

    /**
     * @brief Why a fused or auto execution request would run on the sequential path, or null when it would not.
     * create() applies this fallback, and the GUI Setup shows it so the mode it displays is the one that runs.
     * @param[in] system [const SystemParameters&] Parsed solver clause and boundaries.
     * @return [const char*] Reason text, or null when the requested mode is honoured.
     */
    static const char* sequentialFallbackReason( const SystemParameters& system ) {
        const auto info = registry_.find( system.iterator );
        const bool adaptive_scheme = info != registry_.end() && info->second.info.is_adaptive;
        const bool value_wall = ( system.p.boundary_x.isDirichlet() || system.p.boundary_x.isNeumann() ||
                                  system.p.boundary_y.isDirichlet() || system.p.boundary_y.isNeumann() ) &&
                                !( BoundarySpec::fusedValueWalls( system.p.boundary_x, system.p.boundary_y ) &&
                                   system.p.subgrids_columns * system.p.subgrids_rows == 1 );
        if ( system.iterator == "SSFM" ) return "SSFM is a global spectral method";
        if ( value_wall )
            return "a Dirichlet or Neumann wall next to a periodic or absorber axis, or on several subgrids, is not implemented in the fused kernel";
        if ( adaptive_scheme && system.use_adaptive_timestep ) return "adaptive stepping is variable-step";
        return nullptr;
    }

    /**
     * @brief Instantiate the scheme named by system.iterator.
     * Fused execution is fixed-step only, so SSFM and a scheme that actually uses adaptive
     * stepping fall back to sequential here; a fixed-step run of an adaptive tableau keeps the
     * fused path. FusedTiledStrategy gates this again at runtime for a directly constructed solver.
     * @param[in,out] system [SystemParameters&] The run's parameters.
     * @throws std::invalid_argument When the key names SSFM but the active system declares no SSFM kernel blocks or
     * a boundary axis that no FFT diagonalises (an absorber, a non-zero Dirichlet value or Neumann flux), or when no
     * scheme is registered under the key.
     * @return [std::unique_ptr<Solver>] The constructed scheme.
     * @note SSFM propagates through the FFT of a reflected copy of the grid, which realises a periodic, zero or
     * zero-flux axis, see SpectralExtension. The fused kernel realises a Dirichlet or Neumann wall by rewriting each
     * stage input's ghost cells from its interior (single subgrid, both axes zero, Dirichlet or Neumann); next to a
     * periodic or absorber axis, or on several subgrids, such a wall falls back to the sequential path.
     */
    static std::unique_ptr<Solver> create( SystemParameters& system ) {
        const auto& key = system.iterator;

        if ( system.execution_mode == ExecutionMode::Fused || system.execution_mode == ExecutionMode::Auto ) {
            if ( const char* reason = sequentialFallbackReason( system ) ) {
                if ( system.execution_mode == ExecutionMode::Fused )
                    PHOENIX::print::info( std::string( "Execution: sequential path (" ) + reason +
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
        checkWallValuesFinite( system );
        SpectralExtension unused_extension;
        if ( key == "SSFM" && !( system.p.boundary_x.spectralExtension( unused_extension ) &&
                                 system.p.boundary_y.spectralExtension( unused_extension ) ) )
            throw std::invalid_argument(
                "SSFM supports periodic, zero (dirichlet 0) and zero-flux (neumann 0) boundaries; the requested '" +
                formatBoundarySpec( system.p.boundary_x ) + "'/'" + formatBoundarySpec( system.p.boundary_y ) +
                "' boundary has no FFT diagonalisation. Use an RK/adaptive scheme for an absorber or a non-zero "
                "Dirichlet value or Neumann flux." );
        if ( key == "SSFM" && system.precision != DSL::PrecisionCeiling::FP64 ) warnRoughSpectralLength( system.p );
        auto it = registry_.find( key );
        if ( it != registry_.end() ) {
            return it->second.creator( system );
        }
        throw std::invalid_argument( "Unknown solver: " + key );
    }

    /**
     * @brief Available solver keys and their descriptions.
     * @return [std::map<std::string, Info>] The keyed metadata of every selectable scheme.
     * @note SSFM is omitted when the active system declares no SSFM kernel blocks.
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
 * Registers the creator with SolverFactory and the host-safe metadata registry, so host-only
 * help code can list iterators without pulling in device headers.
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

}
