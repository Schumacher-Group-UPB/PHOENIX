#pragma once

/**
 * @file host_mirror_sync.hpp
 * @brief Generation-based cache state for a device matrix's host mirror.
 *
 * Kept dependency-free so the decision is host-testable without a backend.
 */

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace PHOENIX {

/**
 * @brief Per-matrix host-mirror generation bookkeeping.
 */
class HostMirrorSync {
   public:
    static constexpr std::uint64_t kNeverSynced = ~std::uint64_t( 0 ); ///< Sentinel: the mirror was never known to match the device.

    /**
     * @brief Drop all cached generations and reset the display aggregate.
     * @param[in] matrices [std::size_t] Number of chained matrices to track.
     */
    void reset( std::size_t matrices ) {
        synced_.assign( matrices, kNeverSynced );
        display_generation_ = kNeverSynced;
    }

    /**
     * @brief Number of chained matrices tracked.
     * @return [std::size_t] the number of chained matrices tracked.
     */
    std::size_t size() const {
        return synced_.size();
    }

    /**
     * @brief Whether the host mirror of a chained matrix is current.
     * @param[in] matrix [std::size_t] Index of the chained matrix.
     * @param[in] generation [std::uint64_t] The generation to test.
     * @return [bool] true when @p matrix's mirror already matches @p generation.
     */
    bool isCurrent( std::size_t matrix, std::uint64_t generation ) const {
        return matrix < synced_.size() && synced_[matrix] == generation;
    }

    /**
     * @brief Record a device->host download at @p generation.
     * @param[in] matrix [std::size_t] Index of the chained matrix.
     * @param[in] generation [std::uint64_t] Device generation counter the mirror now matches.
     */
    void markDownloaded( std::size_t matrix, std::uint64_t generation ) {
        if ( matrix < synced_.size() ) synced_[matrix] = generation;
    }

    /**
     * @brief Record a host->device upload (invalidate the display aggregate).
     * @param[in] matrix [std::size_t] Index of the chained matrix.
     * @param[in] generation [std::uint64_t] Device generation counter the mirror now matches.
     */
    void markUploaded( std::size_t matrix, std::uint64_t generation ) {
        if ( matrix < synced_.size() ) synced_[matrix] = generation;
        display_generation_ = kNeverSynced;
    }

    /**
     * @brief Whether the display aggregate is current.
     * @param[in] generation [std::uint64_t] The generation to test.
     * @return [bool] true when the display aggregate was summed at @p generation.
     */
    bool aggregateCurrent( std::uint64_t generation ) const {
        return display_generation_ == generation;
    }

    /**
     * @brief Record the generation the display aggregate was summed at.
     * @param[in] generation [std::uint64_t] Device generation counter the mirror now matches.
     */
    void markAggregate( std::uint64_t generation ) {
        display_generation_ = generation;
    }

    /**
     * @brief Exchange this state with @p other.
     * @param[in,out] other [HostMirrorSync&] State exchanged with this one.
     */
    void swap( HostMirrorSync& other ) noexcept {
        synced_.swap( other.synced_ );
        std::swap( display_generation_, other.display_generation_ );
    }

   private:
    std::vector<std::uint64_t> synced_;                  ///< per chained matrix
    std::uint64_t display_generation_ = kNeverSynced;    ///< aggregate generation
};

}
