#pragma once

/**
 * @file host_mirror_sync.hpp
 * @brief Generation-based cache state for a device matrix's host mirror.
 *
 * Device state changes once per solver batch (a "generation"). Kernel writes
 * cannot touch a DeviceMatrix flag, so a shared monotonic clock
 * (DeviceMatrixBase::state_generation) marks the transitions and every mirror
 * records the generation it last matched. ensureHostCurrent() then downloads at
 * most once per generation, no matter how many consumers ask, while the device
 * stays authoritative (a pending host edit supersedes it).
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
    /** Sentinel: the mirror was never known to match the device. */
    static constexpr std::uint64_t kNeverSynced = ~std::uint64_t( 0 );

    /** @brief Drop all cached generations for @p matrices chained matrices. */
    void reset( std::size_t matrices ) {
        synced_.assign( matrices, kNeverSynced );
        display_generation_ = kNeverSynced;
    }

    /** @return the number of chained matrices tracked. */
    std::size_t size() const {
        return synced_.size();
    }

    /**
     * @param matrix      index of the chained matrix.
     * @param generation  the generation to test.
     * @return true when @p matrix's mirror already matches @p generation.
     */
    bool isCurrent( std::size_t matrix, std::uint64_t generation ) const {
        return matrix < synced_.size() && synced_[matrix] == generation;
    }

    /** @brief Record a device->host download at @p generation. */
    void markDownloaded( std::size_t matrix, std::uint64_t generation ) {
        if ( matrix < synced_.size() ) synced_[matrix] = generation;
    }

    /** @brief Record a host->device upload (invalidate the display aggregate). */
    void markUploaded( std::size_t matrix, std::uint64_t generation ) {
        if ( matrix < synced_.size() ) synced_[matrix] = generation;
        display_generation_ = kNeverSynced;
    }

    /** @return true when the display aggregate was summed at @p generation. */
    bool aggregateCurrent( std::uint64_t generation ) const {
        return display_generation_ == generation;
    }

    /** @brief Record the generation the display aggregate was summed at. */
    void markAggregate( std::uint64_t generation ) {
        display_generation_ = generation;
    }

    /** @brief Exchange this state with @p other. */
    void swap( HostMirrorSync& other ) noexcept {
        synced_.swap( other.synced_ );
        std::swap( display_generation_, other.display_generation_ );
    }

   private:
    std::vector<std::uint64_t> synced_;                  ///< per chained matrix
    std::uint64_t display_generation_ = kNeverSynced;    ///< aggregate generation
};

} // namespace PHOENIX
