#pragma once

/**
 * @file level_transfer.hpp
 * @brief Device side of the refinement zones: the transfer tables of the host zone model, uploaded once, and the
 * launches that fill a level from its parent and restrict it back.
 *
 * The tables are those of Zones::PatchHierarchy (flat indices with the halos of the run's matrices). Every state
 * component of a level is transferred with the same tables by the `level_transfer` kernel, one launch per table
 * kind. The launches go through Dispatcher::launchInPlan(), so inside Solver::recordSuperstep() they are part of the
 * recorded plan and during setup they run eagerly.
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "backend/kernel_key.hpp"
#include "solver/tagged_device_buffer.hpp"
#include "system/patch_hierarchy.hpp"

namespace PHOENIX {

class Solver;
template <typename T>
class DeviceMatrix;

/**
 * @brief Persistent device copies of the transfer tables of every refined level, and the launches that use them.
 * @note Owns device allocations; created by Solver::initializeZoneLevels() after the level matrices exist.
 */
class LevelTransfer {
   public:
    /**
     * @brief Uploads the tables and weights of every level.
     * @param[in,out] solver [Solver&] Solver whose dispatcher allocates the buffers and whose level containers are transferred.
     * @param[in] hierarchy [std::shared_ptr<const Zones::PatchHierarchy>] Hierarchy built with the halos of the solver's matrices.
     */
    LevelTransfer( Solver& solver, std::shared_ptr<const Zones::PatchHierarchy> hierarchy );

    /**
     * @brief Fills level @p level from level `level - 1` at the parent's current state: unused cells are zeroed, ring cells interpolated
     * and the non-owner copies of core cells copied from the owner.
     * @param[in] level [int] Refined level `>= 1`.
     * @note Launches every state component. Lands in the recording plan while one records, runs eagerly otherwise.
     */
    void fill( int level );

    /**
     * @brief Restricts level @p level into every atlas copy of the covered cells of level `level - 1`.
     * @param[in] level [int] Refined level `>= 1`.
     * @note Launches every state component, like fill().
     */
    void restrictToParent( int level );

    /**
     * @brief Initializes every refined level from the base state: the core cells of each level are interpolated from the
     * parent, coarsest level first, then every level is filled once.
     * @note Eager. Builds the large core-interpolation table of one level at a time and frees it afterwards. The base state is
     * left as it is, so the composite is not restricted into it.
     */
    void initializeFromParent();

    /**
     * @brief The hierarchy the tables were built from.
     * @return [const Zones::PatchHierarchy&] The hierarchy.
     */
    const Zones::PatchHierarchy& hierarchy() const { return *hierarchy_; }

   private:
    /**
     * @brief One index table on the device.
     */
    struct Table {
        TaggedDeviceBuffer dst;  ///< Destination flat indices.
        TaggedDeviceBuffer src;  ///< Source flat indices (`taps` per entry), empty for the zero table.
        TaggedDeviceBuffer type; ///< Weight-set index per entry (interpolation only).
        std::size_t count = 0;   ///< Entries.
    };

    /**
     * @brief The four tables of one refined level.
     */
    struct LevelTables {
        Table zero;        ///< Cells outside every block.
        Table copy;        ///< Non-owner copies of core cells.
        Table interpolate; ///< Ring cells.
        Table restriction; ///< Parent cells covered by the level.
    };

    /**
     * @brief Uploads one table.
     * @param[out] table [Table&] Receives the device buffers.
     * @param[in] dst [const std::vector<int32_t>&] Destination indices.
     * @param[in] src [const std::vector<int32_t>&] Source indices, empty for none.
     * @param[in] type [const std::vector<uint8_t>&] Weight-set indices, empty for none.
     * @param[in] name [const std::string&] Buffer name prefix.
     */
    void upload( Table& table, const std::vector<int32_t>& dst, const std::vector<int32_t>& src,
                 const std::vector<uint8_t>& type, const std::string& name );

    /**
     * @brief Launches one transfer of one state component.
     * @param[in] mode [TransferMode] Which transfer.
     * @param[in] taps [int] Source cells per entry (0 for zero and copy).
     * @param[in] table [Table&] The table to run.
     * @param[in,out] weights [TaggedDeviceBuffer&] Weights of the transfer (the interpolation or restriction set).
     * @param[in,out] src [DeviceMatrix<Type::complex>&] Source state (the destination itself for zero and copy).
     * @param[in] src_level [int] Level of @p src.
     * @param[in,out] dst [DeviceMatrix<Type::complex>&] Destination state.
     * @param[in] dst_level [int] Level of @p dst.
     * @param[in] label [const char*] Launch label.
     */
    void launch( TransferMode mode, int taps, Table& table, TaggedDeviceBuffer& weights, DeviceMatrix<Type::complex>& src,
                 int src_level, DeviceMatrix<Type::complex>& dst, int dst_level, const char* label );

    Solver& solver_;                                          ///< Owning solver.
    std::shared_ptr<const Zones::PatchHierarchy> hierarchy_;  ///< Source of the tables.
    std::vector<LevelTables> levels_;                         ///< Tables of levels 1, 2, ... (index `level - 1`).
    TaggedDeviceBuffer interpolation_weights_;                ///< 4 weight sets of 16 taps in the run's real precision.
    TaggedDeviceBuffer restriction_weights_;                  ///< `taps^2` weights in the run's real precision.
    int restriction_taps_ = 0;                                ///< Source cells per restriction entry.
};

}
