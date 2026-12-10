#pragma once

/**
 * @file level_transfer.hpp
 * @brief Device side of the refinement zones: the transfer tables of the host zone model, uploaded once, and the
 * launches that fill a level from its parent and restrict it back.
 *
 * The tables are those of Zones::PatchHierarchy (flat indices with the halos of the run's matrices). Every state
 * component of a level is transferred with the same tables by the `level_transfer` kernel: one launch per transfer
 * (the fill of a level, the restriction into its parent), carrying up to kMaxTransferComponents components. The launches
 * go through Dispatcher::launchInPlan(), so inside Solver::recordSuperstep() they are part of the recorded plan and
 * during setup they run eagerly.
 */

#include <cstddef>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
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
     * @param[in] skip_components [const std::set<std::string>&] State components left out of the fill (initialization only).
     * @note Launches every other state component. Lands in the recording plan while one records, runs eagerly otherwise. The states are
     * read from and written to the buffer that holds the newest state at this point of the plan (Dispatcher::newestStateInBuffer()),
     * because the refined levels ping-pong between their two buffers.
     */
    void fill( int level, const std::set<std::string>& skip_components = {} );

    /**
     * @brief Restricts level @p level into every atlas copy of the covered cells of level `level - 1`.
     * @param[in] level [int] Refined level `>= 1`.
     * @note Launches every state component and picks the newest-state buffers, like fill().
     */
    void restrictToParent( int level );

    /**
     * @brief Initializes every refined level from the base state: the core cells of each level are interpolated from the
     * parent, coarsest level first, then every level is filled once.
     * @param[in] skip_components [const std::set<std::string>&] State components whose atlases already hold their initial state
     * (evaluated on the level's own cells); they are neither core-interpolated nor filled.
     * @note Eager. Builds the large core-interpolation table of one level at a time and frees it afterwards. The base state is
     * left as it is, so the composite is not restricted into it.
     */
    void initializeFromParent( const std::set<std::string>& skip_components = {} );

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
        TaggedDeviceBuffer src;  ///< Source flat indices (`taps` per entry), empty when no entry reads a source.
        TaggedDeviceBuffer type; ///< Weight-set index per interpolated entry.
        std::size_t count = 0;   ///< Entries.
        std::size_t zeros = 0;   ///< Fill table: leading entries that are zeroed.
        std::size_t interps = 0; ///< Fill table: entries after the zeroed ones that are interpolated; the remaining entries are copies.
    };

    /**
     * @brief The two tables of one refined level.
     */
    struct LevelTables {
        Table fill;        ///< Cells outside every block (zero), ring cells (interpolate) and non-owner copies of core cells (copy).
        Table restriction; ///< Parent cells covered by the level.
    };

    /**
     * @brief A source and a destination state component of one transfer.
     */
    struct ComponentPair {
        DeviceMatrix<Type::complex>* src; ///< Source state (the parent for a fill, the child for a restriction); a fill's copy entries read the destination itself.
        DeviceMatrix<Type::complex>* dst; ///< Destination state.
    };

    static constexpr std::size_t kMaxTransferComponents = 4; ///< Component pairs one `level_transfer` launch carries; more components take several launches.
    static constexpr int kInterpolationTaps = 16;            ///< Source cells per interpolated entry.

    /**
     * @brief Uploads a fill table: the zero, interpolate and copy entries joined in this order.
     * @param[out] table [Table&] Receives the device buffers and the entry counts.
     * @param[in] zero_dst [const std::vector<int32_t>&] Cells to zero.
     * @param[in] interp_dst [const std::vector<int32_t>&] Cells to interpolate.
     * @param[in] interp_src [const std::vector<int32_t>&] 16 parent indices per interpolated cell.
     * @param[in] interp_type [const std::vector<uint8_t>&] Weight-set index per interpolated cell.
     * @param[in] copy_dst [const std::vector<int32_t>&] Cells to copy.
     * @param[in] copy_src [const std::vector<int32_t>&] Owner cell per copied cell.
     * @param[in] name [const std::string&] Buffer name prefix.
     */
    void uploadFill( Table& table, const std::vector<int32_t>& zero_dst, const std::vector<int32_t>& interp_dst,
                     const std::vector<int32_t>& interp_src, const std::vector<uint8_t>& interp_type, const std::vector<int32_t>& copy_dst,
                     const std::vector<int32_t>& copy_src, const std::string& name );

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
     * @brief Launches one transfer of all state components.
     * @param[in] mode [TransferMode] Which transfer; a fill interpolates with kInterpolationTaps taps, a restriction with `restriction_taps_`.
     * @param[in] table [Table&] The table to run; nothing is launched for an empty one.
     * @param[in,out] weights [TaggedDeviceBuffer&] Weights of the transfer (the interpolation or restriction set).
     * @param[in] components [const std::vector<ComponentPair>&] The state components to transfer; more than kMaxTransferComponents take several launches.
     * @param[in] src_level [int] Level of every source state.
     * @param[in] dst_level [int] Level of every destination state.
     * @param[in] label [const char*] Launch label.
     */
    void launch( TransferMode mode, Table& table, TaggedDeviceBuffer& weights, const std::vector<ComponentPair>& components, int src_level,
                 int dst_level, const char* label );

    Solver& solver_;                                          ///< Owning solver.
    std::shared_ptr<const Zones::PatchHierarchy> hierarchy_;  ///< Source of the tables.
    std::vector<LevelTables> levels_;                         ///< Tables of levels 1, 2, ... (index `level - 1`).
    TaggedDeviceBuffer interpolation_weights_;                ///< 4 weight sets of 16 taps in the run's real precision.
    TaggedDeviceBuffer restriction_weights_;                  ///< `taps^2` weights in the run's real precision.
    int restriction_taps_ = 0;                                ///< Source cells per restriction entry.
};

}
