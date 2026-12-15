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
 * during setup they run eagerly. The same tables carry the change an FFT filter made on the base into every level
 * (snapshotBase(), propagateBaseChange()), between plans, and the state of a zone set that replaces another one is carried over (carryOver()).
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
struct MatrixContainer;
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
     * @brief Fills every refined level once, coarsest first: unused cells are zeroed, ring cells interpolated from the parent and the non-owner copies of core cells copied from the owner.
     * @note Eager and synchronous; call between plans. The owner core cells of every level and the base state are read as they are, so a caller that uploaded new cores gets consistent rings and overlap copies. The base is not changed.
     */
    void fillLevels();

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
     * @brief Fills the state of every refined level of a new zone set from the state of the zone set it replaces.
     * Per level, coarsest first: the core cells that were core cells of the same level before are copied from the previous atlas, the other core cells are
     * interpolated from the (already final) parent level of the new hierarchy (PatchHierarchy::coreTransfer()). Then every level is filled once (ring, overlap copies,
     * unused cells) and restricted into its parent, finest level first, so the base holds the restriction of the levels in the footprints as after a superstep.
     * @param[in] previous [const Zones::PatchHierarchy*] Hierarchy of the state in @p previous_levels, or null when the run had no zones (every level is interpolated from the base).
     * @param[in] previous_levels [const std::vector<std::unique_ptr<MatrixContainer>>&] Containers of the previous levels 1, 2, ...; only the state components named like the
     * ones of the new levels are read. Ignored when @p previous is null.
     * @note Eager and synchronous; call between plans, after the new level containers exist and Dispatcher::resetRefinedLevels() ran, so every state is in `current`.
     * The base state is only changed by the final restriction. The tables of one level are built, used and freed one level at a time.
     */
    void carryOver( const Zones::PatchHierarchy* previous, const std::vector<std::unique_ptr<MatrixContainer>>& previous_levels );

    /**
     * @brief Copies the base state of @p components into their step buffers, the "before" of an FFT filter.
     * @param[in] components [const std::vector<std::string>&] Names of the state components the filter changes.
     * @note Eager and synchronous; call between plans, when the step buffers of every level are free. A name without a refined counterpart is still copied.
     */
    void snapshotBase( const std::vector<std::string>& components );

    /**
     * @brief Adds the change an FFT filter made on the base to every refined level.
     * @param[in] components [const std::vector<std::string>&] Names of the filtered state components; the base `current` holds the filtered state and the base step buffer the
     * state of snapshotBase().
     * @note With `delta_0` the filtered minus the snapshot base, level `l >= 1` receives `delta_l = I(delta_{l-1})` on every core and ring cell (`I`: the interpolation of the
     * fill, `delta_l` kept in the step buffer of level `l`), then the non-owner copies of its cores are refreshed from their owners. The base is left as filtered, and the levels
     * are not restricted into it, so the footprints are consistent again at the end of the next superstep. Builds the correction tables on first use (they are the size of the
     * core interpolation tables, see PatchHierarchy::coreInterpolationBytes()). Eager and synchronous; call between plans.
     */
    void propagateBaseChange( const std::vector<std::string>& components );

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

    /**
     * @brief The tables that carry a base change into one refined level.
     */
    struct CorrectionTables {
        Table cells;  ///< Core and ring cells (owners only) interpolated from the parent: the fill's ring entries and the core interpolation entries joined.
        Table copies; ///< Non-owner copies of core cells, refreshed from the owners once the owners are corrected.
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
     * @brief Builds and uploads the correction tables of every level and the table of base cells the level 1 interpolation reads, unless they exist.
     */
    void ensureCorrectionTables();

    /**
     * @brief Launches one transfer of all state components.
     * @param[in] mode [TransferMode] Which transfer; a fill interpolates with kInterpolationTaps taps, a restriction with `restriction_taps_`, Add and Diff with one.
     * @param[in] table [Table&] The table to run; nothing is launched for an empty one.
     * @param[in,out] weights [TaggedDeviceBuffer&] Weights of the transfer (the interpolation or restriction set).
     * @param[in] components [const std::vector<ComponentPair>&] The state components to transfer; more than kMaxTransferComponents take several launches.
     * @param[in] src_level [int] Level of every source state.
     * @param[in] dst_level [int] Level of every destination state.
     * @param[in] label [const char*] Launch label.
     * @param[in] src_cells [size_t] Allocated cells (with halo) of every source state; 0 takes them from the geometry of @p src_level. A source that is not a level of the solver (the previous atlas of a zone change) passes its size.
     */
    void launch( TransferMode mode, Table& table, TaggedDeviceBuffer& weights, const std::vector<ComponentPair>& components, int src_level,
                 int dst_level, const char* label, std::size_t src_cells = 0 );

    Solver& solver_;                                          ///< Owning solver.
    std::shared_ptr<const Zones::PatchHierarchy> hierarchy_;  ///< Source of the tables.
    std::vector<LevelTables> levels_;                         ///< Tables of levels 1, 2, ... (index `level - 1`).
    TaggedDeviceBuffer interpolation_weights_;                ///< 4 weight sets of 16 taps in the run's real precision.
    TaggedDeviceBuffer restriction_weights_;                  ///< `taps^2` weights in the run's real precision.
    int restriction_taps_ = 0;                                ///< Source cells per restriction entry.
    std::vector<CorrectionTables> corrections_;               ///< Tables of levels 1, 2, ... for propagateBaseChange(); empty until first needed.
    Table base_cells_;                                        ///< Base cells the level 1 correction reads (every other base cell is irrelevant to the levels).
};

}
