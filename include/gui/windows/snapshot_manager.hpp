#pragma once

/**
 * @file snapshot_manager.hpp
 * @brief Runtime wavefunction/reservoir snapshots and the full-state restore path.
 */

#ifdef SFML_RENDER

#include <deque>
#include <future>
#include <map>
#include <mutex>
#include <string>
#include <vector>
#include "core/types.hpp"
#include "system/filehandler.hpp"
#include "system/system_parameters.hpp"
#include "system/zone_spec.hpp"
#include "misc/patch_io.hpp"

namespace PHOENIX {
class Solver;
struct PhoenixSnapshot;
}

namespace PHOENIX::Gui {

/**
 * @brief Where a snapshot's wavefunction/reservoir data is stored.
 */
enum class SnapshotStorage {
    RAM,  ///< host vectors in memory (fast restore)
    Disk, ///< files under <outputPath>/snapshots/ (async save)
    Both, ///< RAM copy + async disk write
};

/**
 * @brief Wavefunction/reservoir snapshots taken at runtime, restorable from the
 * Control window (or the S key).
 *
 * Captures the FULL simulation state so a restore can reconstruct envelopes,
 * parameters and matrices as they were. Matrix data is ALWAYS kept host-side.
 */
class SnapshotManager {
   public:
    /**
     * @brief One captured full simulation state.
     */
    struct Snapshot {
        std::string label;                        ///< user-facing label
        double      time = 0.0;                   ///< simulation time at capture
        SnapshotStorage storage = SnapshotStorage::RAM; ///< where the data lives

        Type::uint32 N_c = 0, N_r = 0; ///< Grid the snapshot was taken on. @note A snapshot outlives its run (the GUI can relaunch with a different --N), so the host vectors below are only meaningful against a grid of exactly this shape: a restore into a differently sized grid is refused, not resized.

        std::map<std::string, Type::host_vector<Type::complex>> states; ///< RAM-backed state data, keyed by declared state-component name (empty for pure disk snapshots). Arbitrary component count.

        std::map<std::string, std::string> state_paths; ///< Disk file paths, keyed by declared state-component name.

        std::vector<Zones::Zone> zones; ///< Refinement zones of the run at capture, restored with the snapshot (empty for a run without zones).

        std::map<std::string, Output::PatchSet> levels; ///< RAM-backed owner cores of the refined levels, keyed by declared state-component name (empty without zones and for pure disk snapshots). @note The base matrices above hold the restricted composite; these hold what the levels themselves held, so a restore continues exactly.

        std::map<std::string, std::string> level_paths; ///< Disk patch files (`.patches.npz`) of the level cores, keyed by declared state-component name.

        /**
         * @brief Returns the state vector of one declared component.
         * @param[in] name [const std::string&] Declared state-component name.
         * @return [const Type::host_vector<Type::complex>*] the state vector for `name`, or nullptr when absent.
         */
        const Type::host_vector<Type::complex>* state( const std::string& name ) const {
            const auto it = states.find( name );
            return it == states.end() || it->second.empty() ? nullptr : &it->second;
        }

        std::map<std::string, std::string> envelopes; ///< Full-state capture: envelope runstrings (keyed by CLI key: "pulse", "pump", ...) and the kernel parameters at capture time. @note Restoring rebuilds envelopes and matrices so the pulse/pump/potential layout matches the snapshot, not just the wavefunction.
        SystemParameters::KernelParameters params; ///< kernel parameters at capture time

        std::map<std::string, ParamValue> system_values; ///< Declared (non-derived) system parameters at capture, by declaration name.
    };

    std::vector<Snapshot> snapshots; ///< all captured snapshots
    int                   selected = -1; ///< index of the selected snapshot, or -1

    int max_snapshots = 8; ///< Host-RAM storage cap: taking a snapshot beyond this drops the oldest (auto-trim) and notifies. Clamped to >= 1 at the take() site.

    SnapshotStorage storage_mode = SnapshotStorage::RAM; ///< Storage mode for NEW snapshots (set from the Control window dropdown).

    /**
     * @brief Whether a valid snapshot is selected.
     * @return [bool] True when the selected index addresses a stored snapshot.
     */
    [[nodiscard]] bool hasSelection() const { return selected >= 0 && selected < (int)snapshots.size(); }

    /**
     * @brief Total host RAM held by every snapshot's state vectors and level cores, in bytes.
     * @return [std::size_t] Total size in bytes.
     */
    [[nodiscard]] std::size_t storedBytes() const;

    /**
     * @brief Copies the current solver state into a new snapshot without storing it.
     * Host-side capture of one entry per active state component plus the envelope runstrings, the kernel
     * parameters, the declared system parameters, and for a run with refinement zones the zone list and
     * the owner cores of every refined level (Solver::captureLevelCores()). Touches no manager state, so the solver thread can
     * call it on a `snapshot` channel tick and hand the result over through enqueue().
     * @param[in,out] solver [Solver&] Solver whose state is copied; its thread must be the caller or parked.
     * @param[in] storage [SnapshotStorage] Storage mode recorded in the snapshot and honoured by add().
     * @return [Snapshot] The captured snapshot, labelled by its simulation time.
     */
    static Snapshot capture( Solver& solver, SnapshotStorage storage );

    /**
     * @brief Stores a captured snapshot, selects it and applies the storage mode and the RAM cap.
     * A second snapshot at the same simulated time would collide on both the label and the disk file
     * stem, so an ordinal is appended. The grid geometry stamped by capture() lets restoreSelected()
     * refuse a snapshot taken on another grid, which is reachable when the GUI stops and relaunches
     * with a different --N. Disk-only mode keeps the files and drops the RAM vectors, and the
     * configurable cap trims the oldest entries, never the one just added.
     * @param[in] s [Snapshot] Snapshot to store; taken by value.
     * @param[in] sys [const SystemParameters&] Parameters supplying the output path and grid geometry of the disk files.
     * @note GUI thread only.
     */
    void add( Snapshot s, const SystemParameters& sys );

    /**
     * @brief Takes a snapshot of the current solver state: add( capture() ). Must be called parked.
     * @param[in,out] solver [Solver&] Solver whose state is copied.
     */
    void take( Solver& solver );

    /**
     * @brief Queues a snapshot captured on the solver thread; thread-safe.
     * @param[in] s [Snapshot] Snapshot from capture(); stored by the next drainIncoming().
     */
    void enqueue( Snapshot s );

    /**
     * @brief Stores every queued snapshot through add().
     * @param[in] sys [const SystemParameters&] Parameters of the current session.
     * @note GUI thread only; call once per frame.
     */
    void drainIncoming( const SystemParameters& sys );

    /**
     * @brief Remove the selected snapshot. Must be called with the solver parked.
     * @param[in,out] solver [Solver&] Solver the snapshot state belongs to.
     */
    void removeSelected( Solver& solver );
    /**
     * @brief Puts the selected snapshot back into the live solver.
     * Restoration is ordered: parameters, then envelope definitions and matrices,
     * then the guard reconcile, and only then the state — so a component the
     * reconcile has just materialized is filled from the snapshot instead of being
     * left at its default. Unlike "Reset to Initial", the snapshot's own captured
     * values are applied, but the solver-derived halo and subgrid geometry is kept:
     * reverting it would make every kernel read garbage. Envelope matrices are
     * rebuilt into existing storage, because initializeMatricesFromSystem() would
     * invalidate the GUI's raw DeviceMatrix pointers and free memory the recorded
     * plan references. The state goes into both the current and the step buffer, so
     * neither keeps stale propagated data. When the snapshot's zone list differs from the run's, the
     * zones are changed first (Solver::setZones(), while the base still holds the state the old levels
     * belong to), and after the base state the level cores of the snapshot are written into the refined
     * levels (Solver::applyLevelCores(); rings and overlap copies are rebuilt by a fill). A snapshot
     * without level cores (taken before they were stored) re-interpolates the levels from the restored
     * base (Solver::reinterpolateLevels()). A refused zone change or cores are reported and the restore stops.
     * @param[in,out] solver [Solver&] Solver the snapshot is written into.
     * @param[in] reset_flags [int] SystemParameters::ResetFlag bitmask controlling whether a
     * restore also rebuilds parameters (ResetParams) and envelopes (ResetEnvelopes).
     * Must be called with the solver parked.
     */
    void restoreSelected( Solver& solver, int reset_flags );

    /**
     * @brief Resets the run to its initial state, touching only the parts in the mask.
     * Per flag: ResetMatrices restores the wavefunction and reservoir (current and
     * buffers) from the initial_state_* / initial_reservoir_* sources and zeros the
     * RK / FFT scratch, leaving pump/pulse/potential/fft_mask untouched; ResetParams
     * restores the kernel parameters from the startup snapshot; ResetEnvelopes
     * rebuilds the envelope matrices and the initial-state host buffers from the
     * startup definitions; any flag resets t to 0 and flags the plan for re-record.
     *
     * Definitions are restored before the matrices they feed. The scratch buffers
     * are zeroed first because after an inf/NaN blow-up stale values there re-infect
     * the first step, while the envelope fields are step inputs and must not be
     * zeroed. The state goes into both the current and the buffer matrix, so
     * neither keeps stale propagated data.
     * @param[in,out] solver [Solver&] Solver being reset.
     * @param[in] reset_flags [int] SystemParameters::ResetFlag bitmask selecting what reverts.
     * @p reset_flags (see SystemParameters::ResetFlag).
     *
     * - ResetMatrices  restores wavefunction/reservoir (current + buffers) from the
     *   initial_state_* / initial_reservoir_* sources and zeros the RK / FFT scratch;
     *   pump/pulse/potential/fft_mask are left untouched.
     * - ResetParams    restores kernel_parameters from the startup snapshot.
     * - ResetEnvelopes rebuilds pump/pulse/potential/fft_mask matrices (and refreshes
     *   the initial-state host buffers) from the startup definitions.
     * - Any flag resets t to 0 and flags the plan for re-record.
     *
     * With ResetMatrices a run with refinement zones also returns to the zone list of its start
     * (Solver::initialZones()) and its refined levels to what the initialization produced
     * (Solver::restoreInitialLevels()).
     * @warning Must be called with the solver parked; this touches device state and
     * must not race the solver thread.
     */
    void restoreInitial( Solver& solver, int reset_flags );

    /**
     * @brief For a disk-backed snapshot: load its host vectors from disk into the
     * snapshot's RAM fields. No-op for RAM snapshots.
     * The header's declared grid is checked per dimension before loading:
     * loadMatrixFromFile writes up to 2*N elements, and a 128x256 file has as many
     * elements as a 256x128 grid but a different row layout, so a mismatch is
     * skipped rather than corrupting the live state. The level cores are read from their
     * patch files; whether they belong to the run's zones is checked when they are applied.
     * @param[in,out] solver [Solver&] Solver whose grid the vectors must match.
     * @param[in,out] s [Snapshot&] Disk-backed snapshot to load; its host vectors and level cores are filled.
     */
    void loadToRam( Solver& solver, Snapshot& s );

    /**
     * @brief Build a Snapshot holding a consistent HOST copy of the live solver state
     * (wavefunctions/reservoir only), without adding it to the list.
     * @param[in,out] solver [Solver&] Solver whose state is downloaded.
     * @return [Snapshot] Snapshot holding the host copy.
     * @note A read-only probe for the comparison tool. Must be called with the solver
     * parked; it touches device state and must not race the solver thread.
     */
    Snapshot captureLive( Solver& solver );

   private:
    std::mutex            incoming_mutex_; ///< Guards incoming_.
    std::vector<Snapshot> incoming_;       ///< Snapshots captured on the solver thread, waiting for the GUI thread.
    std::deque<std::future<void>> pending_writes_; ///< Disk writes in flight. Each is a joinable async task; destroying the manager waits for all of them.

    /**
     * @brief Writes every non-empty state component and level-core set to its own file on a background task.
     * The vectors are copied before the task starts, so the GUI thread never blocks on disk I/O.
     * The level cores of component `c` go to `snap_<label>_<c>.patches.npz`.
     * The task is owned by the manager and joined by finishWrites() and on destruction.
     * @param[in] dir [const std::string&] Output directory.
     * @param[in] label [const std::string&] Snapshot label used for the file stems.
     * @param[in] data [std::map<std::string, Type::host_vector<Type::complex>>] State components keyed by name, taken by value so the task owns its copy.
     * @param[in] levels [std::map<std::string, Output::PatchSet>] Level cores keyed by component name, taken by value so the task owns its copy.
     * @param[in] N_c [Type::uint32] Grid width in cells.
     * @param[in] N_r [Type::uint32] Grid height in cells.
     * @param[in] header [const FileHandler::Header&] Geometry and time written to each file header.
     * @return [std::map<std::string, std::string>] File path per non-empty component, keyed like `data`.
     */
    std::map<std::string, std::string> saveAsync( const std::string& dir, const std::string& label,
                                                  std::map<std::string, Type::host_vector<Type::complex>> data,
                                                  std::map<std::string, Output::PatchSet> levels,
                                                  Type::uint32 N_c, Type::uint32 N_r,
                                                  const FileHandler::Header& header );

    /**
     * @brief Waits for every pending disk write to complete.
     */
    void finishWrites();
};

/**
 * @brief Convert a live snapshot to the project's `.phoenix` representation.
 *
 * The two differ only in how matrices are carried: Snapshots split per-part host
 * vectors, PhoenixSnapshot carries a generic PhoenixMatrix list. KernelParameters
 * travels as opaque params_json, serialised through ParameterRegistry so the two can
 * never drift.
 * @param[in] s [const SnapshotManager::Snapshot&] Live snapshot to convert.
 * @return [PhoenixSnapshot] The project representation.
 */
PhoenixSnapshot toPhoenixSnapshot( const SnapshotManager::Snapshot& s );
/**
 * @brief Convert a `.phoenix` snapshot back to a live snapshot.
 * @param[in] s [const PhoenixSnapshot&] Project snapshot to convert.
 * @return [SnapshotManager::Snapshot] The live snapshot.
 * @see toPhoenixSnapshot for the representation difference.
 */
SnapshotManager::Snapshot fromPhoenixSnapshot( const PhoenixSnapshot& s );

}

#endif
