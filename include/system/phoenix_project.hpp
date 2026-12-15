#pragma once

/**
 * @file phoenix_project.hpp
 * @brief The `.phoenix` project container: save profiles, manifest, state and the
 *        reader/writer.
 */

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "misc/patch_io.hpp"

namespace PHOENIX {

/**
 * @brief Save profiles; a higher profile is a strict superset of a lower one.
 * @note `ConfigOnly` carries the runstring, manifest and provenance; `ConfigState` adds
 * state.json, the matrices and the refined-level cores of a run with zones; `Full` adds timeline, layout, panels and snapshots.
 */
enum class PhoenixProfile { ConfigOnly, ConfigState, Full };

/**
 * @brief One matrix section, stored as `<dir>/<name>.<ext>` in the project's
 * `matrix_format`.
 * @note Matrices are host fp64, so complex maps to NumPy '<c16' interleaved and real to
 * '<f8'. `rows` is N_r (height), `cols` is N_c (width).
 */
struct PhoenixMatrix {
    std::string                name;              ///< Matrix name (file stem).
    std::size_t                rows = 0, cols = 0; ///< N_r (height) and N_c (width).
    bool                       is_complex = false; ///< True when the payload is complex.
    std::vector<Type::complex> complex_data;      ///< Payload when `is_complex`.
    std::vector<Type::real>    real_data;         ///< Payload when `!is_complex`.
};

/**
 * @brief The refined-level cores of one state matrix (the patch format of `<matrix>.patches.npz`).
 * @note Written next to `matrices/` as `patches/<name>.patches.npz`; the zone list the cores belong to is the `--zone` clause of the project's runstring.
 */
struct PhoenixPatches {
    std::string      name; ///< State-matrix name (file stem).
    Output::PatchSet set;  ///< Owner cores of every zone of every refined level.
};

/**
 * @brief Live simulation state: the clock and RNG counters that toRunstring() deliberately
 * omits, so a resume is bit-reproducible.
 */
struct PhoenixState {
    bool          present = false;      ///< True when a state member was stored.
    double        t = 0.0, dt = 0.0;    ///< Simulation clock.
    std::uint64_t iteration = 0;        ///< Completed iterations.
    std::string   rng_engine;           ///< RNG engine in use at save time.
    std::uint32_t rng_seed = 0, rng_step = 0; ///< RNG stream position.
};

/**
 * @brief A snapshot captured inside a full project; payloads live as `snapshots/<id>.json`
 * plus `snapshots/<id>_<name>.<ext>`.
 */
struct PhoenixSnapshot {
    std::string                          id, label;    ///< Identifier and display label.
    double                               time = 0.0;   ///< Simulation time captured.
    std::uint32_t                        N_c = 0, N_r = 0; ///< Grid dimensions.
    std::vector<PhoenixMatrix>           matrices;     ///< Captured matrices.
    std::string                          zones;        ///< Zone lines of the run at capture (Zones::formatZoneLines()); empty without zones.
    std::vector<PhoenixPatches>          patches;      ///< Refined-level cores at capture, one per state matrix; empty without zones.
    std::string                          params_json; ///< SystemParameters subset (opaque).
    std::map<std::string, std::string>   envelopes;   ///< envelope key -> runstring.
};

/**
 * @brief The parsed manifest.json.
 * @note `precision` and `N` are the values the file was saved at, used by a load to detect a
 * grid or precision migration.
 */
struct PhoenixManifest {
    int                       schema_version = 1; ///< Format version; newer files are refused.
    std::string               profile, created;   ///< Save profile and creation timestamp.
    std::string               version, git_commit, hostname, backend, device, precision; ///< Provenance metadata.
    std::vector<int>          N, subgrids;        ///< Grid size and subgrid layout.
    std::vector<double>       L;                  ///< System size.
    std::vector<std::string>  boundary;           ///< Boundary conditions.
    std::string               iterator, rng_engine; ///< Iterator and RNG engine.
    std::string               execution_mode; ///< Execution strategy recorded with the save ("sequential" | "fused"). @note Absent in older files, which are treated as "sequential".
    std::uint32_t             rng_seed = 0, rng_step = 0; ///< RNG stream position.
    std::vector<std::string>  matrices, snapshots; ///< Member names present.
    std::vector<std::string>  patches;            ///< State matrices whose refined-level cores are stored under `patches/`. @note Absent in files of runs without zones and in older files.
    std::string               matrix_format = "npy"; ///< Container the matrices are stored in ("npy" | "ash" | "txt"). @note Older projects have no field and are `.npy`; reader/writer extensions follow from it.
    bool                      has_state = false, has_layout = false, has_timeline = false,
                              has_provenance = false, has_panels = false; ///< Optional-member flags mirroring what save() actually wrote, so the manifest checklist never claims a member that is not in the archive.
    std::string               saved_precision;    ///< Precision the file was saved at.
    std::vector<int>          saved_N;            ///< Grid the file was saved at.

    std::string               system_name, system_hash; ///< The declared system this project was saved with. @note The raw text lives in the `system.definition` member; name and hash are in the manifest so a load can resolve it without extracting the text.
    bool                      has_system_definition = false; ///< True when the archive embeds a system definition member.
};

/**
 * @brief Everything a save needs, gathered by the caller.
 */
struct PhoenixSaveData {
    PhoenixProfile profile = PhoenixProfile::ConfigState; ///< Save profile.

    std::string runstring; ///< config.runstring (the tested round-trip fixed point).

    std::string   version, git_commit, hostname, backend, device, precision; ///< Provenance / manifest metadata.
    std::string   iterator, rng_engine; ///< Iterator name and RNG engine name in use.
    std::string   execution_mode; ///< Execution strategy ("sequential" | "fused"); provenance only, the runstring is authoritative.
    std::uint32_t rng_seed = 0, rng_step = 0; ///< RNG seed and the RNG step position.
    std::vector<int> N, subgrids; ///< Grid size per axis and subgrid split per axis.
    std::vector<double> L; ///< Physical system size per axis.
    std::vector<std::string> boundary; ///< Boundary specification per axis, as accepted by `--boundary`.

    std::string matrix_format = "npy"; ///< Matrix container for the archive ("npy" | "ash" | "txt"); empty defaults to `npy` for a caller that does not care.

    bool          has_state = false; ///< state.json (present only when resuming; already-in-progress runs only).
    double        t = 0.0, dt = 0.0; ///< Simulation time and current timestep at save.
    std::uint64_t iteration = 0; ///< Iteration count at save.

    std::vector<PhoenixMatrix> matrices; ///< Matrices written under matrices/.
    std::vector<PhoenixPatches> patches; ///< Refined-level cores written under patches/, one per state matrix; empty for a run without zones.

    std::string layout_ini, panels_json, timeline_json, provenance_json; ///< Optional embedded members for the full profile. @note A caller leaves these empty and lets save() synthesise provenance when absent.
    std::vector<PhoenixSnapshot> snapshots; ///< Snapshots embedded in the archive.

    std::string system_name, system_definition, system_hash; ///< The whole system-definition text embedded for exact reproduction, written for every profile. @note `system_name` is the `--system` token and `system_hash` its FNV-1a digest; populated by buildProjectSaveData().
};

/**
 * @brief Result of a load, useful to the CLI/GUI consumers.
 */
struct PhoenixLoadData {
    bool                        ok = false; ///< True when the load succeeded.
    std::string                 error;      ///< Error message when `!ok`.

    PhoenixManifest             manifest;        ///< Parsed manifest.json.
    std::string                 config_runstring; ///< Stored config.runstring.
    PhoenixState                state;           ///< Stored state.json.
    std::vector<PhoenixMatrix>  matrices;        ///< Loaded matrices.
    std::vector<PhoenixPatches> patches;         ///< Loaded refined-level cores; empty when the file has none.

    std::string                 layout_ini, panels_json, timeline_json, provenance_json; ///< Optional embedded members.
    std::vector<PhoenixSnapshot> snapshots;      ///< Stored snapshots.

    std::string                 system_name, system_definition, system_hash; ///< The embedded system definition (raw text) + its name/hash.
};

/**
 * @brief The .phoenix reader/writer.
 * @note GUI-free: it must compile and link into a headless build, since a GUI-configured run
 * is shipped to a cluster via `--project import`.
 */
class PhoenixProject {
   public:
    /**
     * @brief Writes the members selected by the profile into a zip archive.
     * @param[in] path [const std::string&] Destination archive path.
     * @param[in] in [const PhoenixSaveData&] Data to write; the profile selects which members are included.
     * @param[in,out] err [std::string&] Receives the failure message.
     * @return [bool] false with @p err set on any failure; the file is only left behind on success.
     */
    static bool save( const std::string& path, const PhoenixSaveData& in, std::string& err );

    /**
     * @brief Open @p path and populate @p out with every member that is present.
     * @param[in] path [const std::string&] Archive path to read.
     * @param[in,out] out [PhoenixLoadData&] Receives the loaded members.
     * @param[in,out] err [std::string&] Receives the failure message.
     * @return [bool] true when the archive was read; @p out.ok is then set.
     * @note Never partially applies: on any error `out.ok` stays false and @p err is set.
     */
    static bool load( const std::string& path, PhoenixLoadData& out, std::string& err );

    /**
     * @brief Read only the config.runstring member, so the CLI can rebuild parameter
     * precedence without pulling in the matrices.
     * @param[in] path [const std::string&] Archive path to read.
     * @param[in,out] runstring [std::string&] Receives the stored runstring.
     * @param[in,out] err [std::string&] Receives the failure message.
     * @return [bool] true when the runstring member was read.
     */
    static bool readConfigRunstring( const std::string& path, std::string& runstring, std::string& err );

    /**
     * @brief Read and parse only manifest.json, so a caller can describe a project before
     * loading it.
     * @param[in] path [const std::string&] Archive path to read.
     * @param[in,out] manifest [PhoenixManifest&] Receives the parsed manifest.
     * @param[in,out] err [std::string&] Receives the failure message.
     * @return [bool] true when the manifest was read and parsed.
     */
    static bool readManifest( const std::string& path, PhoenixManifest& manifest, std::string& err );

    /**
     * @brief Read only the embedded system definition, without pulling in matrices or state.
     * A malformed manifest is not an error here: load() reports it, and the caller
     * falls back to resolving `--system` by name or file.
     * @param[in] path [const std::string&] Archive path to read.
     * @param[in,out] name [std::string&] Receives the declared system name.
     * @param[in,out] text [std::string&] Receives the embedded system definition text.
     * @param[in,out] err [std::string&] Receives the failure message.
     * @return [bool] true with an empty @p text when the file has none, so the caller can fall back
     * to resolving `--system` normally.
     */
    static bool readSystemDefinition( const std::string& path, std::string& name, std::string& text,
                                      std::string& err );

    /**
     * @brief FNV-1a hex digest of a system-definition text, as recorded in the manifest.
     * @param[in] text [const std::string&] System-definition text to hash.
     * @return [std::string] Lowercase hexadecimal FNV-1a digest.
     */
    static std::string hashSystem( const std::string& text );

    /**
     * @brief Convert-on-mismatch: interpolate every matrix to @p want_N when the loaded grid
     * differs.
     * This is convert-on-mismatch only: the host side is always fp64, so a precision
     * change needs no data repack, and the resize is physical-equivalence, not
     * bit-exact.
     * @param[in,out] out [PhoenixLoadData&] Loaded project whose matrices are converted in place.
     * @param[in] want_precision [const std::string&] Informational only: the host side is always fp64 and the device
     * type is converted at upload, so no data repack is needed.
     * @param[in] want_N [const std::vector<int>&] Grid size per axis the matrices are interpolated to.
     * @param[in,out] err [std::string&] Receives the failure message.
     * @return [bool] false with a message when any matrix has an unexpected shape.
     * @note Not bit-exact; physical equivalence only.
     */
    static bool convertMatrices( PhoenixLoadData& out, const std::string& want_precision,
                                 const std::vector<int>& want_N, std::string& err );
};

}

