#pragma once

/**
 * @file phoenix_project.hpp
 * @brief The `.phoenix` project container: save profiles, manifest, state and
 *        the reader/writer.
 */

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Save profiles. A higher profile is a strict superset of a lower one:
 * ```
 *   config-only  = config.runstring + manifest + provenance.json
 *   config+state = above + state.json + matrices/*.<ext>
 *   full         = above + timeline.json + layout.ini + panels.json + snapshots/*
 * ```
 * `<ext>` is the run's `--outputFileType` (`npy`/`ash`/`txt`), recorded in the
 * manifest as `matrix_format`.
 */
enum class PhoenixProfile { ConfigOnly, ConfigState, Full };

/**
 * @brief One matrix section, stored as `<dir>/<name>.<ext>` in the project's
 * `matrix_format`.
 *
 * Matrices are host fp64 (the file I/O source of truth), so complex -> NumPy
 * '<c16' interleaved, real -> '<f8'. `rows` = N_r (height), `cols` = N_c (width).
 */
struct PhoenixMatrix {
    std::string                name;              ///< Matrix name (file stem).
    std::size_t                rows = 0, cols = 0; ///< N_r (height) and N_c (width).
    bool                       is_complex = false; ///< True when the payload is complex.
    std::vector<Type::complex> complex_data;      ///< Payload when `is_complex`.
    std::vector<Type::real>    real_data;         ///< Payload when `!is_complex`.
};

/**
 * @brief Live simulation state: the clock + RNG counters that toRunstring()
 *        deliberately omits, so a resume is bit-reproducible (Philox).
 */
struct PhoenixState {
    bool          present = false;      ///< True when a state member was stored.
    double        t = 0.0, dt = 0.0;    ///< Simulation clock.
    std::uint64_t iteration = 0;        ///< Completed iterations.
    std::string   rng_engine;           ///< RNG engine in use at save time.
    std::uint32_t rng_seed = 0, rng_step = 0; ///< RNG stream position.
};

/**
 * @brief A snapshot captured inside a full project. Matrix payloads live as
 * `snapshots/<id>.json` + `snapshots/<id>_<name>.<ext>`.
 */
struct PhoenixSnapshot {
    std::string                          id, label;    ///< Identifier and display label.
    double                               time = 0.0;   ///< Simulation time captured.
    std::uint32_t                        N_c = 0, N_r = 0; ///< Grid dimensions.
    std::vector<PhoenixMatrix>           matrices;     ///< Captured matrices.
    std::string                          params_json; ///< SystemParameters subset (opaque).
    std::map<std::string, std::string>   envelopes;   ///< envelope key -> runstring.
};

/**
 * @brief The parsed manifest.json. `precision`/`N` are the values the file was saved
 * at, used by a load to detect a grid/precision migration.
 */
struct PhoenixManifest {
    int                       schema_version = 1; ///< Format version; newer files are refused.
    std::string               profile, created;   ///< Save profile and creation timestamp.
    std::string               version, git_commit, hostname, backend, device, precision; ///< Provenance metadata.
    std::vector<int>          N, subgrids;        ///< Grid size and subgrid layout.
    std::vector<double>       L;                  ///< System size.
    std::vector<std::string>  boundary;           ///< Boundary conditions.
    std::string               iterator, rng_engine; ///< Iterator and RNG engine.
    /**
     * @brief Execution strategy recorded with the save ("sequential" | "fused").
     * Absent in files saved before D1 → treated as "sequential".
     */
    std::string               execution_mode;
    std::uint32_t             rng_seed = 0, rng_step = 0; ///< RNG stream position.
    std::vector<std::string>  matrices, snapshots; ///< Member names present.
    /**
     * @brief Container the matrices are stored in ("npy" | "ash" | "txt").
     *
     * The run's `--outputFileType` at save time. Older (schema 1) projects have
     * no field and are `.npy`. Reader/writer extensions follow from it.
     */
    std::string               matrix_format = "npy";
    /// @brief Optional-member flags mirroring what save() actually wrote, so the
    /// manifest checklist never claims a member that is not in the archive.
    bool                      has_state = false, has_layout = false, has_timeline = false,
                              has_provenance = false, has_panels = false;
    std::string               saved_precision;    ///< Precision the file was saved at.
    std::vector<int>          saved_N;            ///< Grid the file was saved at.

    /**
     * @brief The declared system this project was saved with. The raw definition text
     * lives in the `system.definition` member; name/hash are in the manifest so
     * a load can resolve/validate without extracting the text.
     */
    std::string               system_name, system_hash;
    bool                      has_system_definition = false;
};

/** @brief Everything a save needs, gathered by the caller. */
struct PhoenixSaveData {
    PhoenixProfile profile = PhoenixProfile::ConfigState; ///< Save profile.

    std::string runstring; ///< config.runstring (the tested round-trip fixed point).

    /** @brief Provenance / manifest metadata. */
    std::string   version, git_commit, hostname, backend, device, precision;
    std::string   iterator, rng_engine;
    /** @brief Execution strategy ("sequential" | "fused"); provenance only, the runstring is authoritative. */
    std::string   execution_mode;
    std::uint32_t rng_seed = 0, rng_step = 0;
    std::vector<int> N, subgrids;
    std::vector<double> L;
    std::vector<std::string> boundary;

    /**
     * @brief Matrix container for the archive ("npy" | "ash" | "txt"), the run's
     * `--outputFileType`. Empty defaults to `npy` for a caller that does not care.
     */
    std::string matrix_format = "npy";

    /** @brief state.json (present only when resuming; already-in-progress runs only). */
    bool          has_state = false;
    double        t = 0.0, dt = 0.0;
    std::uint64_t iteration = 0;

    std::vector<PhoenixMatrix> matrices; ///< Matrices written under matrices/.

    /**
     * @brief Optional embedded members (full profile). A caller leaves these empty and
     * lets save() synthesise provenance (PHOENIX_VERSION/GIT_COMMIT) when absent.
     */
    std::string layout_ini, panels_json, timeline_json, provenance_json;
    std::vector<PhoenixSnapshot> snapshots;

    /**
     * @brief The whole system-definition text (the active system's raw source) embedded
     * for exact provenance/reproduction. Written for every profile;
     * `system_name` is the `--system` token, `system_hash` its FNV-1a digest.
     * Populated by buildProjectSaveData().
     */
    std::string system_name, system_definition, system_hash;
};

/** @brief Result of a load, useful to the CLI/GUI consumers. */
struct PhoenixLoadData {
    bool                        ok = false; ///< True when the load succeeded.
    std::string                 error;      ///< Error message when `!ok`.

    PhoenixManifest             manifest;        ///< Parsed manifest.json.
    std::string                 config_runstring; ///< Stored config.runstring.
    PhoenixState                state;           ///< Stored state.json.
    std::vector<PhoenixMatrix>  matrices;        ///< Loaded matrices.

    std::string                 layout_ini, panels_json, timeline_json, provenance_json; ///< Optional embedded members.
    std::vector<PhoenixSnapshot> snapshots;      ///< Stored snapshots.

    /** @brief The embedded system definition (raw text) + its name/hash. */
    std::string                 system_name, system_definition, system_hash;
};

/**
 * @brief The .phoenix reader/writer.
 *
 * Host-only and GUI-free: it must compile and link into a headless (non-SFML)
 * build, since the acceptance story ships a GUI-configured run to a cluster via
 * `--project import`.
 */
class PhoenixProject {
   public:
    /**
     * @brief Write `in` to `path` as a Zip container. Returns false + sets `err` on any
     * failure; the file is only left behind on success (best-effort).
     */
    static bool save( const std::string& path, const PhoenixSaveData& in, std::string& err );

    /**
     * @brief Open `path` and populate `out` with every member that is present. Never
     * partially applies: on any error `out.ok` stays false and `err` is set.
     */
    static bool load( const std::string& path, PhoenixLoadData& out, std::string& err );

    /**
     * @brief Lightweight: read only the config.runstring member, so the CLI can rebuild
     * parameter precedence from a project without pulling in the matrices.
     */
    static bool readConfigRunstring( const std::string& path, std::string& runstring, std::string& err );

    /**
     * @brief Lightweight: read and parse only manifest.json (no config/state/matrices).
     * Used by the GUI to show "what is in this project" before actually loading.
     */
    static bool readManifest( const std::string& path, PhoenixManifest& manifest, std::string& err );

    /**
     * @brief Lightweight: read only the embedded system definition (name + raw
     *        text), without pulling in matrices/state.
     *
     * Returns true with empty `text` when the file has none (a project saved
     * before system definitions were embedded); the caller then falls back to
     * resolving `--system` normally.
     */
    static bool readSystemDefinition( const std::string& path, std::string& name, std::string& text,
                                      std::string& err );

    /** @brief FNV-1a hex digest of a system-definition text, as recorded in the manifest. */
    static std::string hashSystem( const std::string& text );

    /**
     * @brief Convert-on-mismatch: if the loaded grid differs from `want_N`
     *        (`{N_c, N_r}`, as the manifest stores it), interpolate each matrix
     *        to the target grid.
     *
     * `want_precision` is informational (the host side is always fp64 and the
     * device element type is converted at upload, so no data repack is needed
     * here). Returns false + a clear message if any matrix has an unexpected
     * shape. Not bit-exact — physical-equivalence only.
     */
    static bool convertMatrices( PhoenixLoadData& out, const std::string& want_precision,
                                 const std::vector<int>& want_N, std::string& err );
};

} // namespace PHOENIX
