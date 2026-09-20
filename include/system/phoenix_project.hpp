#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/types.hpp"

namespace PHOENIX {

class SystemParameters;

// Save profiles (D-A2-4). A higher profile is a strict superset of a lower one:
//   config-only    = config.runstring + manifest + provenance.json
//   config+state   = above + state.json + matrices/*.npy
//   full           = above + timeline.json + layout.ini + panels.json + snapshots/*
enum class PhoenixProfile { ConfigOnly, ConfigState, Full };

// One matrix section, stored as <dir>/<name>.npy. Matrices are host fp64 (the
// file I/O source of truth), so complex -> NumPy '<c16' interleaved, real ->
// '<f8'. rows = N_r (height), cols = N_c (width).
struct PhoenixMatrix {
    std::string                name;
    std::size_t                rows = 0, cols = 0;
    bool                       is_complex = false;
    std::vector<Type::complex> complex_data;
    std::vector<Type::real>    real_data;
};

// Live simulation state (D-A2-3): the clock + RNG counters that toRunstring()
// deliberately omits, so a resume is bit-reproducible (Philox).
struct PhoenixState {
    bool          present = false;
    double        t = 0.0, dt = 0.0;
    std::uint64_t iteration = 0;
    std::string   rng_engine;
    std::uint32_t rng_seed = 0, rng_step = 0;
};

// A snapshot captured inside a full project. Matrix payloads live as
// snapshots/<id>.json + snapshots/<id>_<name>.npy.
struct PhoenixSnapshot {
    std::string                          id, label;
    double                               time = 0.0;
    std::uint32_t                        N_c = 0, N_r = 0;
    std::vector<PhoenixMatrix>           matrices;
    std::string                          params_json; // SystemParameters subset (opaque)
    std::map<std::string, std::string>   envelopes;   // envelope key -> runstring
};

// The parsed manifest.json. precision/N are the values the file was saved at
// (used by a load to detect a grid/precision migration, D-A2-5).
struct PhoenixManifest {
    int                       schema_version = 1;
    std::string               profile, created;
    std::string               version, git_commit, hostname, backend, device, precision;
    std::vector<int>          N, subgrids;
    std::vector<double>       L;
    std::vector<std::string>  boundary;
    std::string               iterator, rng_engine;
    std::uint32_t             rng_seed = 0, rng_step = 0;
    std::vector<std::string>  matrices, snapshots;
    bool                      has_layout = false, has_timeline = false, has_provenance = false;
    std::string               saved_precision;
    std::vector<int>          saved_N;

    // C1 subplan 14: the declared system this project was saved with. The raw
    // definition text lives in the `system.definition` member; name/hash are in
    // the manifest so a load can resolve/validate without extracting the text.
    std::string               system_name, system_hash;
    bool                      has_system_definition = false;
};

// Everything a save needs, gathered by the caller (subplans 02/03).
struct PhoenixSaveData {
    PhoenixProfile profile = PhoenixProfile::ConfigState;

    // config.runstring (the tested round-trip fixed point).
    std::string runstring;

    // provenance / manifest metadata.
    std::string   version, git_commit, hostname, backend, device, precision;
    std::string   iterator, rng_engine;
    std::uint32_t rng_seed = 0, rng_step = 0;
    std::vector<int> N, subgrids;
    std::vector<double> L;
    std::vector<std::string> boundary;

    // state.json (present only when resuming; already-in-progress runs only).
    bool          has_state = false;
    double        t = 0.0, dt = 0.0;
    std::uint64_t iteration = 0;

    // matrices/.
    std::vector<PhoenixMatrix> matrices;

    // optional embedded members (full profile). A caller leaves these empty and
    // lets save() synthesise provenance (PHOENIX_VERSION/GIT_COMMIT) when absent.
    std::string layout_ini, panels_json, timeline_json, provenance_json;
    std::vector<PhoenixSnapshot> snapshots;

    // C1 subplan 14: the whole system-definition text (the active system's raw
    // source) embedded for exact provenance/reproduction. Written for every
    // profile; `system_name` is the `--system` token, `system_hash` its FNV-1a
    // digest. Populated by buildProjectSaveData().
    std::string system_name, system_definition, system_hash;
};

// Result of a load, useful to the CLI/GUI consumers (subplans 02/03).
struct PhoenixLoadData {
    bool                        ok = false;
    std::string                 error;

    PhoenixManifest             manifest;
    std::string                 config_runstring;
    PhoenixState                state;
    std::vector<PhoenixMatrix>  matrices;

    std::string                 layout_ini, panels_json, timeline_json, provenance_json;
    std::vector<PhoenixSnapshot> snapshots;

    // C1 subplan 14: the embedded system definition (raw text) + its name/hash.
    std::string                 system_name, system_definition, system_hash;
};

    // The .phoenix reader/writer (A2). Host-only and GUI-free: it must compile and
    // link into a headless (non-SFML) build, since the acceptance story ships a
    // GUI-configured run to a cluster via --project import.
class PhoenixProject {
   public:
    // Write `in` to `path` as a Zip container. Returns false + sets `err` on any
    // failure; the file is only left behind on success (best-effort).
    static bool save( const std::string& path, const PhoenixSaveData& in, std::string& err );

    // Open `path` and populate `out` with every member that is present. Never
    // partially applies: on any error `out.ok` stays false and `err` is set.
    static bool load( const std::string& path, PhoenixLoadData& out, std::string& err );

    // Lightweight: read only the config.runstring member, so the CLI can rebuild
    // parameter precedence from a project without pulling in the matrices.
    static bool readConfigRunstring( const std::string& path, std::string& runstring, std::string& err );

    // Lightweight: read and parse only manifest.json (no config/state/matrices).
    // Used by the GUI to show "what is in this project" before actually loading.
    static bool readManifest( const std::string& path, PhoenixManifest& manifest, std::string& err );

    // Lightweight: read only the embedded system definition (name + raw text)
    // without pulling in matrices/state (C1 subplan 14). Returns true with empty
    // `text` when the file has none (a pre-C1 project); the caller then falls
    // back to resolving `--system` normally.
    static bool readSystemDefinition( const std::string& path, std::string& name, std::string& text,
                                      std::string& err );

    // FNV-1a hex digest of a system-definition text, as recorded in the manifest.
    static std::string hashSystem( const std::string& text );

    // Convert-on-mismatch (D-A2-5): if the loaded grid differs from `want_N`
    // ({N_c, N_r}, as the manifest stores it), interpolate each matrix to the
    // target grid. `want_precision` is informational (the host side is always
    // fp64 and the device element type is converted at upload, so no data
    // repack is needed here). Returns false + a clear message if any matrix has
    // an unexpected shape. Not bit-exact — physical-equivalence only.
    static bool convertMatrices( PhoenixLoadData& out, const std::string& want_precision,
                                 const std::vector<int>& want_N, std::string& err );

    // Full CLI runstring for a system (convenience; = SystemParameters::toRunstring()).
    static std::string buildRunstring( const SystemParameters& sys );
};

} // namespace PHOENIX
