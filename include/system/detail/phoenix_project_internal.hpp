#pragma once

/**
 * @file phoenix_project_internal.hpp
 * @brief Private interface shared by the translation units of the `.phoenix` project container.
 *
 * Declares the archive member names, the manifest JSON codec and the matrix member I/O that
 * `phoenix_project.cpp`, `phoenix_manifest.cpp` and `phoenix_matrix_members.cpp` exchange.
 * Nothing here is part of the public API; use `system/phoenix_project.hpp` instead.
 */

#include <cstddef>
#include <string>
#include <vector>

#include <nlohmann/json_fwd.hpp>

#include "misc/matrix_io.hpp"
#include "system/detail/phoenix_archive.hpp"
#include "system/phoenix_project.hpp"

namespace PHOENIX::detail {

inline constexpr int         kSchemaVersion = 2; ///< Manifest schema written here; a newer file is refused.
inline constexpr const char* kManifest      = "manifest.json"; ///< Member holding the manifest document.
inline constexpr const char* kConfig        = "config.runstring"; ///< Member holding the config runstring.
inline constexpr const char* kState         = "state.json"; ///< Member holding the solver state.
inline constexpr const char* kProvenance    = "provenance.json"; ///< Member holding the provenance document.
inline constexpr const char* kTimeline      = "timeline.json"; ///< Member holding the change timeline.
inline constexpr const char* kLayout        = "layout.ini"; ///< Member holding the GUI layout.
inline constexpr const char* kPanels        = "panels.json"; ///< Member holding the GUI panel state.
inline constexpr const char* kSystemDef     = "system.definition"; ///< Member holding the embedded system definition.
inline constexpr const char* kMatricesDir   = "matrices/"; ///< Directory prefix of the state matrices.
inline constexpr const char* kSnapshotsDir  = "snapshots/"; ///< Directory prefix of the snapshot members.
inline constexpr const char* kPatchesDir    = "patches/"; ///< Directory prefix of the refined-level core members.

/**
 * @brief Manifest token naming a save profile.
 * @param[in] p [PhoenixProfile] Profile to name.
 * @return [std::string] `config-only`, `config+state` or `full`.
 */
std::string profileToString( PhoenixProfile p );

/**
 * @brief Local-time ISO-8601 timestamp recorded as the creation time.
 * @return [std::string] The current local time formatted `%Y-%m-%dT%H:%M:%SZ`.
 */
std::string nowStringIso();

/**
 * @brief Renders a manifest as the `manifest.json` document.
 * @param[in] m [const PhoenixManifest&] Manifest to render.
 * @return [nlohmann::json] The manifest document.
 */
nlohmann::json manifestToJson( const PhoenixManifest& m );

/**
 * @brief Reads a manifest document, defaulting every field a schema-1 file lacks.
 * @param[in] j [const nlohmann::json&] Parsed `manifest.json`.
 * @return [PhoenixManifest] The manifest, with `saved_precision` and `saved_N` mirroring the stored values.
 */
PhoenixManifest manifestFromJson( const nlohmann::json& j );

/**
 * @brief Renders the `provenance.json` document for a save.
 * @param[in] in [const PhoenixSaveData&] Data being saved.
 * @param[in] m [const PhoenixManifest&] Manifest of the same save, supplying the creation time.
 * @return [std::string] The indented JSON text.
 */
std::string buildProvenance( const PhoenixSaveData& in, const PhoenixManifest& m );

/**
 * @brief Resolves a manifest container token, defaulting to `npy`.
 * @param[in] name [const std::string&] Manifest `matrix_format` token.
 * @return [Output::MatrixFormat] The parsed format, or `Npy` for an unknown token.
 */
Output::MatrixFormat manifestFormat( const std::string& name );

/**
 * @brief Archive member name for a logical matrix under `dir`.
 * @param[in] dir [const char*] Directory prefix, including the trailing slash.
 * @param[in] name [const std::string&] Logical matrix name.
 * @param[in] fmt [Output::MatrixFormat] Container format selecting the extension.
 * @return [std::string] `dir + name + "." + extension`.
 */
std::string matrixMemberName( const char* dir, const std::string& name, Output::MatrixFormat fmt );

/**
 * @brief Reads and decodes one matrix member.
 * @param[in] archive [const PhoenixArchive&] Archive opened for reading.
 * @param[in] member [const std::string&] Member path inside the archive.
 * @param[in] name [const std::string&] Logical matrix name stored on `m`.
 * @param[in] fmt [Output::MatrixFormat] Container the payload is encoded in.
 * @param[in,out] m [PhoenixMatrix&] Receives the name, shape and data.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @return [bool] True on success.
 */
bool readMatrixMember( const PhoenixArchive& archive, const std::string& member,
                       const std::string& name, Output::MatrixFormat fmt, PhoenixMatrix& m, std::string& err );

/**
 * @brief Archive member name of the refined-level cores of a logical matrix under `dir`.
 * @param[in] dir [const char*] Directory prefix, including the trailing slash.
 * @param[in] name [const std::string&] Logical matrix name.
 * @return [std::string] `dir + name + ".patches.npz"`.
 */
std::string patchesMemberName( const char* dir, const std::string& name );

/**
 * @brief Encodes refined-level cores as a patch NPZ and writes them as one member.
 * @param[in,out] archive [PhoenixArchive&] Archive opened for writing.
 * @param[in] member [const std::string&] Member path inside the archive.
 * @param[in] set [const Output::PatchSet&] Cores to write.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @return [bool] True on success; false when the cores do not fit a classic ZIP member or the write fails.
 */
bool writePatchesMember( PhoenixArchive& archive, const std::string& member, const Output::PatchSet& set, std::string& err );

/**
 * @brief Reads and decodes one refined-level core member.
 * @param[in] archive [const PhoenixArchive&] Archive opened for reading.
 * @param[in] member [const std::string&] Member path inside the archive.
 * @param[in] name [const std::string&] Logical matrix name stored on @p patches.
 * @param[in,out] patches [PhoenixPatches&] Receives the name and the cores.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @return [bool] True on success.
 */
bool readPatchesMember( const PhoenixArchive& archive, const std::string& member, const std::string& name, PhoenixPatches& patches, std::string& err );

/**
 * @brief Reads a snapshot's `snapshots/<id>.json` and its matrices and level cores.
 * @param[in] archive [const PhoenixArchive&] Archive opened for reading.
 * @param[in] id [const std::string&] Snapshot identifier.
 * @param[in] fmt [Output::MatrixFormat] Container the snapshot matrices are encoded in.
 * @param[in,out] snap [PhoenixSnapshot&] Receives the snapshot.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @return [bool] True on success.
 */
bool readSnapshot( const PhoenixArchive& archive, const std::string& id,
                   Output::MatrixFormat fmt, PhoenixSnapshot& snap, std::string& err );

/**
 * @brief Encodes one matrix in the project's container format.
 * @param[in] m [const PhoenixMatrix&] Matrix to encode.
 * @param[in] fmt [Output::MatrixFormat] Target container format.
 * @return [std::vector<char>] The encoded payload.
 */
std::vector<char> serializeMatrixMember( const PhoenixMatrix& m, Output::MatrixFormat fmt );

/**
 * @brief Lists the matrix names stored under `dir` in any supported container.
 * @param[in] archive [const PhoenixArchive&] Archive opened for reading.
 * @param[in] dir [const std::string&] Directory prefix, including the trailing slash.
 * @return [std::vector<std::string>] Matrix names without directory prefix or extension.
 */
std::vector<std::string> matrixNamesInDir( const PhoenixArchive& archive, const std::string& dir );

}
