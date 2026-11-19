#pragma once

/**
 * @file device_query.hpp
 * @brief Machine-readable introspection run modes: `--list-devices` and
 *        `--capabilities-json`.
 *
 * Both are early-exit modes handled from the SystemParameters constructor, so they need no
 * runstring and never create the output directory.
 */

namespace PHOENIX::DeviceQuery {

/**
 * @brief Prints the device table, or the device array when json mode is on.
 * `json` and `text` are values of `--list-devices`, not flags, and may appear
 * anywhere on the line; `json` wins when both are given.
 * @param[in] argc [int] Number of command-line arguments.
 * @param[in,out] argv [char**] Command-line arguments, scanned for `--backend` and `--list-devices` values.
 * @return [int] Process exit code: 0 on success, 1 when `--backend` names an unknown or
 * uncompiled backend.
 */
int listDevices( int argc, char** argv );

/**
 * @brief Emits the backend and built-in-system capability document as JSON.
 * @param[in] argc [int] Number of command-line arguments.
 * @param[in,out] argv [char**] Command-line arguments, scanned for `--backend`.
 * @return [int] Process exit code.
 * @note Backend accents are emitted with ANSI escapes stripped, so the document stays
 * printable.
 */
int capabilitiesJson( int argc, char** argv );

}


