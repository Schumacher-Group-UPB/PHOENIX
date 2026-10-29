#pragma once

/**
 * @file device_query.hpp
 * @brief Machine-readable introspection run modes (M6.1):
 *        `--list-devices` and `--capabilities-json`.
 *
 * Both are EARLY-EXIT run modes: they need no runstring, no solver and no
 * workspace, and are handled from the SystemParameters constructor before
 * `init()` (like `--help`), so they never create the output directory. They
 * exist so a Python/HPC caller (pyphoenix `devices.py` / `capabilities()`) can
 * drive backend/device/precision/system discovery without parsing the human
 * `--help` or startup banner.
 *
 * Host-only and backend-neutral: they consult `BackendRegistry` and
 * `Compute::Device`, both of which are safe to query with nothing constructed.
 */

namespace PHOENIX::DeviceQuery {

/**
 * @brief Implement `--list-devices [json|text] [--backend <name>] [--gpu <n>]`.
 *
 * Text mode prints one block per selected backend:
 * ```
 * CUDA devices:
 *   0 - NVIDIA GeForce RTX 4090 (…)
 *   1 - …   [selected]
 * ```
 * `json` prints a JSON array of
 * `{"index","name","description","backend","selected"}` objects instead. Only
 * the requested backend is listed (default: the compile-time default backend).
 * Enumeration is the existing `Compute::Device` path, which for CUDA does not
 * create a context and for Vulkan reuses its cached one-shot probe.
 *
 * @return process exit code: 0 on success, 1 when `--backend` names an
 *         unknown/uncompiled backend.
 */
int listDevices( int argc, char** argv );

/**
 * @brief Implement `--capabilities-json`.
 *
 * Emits
 * `{"backends":[{"name","display_name","precisions","rng_engines","accent"}...],
 *   "systems":[...],"project_supports_none":true}`.
 * `accent` is the backend's console colour with ANSI escapes stripped, so the
 * document stays printable.
 *
 * @return process exit code (always 0 today).
 */
int capabilitiesJson( int argc, char** argv );

} // namespace PHOENIX::DeviceQuery

