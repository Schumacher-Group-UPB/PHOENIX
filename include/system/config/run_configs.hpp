#pragma once

/**
 * @file run_configs.hpp
 * @brief Umbrella header for the run-mode configuration structs.
 *
 * Plain, host-safe PODs at `PHOENIX` namespace scope: including this pulls in no
 * envelopes, file handling, timing or DSL headers.
 */

#include "system/config/autotune_config.hpp"
#include "system/config/benchmark_config.hpp"
#include "system/config/cli_config.hpp"
#include "system/config/compare_config.hpp"
#include "system/config/debug_config.hpp"
#include "system/config/harness_config.hpp"
#include "system/config/jit_config.hpp"
#include "system/config/runs_config.hpp"
