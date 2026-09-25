#pragma once

/**
 * @file run_configs.hpp
 * @brief Umbrella header for the run-mode configuration structs.
 *
 * They are plain, host-safe PODs at `PHOENIX` namespace scope: nothing here pulls
 * in envelopes, file handling, timing or the DSL headers, so a translation unit
 * that only needs (say) the JIT compile policy can include
 * `system/config/jit_config.hpp` alone.
 *
 * `SystemParameters` keeps member-name compatibility (`system.jit.stall`, ...)
 * and re-exports each type as a class-scope alias, so qualified uses such as
 * `SystemParameters::JitConfig::Stall::Always` still compile.
 */

#include "system/config/autotune_config.hpp"
#include "system/config/benchmark_config.hpp"
#include "system/config/cli_config.hpp"
#include "system/config/debug_config.hpp"
#include "system/config/harness_config.hpp"
#include "system/config/jit_config.hpp"
#include "system/config/runs_config.hpp"
