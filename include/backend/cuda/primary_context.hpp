#pragma once

/**
 * @file primary_context.hpp
 * @brief The CUDA primary context as a process-lifetime resource that every thread binds to.
 *
 * The runtime API creates the primary context lazily and keeps it current for the calling
 * thread, while the driver API (cuModuleLoadData, cuLaunchKernel, cuModuleGetFunction, ...)
 * only ever acts on the calling thread's current context and never creates one. A context the
 * runtime created on one thread is therefore worthless to every other thread, and it dies with
 * the last thread that referenced it — which is why a session built on a short-lived thread
 * (the GUI launch worker) left the frame loop compiling into an invalid context.
 *
 * Retaining the primary context once per device for the process lifetime, and making it
 * current explicitly on every thread that can reach the driver, removes both dependencies:
 * the context outlives any thread, and no thread has to inherit it by luck.
 */

#include <cuda.h>

namespace PHOENIX::CUDA {

/**
 * @brief The retained primary context of @p device, created on first use and kept until exit.
 * @param[in] device [int] Device index, or a negative value to use the runtime's current device.
 * @return [CUcontext] The retained context, or null when CUDA is unavailable or the retain failed.
 * @note Thread-safe and idempotent: the handle is cached per device, so the second caller pays one
 * locked map lookup. The retention is deliberately never released; the driver reclaims the context
 * at process exit, and releasing it from a static destructor would race the threads still using it.
 */
CUcontext primaryContext( int device );

/**
 * @brief Makes @p device's primary context current on the calling thread.
 * @param[in] device [int] Device index, or a negative value to use the runtime's current device.
 * @note Costs one cuCtxGetCurrent once the thread is already bound, so it is safe to call per
 * frame. Binding is per thread: call it from every thread that launches or compiles kernels. The
 * runtime API's device is set to the same index, so a driver launch and a runtime copy on this
 * thread address the same device.
 */
void bindCurrentThread( int device );

}
