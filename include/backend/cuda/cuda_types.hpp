#pragma once

/**
 * @file cuda_types.hpp
 * @brief CUDA-backend-only type aliases.
 *
 * This header must not be included from backend-neutral code, which names a
 * stream through the opaque `PHOENIX::StreamHandle` instead.
 */

#include <cuda_runtime_api.h>

namespace PHOENIX::Type {

/**
 * @brief CUDA's stream handle, kept out of the neutral type header.
 */
using stream_t = cudaStream_t;

}
