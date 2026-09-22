#pragma once

/**
 * @file cuda_types.hpp
 * @brief CUDA-backend-only type aliases.
 *
 * Kept out of the shared type header (include/core/types.hpp), which must stay
 * CUDA-free: a `cudaStream_t` in a neutral header would drag the CUDA toolkit
 * into every consumer, including the Vulkan backend.
 *
 * Neutral code that needs to name a stream uses `PHOENIX::StreamHandle`
 * (include/backend/launch_types.hpp), an opaque void* the CUDA backend casts
 * back to cudaStream_t.
 */

#include <cuda_runtime_api.h>

namespace PHOENIX::Type {

/**
 * @brief CUDA's stream handle, kept out of the neutral type header.
 */
using stream_t = cudaStream_t;

} // namespace PHOENIX::Type
