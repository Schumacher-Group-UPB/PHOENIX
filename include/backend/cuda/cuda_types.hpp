#pragma once

// CUDA-backend-only type aliases.
//
// These used to live in the shared type header (include/cuda/typedef.cuh, now
// include/core/types.hpp). They moved here when that header was made CUDA-free:
// a `cudaStream_t` in a neutral header would drag the CUDA toolkit into every
// consumer, including the Vulkan backend.
//
// Neutral code that needs to name a stream uses `PHOENIX::StreamHandle`
// (include/backend/launch_types.hpp), an opaque void* the CUDA backend casts
// back to cudaStream_t.

#include <cuda_runtime_api.h>

namespace PHOENIX::Type {

using stream_t = cudaStream_t;

} // namespace PHOENIX::Type
