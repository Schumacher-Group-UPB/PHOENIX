#pragma once

/**
 * @file compute.hpp
 * @brief Root of the backend-neutral compute interface.
 *
 * Holds the namespace root and its capability tags; the host and device primitives live in
 * compute/host/ and compute/device/.
 */
namespace PHOENIX::Compute {

/**
 * @brief Capability tag used by the compute interface.
 */
enum class Precision {
    fp32, ///< single precision.
    fp64, ///< double precision.
};

/**
 * @brief Host (CPU) execution primitives.
 */
namespace Host {

}

}
