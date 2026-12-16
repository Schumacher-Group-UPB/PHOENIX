/**
 * @file primary_context.cpp
 * @brief Retains the CUDA primary context for the process and binds it per thread.
 */

#include "backend/cuda/primary_context.hpp"

#ifdef PHOENIX_BACKEND_CUDA

#include <map>
#include <mutex>
#include <string>

#include "backend/cuda/cuda_availability.hpp"
#include "misc/print.hpp"

#include <cuda_runtime_api.h>

namespace PHOENIX::CUDA {

namespace {

/**
 * @brief Guards the retained-handle cache; two threads may race the first retain.
 * @return [std::mutex&] Mutex guarding cache().
 */
std::mutex& cacheMutex() {
    static std::mutex m;
    return m;
}

/**
 * @brief Device index to retained primary context; one entry per device actually used.
 * @return [std::map<int, CUcontext>&] Retained context per device index.
 */
std::map<int, CUcontext>& cache() {
    static std::map<int, CUcontext> handles;
    return handles;
}

/**
 * @brief Initialises the driver once, and only when it actually loaded.
 * @return [bool] true when the driver is loaded and initialised.
 * @note runtimeAvailable() is checked first because the CUDA DLLs are delay-loaded: calling
 * cuInit on a machine without a driver would fault on the missing import.
 */
bool driverReady() {
    static const bool ok = [] {
        if ( !runtimeAvailable() ) return false;
        if ( cuInit( 0 ) != CUDA_SUCCESS ) {
            PHOENIX::print::debug( "CUDA: cuInit failed; no primary context will be available" );
            return false;
        }
        return true;
    }();
    return ok;
}

/**
 * @brief Resolves a negative index to the runtime's current device.
 * @param[in] device [int] Requested index, possibly negative.
 * @return [int] A usable device index, or -1 when there is none.
 */
int resolveDevice( int device ) {
    if ( device >= 0 ) return device;
    int current = 0;
    if ( cudaGetDevice( &current ) != cudaSuccess ) return -1;
    return current;
}

}

CUcontext primaryContext( int device ) {
    if ( !driverReady() ) return nullptr;
    device = resolveDevice( device );
    if ( device < 0 ) return nullptr;

    std::lock_guard<std::mutex> lk( cacheMutex() );
    auto& handles = cache();
    if ( const auto it = handles.find( device ); it != handles.end() ) return it->second;

    CUcontext ctx = nullptr;
    if ( cuDevicePrimaryCtxRetain( &ctx, device ) != CUDA_SUCCESS || !ctx ) {
        PHOENIX::print::debug( "CUDA: cannot retain the primary context of device "
                               + std::to_string( device ) );
        return nullptr;
    }
    handles.emplace( device, ctx );
    return ctx;
}

void bindCurrentThread( int device ) {
    const int       dev = resolveDevice( device );
    const CUcontext ctx = primaryContext( dev );
    if ( !ctx ) return;

    CUcontext current = nullptr;
    if ( cuCtxGetCurrent( &current ) == CUDA_SUCCESS && current == ctx ) return;

    cudaSetDevice( dev );
    if ( cuCtxSetCurrent( ctx ) != CUDA_SUCCESS )
        PHOENIX::print::debug( "CUDA: cannot bind the primary context on this thread" );
}

}

#endif
