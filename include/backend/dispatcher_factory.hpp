#pragma once

/**
 * @file dispatcher_factory.hpp
 * @brief Maps a `--backend` selection onto a concrete Dispatcher.
 */

#include <memory>
#include <string>

namespace PHOENIX {

class Dispatcher;
class Solver;

/**
 * @brief Creates the dispatcher for @p backend, a BackendRegistry key such as "cuda".
 * The registry check runs first so an unknown name and a known-but-not-compiled backend produce
 * the same message. On a multi-backend build an unloadable CUDA runtime falls back to Vulkan
 * only for an implicit (empty) selection; it is the gate before any CUDA import is touched.
 * @param[in] backend [const std::string&] BackendRegistry key such as "cuda"; empty selects the default.
 * @param[in,out] solver [Solver&] Solver the dispatcher is bound to.
 * @throws std::runtime_error when the backend is unknown or not compiled in, or its runtime cannot be loaded.
 * @return [std::unique_ptr<Dispatcher>] Owning pointer to the new dispatcher.
 * @note An empty name selects BackendRegistry::defaultBackend().
 */
std::unique_ptr<Dispatcher> makeDispatcher( const std::string& backend, Solver& solver );

}
