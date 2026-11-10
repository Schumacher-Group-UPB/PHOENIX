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
 * @param[in] backend [const std::string&] TODO
 * @param[in,out] solver [Solver&] TODO
 * @throws std::runtime_error TODO
 * @return [std::unique_ptr<Dispatcher>] TODO
 * @note An empty name selects BackendRegistry::defaultBackend().
 */
std::unique_ptr<Dispatcher> makeDispatcher( const std::string& backend, Solver& solver );

}
