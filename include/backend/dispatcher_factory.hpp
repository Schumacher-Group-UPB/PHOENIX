#pragma once

// The one place that maps a `--backend` selection onto a concrete Dispatcher.
//
// Before this existed, Solver's constructor named DispatcherCUDA directly. Every
// backend is behind its own PHOENIX_BACKEND_* compile definition and appears
// both here and in BackendRegistry::all() (include/backend/backend.hpp) — those
// two lists must stay in sync, which is why the factory validates against the
// registry instead of keeping its own idea of what exists.

#include <memory>
#include <string>

namespace PHOENIX {

class Dispatcher;
class Solver;

// Creates the dispatcher for `backend` (a BackendRegistry key, e.g. "cuda").
// An empty name selects BackendRegistry::defaultBackend(). Throws
// std::runtime_error with the available-backend list when the name is unknown
// or its backend was not compiled in.
std::unique_ptr<Dispatcher> makeDispatcher( const std::string& backend, Solver& solver );

} // namespace PHOENIX
