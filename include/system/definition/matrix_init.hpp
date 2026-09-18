#pragma once

// C1 subplan 04 — layered per-matrix initialization (D-C1-16 / D-C1-17).
//
// A matrix's declared `init` layers compose in declaration order at startup:
//
//   init empty                 -> zero-fill
//   init default <v>           -> fill with <v>
//   init envelope <slot>       -> evaluate the named envelope slot (synthesized
//                                 from the `-- Envelopes --` section by
//                                 MatrixRegistry::build)
//   init file <path>           -> read a matrix file, resample to the sim grid
//   init random [uniform|gaussian] -> host RNG fill
//   init copy <matrix>         -> copy another matrix's current values
//
// Everything here is host-only and backend-neutral: it operates on plain host
// buffers. `MatrixContainer` supplies the device upload/sync around it. The
// envelope/copy evaluation is injected through callbacks so the evaluator is
// unit-testable without a solver.

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

// A host view of one matrix group (N_c*N_r values), complex or real. The
// buffer is borrowed, never owned.
struct MatrixBufferView {
    bool complex = true;
    Type::complex* cptr = nullptr;
    Type::real* rptr = nullptr;
    std::size_t count = 0;

    bool valid() const { return count > 0 && ( complex ? cptr != nullptr : rptr != nullptr ); }
};

// A matrix payload read from disk. Exactly one of cdata/rdata is populated.
struct MatrixFileData {
    bool complex = false;
    std::size_t rows = 0;
    std::size_t cols = 0;
    std::vector<Type::complex> cdata;
    std::vector<Type::real> rdata;
};

// Read a matrix file. Supported: `.npy`, `.ash` (the two binary containers the
// solver writes) and `.txt` (the `# SIZE <cols> <rows>` text form). Returns
// false and sets `error` on failure.
bool loadMatrixFile( const std::string& path, MatrixFileData& out, std::string& error );

// Bilinear-resample `src` (rows x cols) onto `dst` (count == dst_rows*dst_cols).
// A same-shape source is copied verbatim; a 1xN / Nx1 / 1x1 source broadcasts.
// `dst_rows`/`dst_cols` are inferred from `dst.count` via `dst_cols`.
void resampleBilinear( const MatrixFileData& src, MatrixBufferView dst, std::size_t dst_cols );

struct InitLayerContext {
    Type::uint32 N_c = 0;
    Type::uint32 N_r = 0;
    Type::real L_x = 0.0, L_y = 0.0, dx = 0.0, dy = 0.0;

    // Which group of a multi-group matrix is being initialized (envelope slots
    // with a group count evaluate one group at a time).
    int group = 0;
    int group_count = 1;

    // Evaluate the named envelope slot into `dst`. Provided by the caller so
    // the evaluator does not depend on SystemParameters/Envelope.
    std::function<bool( const std::string& slot, MatrixBufferView dst, std::string& error )> envelope;

    // Fetch the current host values of `matrix` for a `copy` layer. The view
    // points into the source matrix and stays valid for the call.
    std::function<bool( const std::string& matrix, MatrixBufferView& src, std::string& error )> source;

    // Host RNG for `random` layers.
    Type::uint32 seed = 0;
    Type::real random_amplitude = 1.0;
};

// Apply `layers` in order to `dst`. On the first failure returns false and sets
// `error`; earlier layers remain applied (matching the "startup, best effort
// with a hard error" contract — the caller aborts the run).
bool applyInitLayers( const std::vector<InitLayer>& layers, MatrixBufferView dst,
                      const InitLayerContext& ctx, std::string& error );

} // namespace PHOENIX::System
