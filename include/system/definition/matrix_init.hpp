#pragma once

/**
 * @file matrix_init.hpp
 * @brief Layered per-matrix initialization.
 *
 * A matrix's declared `init` layers compose in declaration order at startup:
 *
 *   - `init empty`                 -> zero-fill;
 *   - `init default <v>`           -> fill with `<v>`;
 *   - `init envelope <slot>`       -> evaluate the named envelope slot;
 *   - `init file <path>`           -> read a matrix file, resample to the sim grid;
 *   - `init random [uniform|gaussian]` -> host RNG fill;
 *   - `init copy <matrix>`         -> copy another matrix's current values.
 *
 * Everything here is host-only and backend-neutral: it operates on plain host
 * buffers. `MatrixContainer` supplies the device upload/sync around it. The
 * envelope/copy evaluation is injected through callbacks so the evaluator is
 * unit-testable without a solver.
 */

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief A host view of one matrix group (`N_c*N_r` values), complex or real.
 *        The buffer is borrowed, never owned.
 */
struct MatrixBufferView {
    bool complex = true;          ///< True when the buffer is complex.
    Type::complex* cptr = nullptr; ///< Complex buffer when `complex`.
    Type::real* rptr = nullptr;    ///< Real buffer when `!complex`.
    std::size_t count = 0;         ///< Number of elements.

    /** @brief True when the view points at a non-empty buffer of the right family. */
    bool valid() const { return count > 0 && ( complex ? cptr != nullptr : rptr != nullptr ); }
};

/** @brief A matrix payload read from disk. Exactly one of cdata/rdata is populated. */
struct MatrixFileData {
    bool complex = false;          ///< True when the payload is complex.
    std::size_t rows = 0;          ///< Row count.
    std::size_t cols = 0;          ///< Column count.
    std::vector<Type::complex> cdata; ///< Complex payload when `complex`.
    std::vector<Type::real> rdata;    ///< Real payload when `!complex`.
};

/**
 * @brief Read a matrix file.
 *
 * Supported: `.npy`, `.ash` (the two binary containers the solver writes) and
 * `.txt` (the `# SIZE <cols> <rows>` text form).
 * @return false and sets `error` on failure.
 */
bool loadMatrixFile( const std::string& path, MatrixFileData& out, std::string& error );

/**
 * @brief Bilinear-resample `src` (`rows x cols`) onto `dst`.
 *
 * `dst.count` must equal `dst_rows*dst_cols`. A same-shape source is copied
 * verbatim; a 1xN / Nx1 / 1x1 source broadcasts. `dst_rows` is inferred from
 * `dst.count` and `dst_cols`.
 */
void resampleBilinear( const MatrixFileData& src, MatrixBufferView dst, std::size_t dst_cols );

/** @brief Context for applying `InitLayer`s to one matrix group. */
struct InitLayerContext {
    Type::uint32 N_c = 0; ///< Grid columns.
    Type::uint32 N_r = 0; ///< Grid rows.
    Type::real L_x = 0.0, L_y = 0.0, dx = 0.0, dy = 0.0; ///< System size and spacing.

    /**
     * @brief Which group of a multi-group matrix is being initialized (envelope slots
     * with a group count evaluate one group at a time).
     */
    int group = 0;
    int group_count = 1;

    /**
     * @brief Evaluate the named envelope slot into `dst`. Provided by the caller so
     * the evaluator does not depend on SystemParameters/Envelope.
     */
    std::function<bool( const std::string& slot, MatrixBufferView dst, std::string& error )> envelope;

    /**
     * @brief Fetch the current host values of `matrix` for a `copy` layer. The view
     * points into the source matrix and stays valid for the call.
     */
    std::function<bool( const std::string& matrix, MatrixBufferView& src, std::string& error )> source;

    /** @brief Host RNG seed for `random` layers. */
    Type::uint32 seed = 0;
    /** @brief Amplitude scale for `random` layers. */
    Type::real random_amplitude = 1.0;
};

/**
 * @brief Apply `layers` in order to `dst`.
 *
 * On the first failure returns false and sets `error`; earlier layers remain
 * applied (matching the "startup, best effort with a hard error" contract — the
 * caller aborts the run).
 */
bool applyInitLayers( const std::vector<InitLayer>& layers, MatrixBufferView dst,
                      const InitLayerContext& ctx, std::string& error );

} // namespace PHOENIX::System
