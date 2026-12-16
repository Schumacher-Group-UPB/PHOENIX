#pragma once

/**
 * @file matrix_init.hpp
 * @brief Layered per-matrix initialization.
 *
 * The declared `init` layers compose in declaration order at startup, over plain host
 * buffers. Envelope and copy evaluation are injected as callbacks so the logic is testable
 * without a solver.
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
 * @note The buffer is borrowed, never owned.
 */
struct MatrixBufferView {
    bool complex = true;          ///< True when the buffer is complex.
    Type::complex* cptr = nullptr; ///< Complex buffer when `complex`.
    Type::real* rptr = nullptr;    ///< Real buffer when `!complex`.
    std::size_t count = 0;         ///< Number of elements.

    /**
     * @brief True when the view points at a non-empty buffer of the right family.
     * @return [bool] true when the view is usable.
     */
    bool valid() const { return count > 0 && ( complex ? cptr != nullptr : rptr != nullptr ); }
};

/**
 * @brief A matrix payload read from disk. Exactly one of cdata/rdata is populated.
 */
struct MatrixFileData {
    bool complex = false;          ///< True when the payload is complex.
    std::size_t rows = 0;          ///< Row count.
    std::size_t cols = 0;          ///< Column count.
    std::vector<Type::complex> cdata; ///< Complex payload when `complex`.
    std::vector<Type::real> rdata;    ///< Real payload when `!complex`.
};

/**
 * @brief Reads a matrix file into the shared flat payload.
 * An unknown extension is rejected here, before the reader runs, because
 * readMatrixFile() would otherwise fall back to the text format.
 * @param[in] path [const std::string&] Matrix file path; the extension selects the reader.
 * @param[in,out] out [MatrixFileData&] Receives the loaded payload.
 * @param[in,out] error [std::string&] Set on failure.
 * @return [bool] false on failure.
 * @note Supports `.npy`, `.ash` and `.txt` (the `# SIZE <cols> <rows>` text form).
 */
bool loadMatrixFile( const std::string& path, MatrixFileData& out, std::string& error );

/**
 * @brief Resamples `src` onto `dst`, copying verbatim when the shapes already match.
 * @param[in] src [const MatrixFileData&] Source matrix payload.
 * @param[in] dst [MatrixBufferView] Destination buffer; the source is converted into its element family.
 * @param[in] dst_cols [std::size_t] @p dst.count must equal `dst_rows*dst_cols`; a same-shape source is
 * copied verbatim and a 1xN / Nx1 / 1x1 source broadcasts.
 */
void resampleBilinear( const MatrixFileData& src, MatrixBufferView dst, std::size_t dst_cols );

/**
 * @brief Context for applying `InitLayer`s to one matrix group.
 */
struct InitLayerContext {
    Type::uint32 N_c = 0; ///< Grid columns.
    Type::uint32 N_r = 0; ///< Grid rows.
    Type::real L_x = 0.0, L_y = 0.0, dx = 0.0, dy = 0.0; ///< System size and spacing.

    int group = 0; ///< Which group of a multi-group matrix is being initialized (envelope slots with a group count evaluate one group at a time).
    int group_count = 1; ///< Total number of groups of the matrix being initialized.

    std::function<bool( const std::string& slot, MatrixBufferView dst, std::string& error )> envelope; ///< Evaluate the named envelope slot into `dst`. Provided by the caller so the evaluator does not depend on SystemParameters/Envelope.

    std::function<bool( const std::string& matrix, MatrixBufferView& src, std::string& error )> source; ///< Fetch the current host values of `matrix` for a `copy` layer. The view points into the source matrix and stays valid for the call.

    Type::uint32 seed = 0; ///< Host RNG seed for `random` layers.
    Type::real random_amplitude = 1.0; ///< Amplitude scale for `random` layers.
};

/**
 * @brief Apply @p layers in order to @p dst.
 * @param[in] layers [const std::vector<InitLayer>&] Layers applied in declaration order.
 * @param[in] dst [MatrixBufferView] Destination buffer receiving the values.
 * @param[in] ctx [const InitLayerContext&] Grid geometry, group selection, RNG seed and the envelope and copy callbacks.
 * @param[in,out] error [std::string&] Set on the first failure; earlier layers stay applied and the caller is
 * expected to abort the run.
 * @return [bool] false on the first failed layer.
 */
bool applyInitLayers( const std::vector<InitLayer>& layers, MatrixBufferView dst,
                      const InitLayerContext& ctx, std::string& error );

}

