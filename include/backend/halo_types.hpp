#pragma once

/**
 * @file halo_types.hpp
 * @brief Full-grid <-> subgrid halo transfer layout.
 *
 * A DeviceMatrix's own construct geometry, which may differ from the solver's —
 * e.g. the 1x1 / halo-0 fft display matrices (fft_display_plus/minus,
 * fft_mask_display_*). DeviceMatrix::toFull/toSubgrids fill it from their
 * members and thread it through the Dispatcher verbs into the DSL kernel
 * emission, so the scatter / gather always uses the matrix's own subgrid
 * layout.
 */

#include "core/types.hpp"

namespace PHOENIX {

/**
 * @brief Halo-transfer geometry of one matrix.
 */
struct HaloTransferGeometry {
    Type::uint32 full_cols = 0;     ///< full-grid width  (N_c)
    Type::uint32 full_rows = 0;     ///< full-grid height (N_r)
    Type::uint32 subgrids_columns = 1; ///< number of subgrids along x
    Type::uint32 subgrids_rows = 1;    ///< number of subgrids along y
    Type::uint32 subgrid_cols = 0;  ///< one subgrid's interior width
    Type::uint32 subgrid_rows = 0;  ///< one subgrid's interior height
    Type::uint32 halo = 0;             ///< halo ring width
};

} // namespace PHOENIX
