#pragma once

/**
 * @file snapshot_compare.hpp
 * @brief Numeric comparison of two complex fields on the same grid.
 */

#include <cstddef>
#include <string>
#include "core/types.hpp"

namespace PHOENIX::Analysis {

/**
 * @brief Scalar comparison numbers for one pair of fields.
 */
struct FieldComparison {
    bool valid = false;       ///< false when the two fields have differing sizes

    double l2_diff     = 0.0; ///< sqrt(Σ_i |A_i − B_i|²)
    double l2_norm_a   = 0.0; ///< sqrt(Σ_i |A_i|²)
    double l2_norm_b   = 0.0; ///< sqrt(Σ_i |B_i|²)
    double max_abs_dev = 0.0; ///< max_i |A_i − B_i|

    double overlap = 0.0; ///< |⟨A|B⟩|² / (‖A‖²·‖B‖²) in [0,1]; 1 means the fields differ only by phase and scale.

    bool   has_energy  = false; ///< false when dx/dy were not given
    double energy_diff = 0.0;   ///< |E(A) − E(B)| under fieldEnergyApprox
};

/**
 * @brief Computes the scalar metrics for two same-sized fields on an N_c×N_r grid.
 * @param[in] a [const Type::host_vector<Type::complex>&] First field, row-major N_r rows of N_c columns.
 * @param[in] b [const Type::host_vector<Type::complex>&] Second field, same layout and size as @p a.
 * @param[in] N_c [std::size_t] Number of columns.
 * @param[in] N_r [std::size_t] Number of rows.
 * @param[in] dx [double] Grid spacing per column and row; pass <= 0 to skip the energy term.
 * @param[in] dy [double] Grid spacing per column and row; pass <= 0 to skip the energy term.
 * @param[in] hbar [double] Reduced Planck constant for the energy term; non-positive falls back to 1.
 * @param[in] meff [double] Effective mass for the energy term; non-positive falls back to 1.
 * @param[in] g_c [double] Contact interaction strength for the energy term.
 * @return [FieldComparison] Metrics; valid is false when the sizes of @p a, @p b and N_c*N_r disagree.
 * @note @p hbar, @p meff and @p g_c only feed the energy approximation.
 * @note Sizes must match the N_c×N_r grid or the result stays invalid.
 */
FieldComparison compareFields( const Type::host_vector<Type::complex>& a,
                               const Type::host_vector<Type::complex>& b,
                               std::size_t N_c, std::size_t N_r,
                               double dx = 0.0, double dy = 0.0,
                               double hbar = 1.0, double meff = 1.0, double g_c = 0.0 );

/**
 * @brief Order-of-magnitude energy of one free-space periodic field from the 2D GPE functional.
 * Non-positive @p hbar, @p meff or @p g_c fall back to 1.0, 1.0 and 0.0.
 *
 * Gradients use centred differences with periodic wrap in both axes, so the
 * outermost cells see their opposite neighbour rather than a one-sided stencil.
 * @param[in] wf [const Type::host_vector<Type::complex>&] Field, row-major N_r rows of N_c columns.
 * @param[in] N_c [std::size_t] Number of columns.
 * @param[in] N_r [std::size_t] Number of rows.
 * @param[in] dx [double] Grid spacing along columns; must be positive.
 * @param[in] dy [double] Grid spacing along rows; must be positive.
 * @param[in] hbar [double] Reduced Planck constant.
 * @param[in] meff [double] Effective mass.
 * @param[in] g_c [double] Contact interaction strength; the contact term is skipped when zero.
 * @return [double] Kinetic plus contact energy, or 0 for an empty field, a size mismatch or non-positive spacing.
 * @note Kinetic and contact terms only; trap, pump and exchange contributions are omitted.
 */
double fieldEnergyApprox( const Type::host_vector<Type::complex>& wf,
                          std::size_t N_c, std::size_t N_r,
                          double dx, double dy,
                          double hbar = 1.0, double meff = 1.0, double g_c = 0.0 );

/**
 * @brief How @ref buildDeltaField combines the two fields.
 */
enum class DeltaKind {
    Complex,    ///< z = A − B.
    AbsDelta,   ///< z = |A| − |B|.
    PhaseDelta, ///< z = exp(i·(arg A − arg B)).
    Abs2Delta,  ///< z = |A|² − |B|².
};

/**
 * @brief Writes the difference field of kind @p kind into @p out.
 * The phase kind stores (A/|A|)·conj(B/|B|), whose modulus is one, so arg() of the
 * result is exactly the wrapped phase difference and the shared phase
 * colorization applies unchanged.
 * @param[in] kind [DeltaKind] Which difference to compute.
 * @param[in] a [const Type::host_vector<Type::complex>&] Minuend field.
 * @param[in] b [const Type::host_vector<Type::complex>&] Subtrahend field.
 * @param[out] out [Type::host_vector<Type::complex>&] Receives the difference field, sized like @p a; all zeros when the sizes of @p a and @p b differ.
 * @param[in] normalize [bool] Divide both fields by the square root of the largest |z|^2 found in either, before differencing; has no effect on the phase kind.
 * @note Every kind yields a complex field so one colorization path serves all four.
 * @warning @p out is resized to a.size(); its content is unspecified when the sizes differ.
 */
void buildDeltaField( DeltaKind kind,
                      const Type::host_vector<Type::complex>& a,
                      const Type::host_vector<Type::complex>& b,
                      Type::host_vector<Type::complex>& out,
                      bool normalize = false );

/**
 * @brief Inputs of a post-hoc comparison of two matrix files (`--compare`).
 */
struct CompareRequest {
    std::string a, b;            ///< Matrix files; the delta is A relative to B.
    DeltaKind   delta = DeltaKind::Complex; ///< Difference written to the delta matrix.
    bool        normalize = false; ///< Normalise both fields to the largest |z|^2 before differencing.
    std::string name;            ///< Output label; empty derives `<stem A>_vs_<stem B>`.
    std::string out_dir;         ///< Existing directory that receives the files.
};

/**
 * @brief Outputs of runCompare().
 */
struct CompareResult {
    FieldComparison metrics;     ///< Scalar metrics, as the GUI Snapshot Compare window shows them.
    std::string     csv_path;    ///< Written `compare_<name>.csv`.
    std::string     delta_path;  ///< Written `compare_<name>_delta.<ext>`, in the format of the first input.
    std::string     error;       ///< Failure reason when runCompare() returned false.
};

/**
 * @brief Compares two matrix files and writes the metrics CSV and the delta matrix.
 * Uses compareFields() and buildDeltaField(), the same functions the GUI Snapshot Compare window calls.
 * Real matrices are promoted to complex. The CSV has one row: l2_diff, the two norms, the relative L2 difference, max_abs_dev and overlap.
 * @param[in] req [const CompareRequest&] Files, delta kind, normalisation, label and target directory.
 * @param[out] res [CompareResult&] Receives metrics, written paths or the error.
 * @return [bool] false when a file cannot be read, the grids differ in shape or a file cannot be written.
 */
bool runCompare( const CompareRequest& req, CompareResult& res );

}
