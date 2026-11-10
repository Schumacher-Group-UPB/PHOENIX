#pragma once

/**
 * @file snapshot_compare.hpp
 * @brief Numeric comparison of two complex fields on the same grid.
 */

#include <cstddef>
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
 * @param[in] a [const Type::host_vector<Type::complex>&] TODO
 * @param[in] b [const Type::host_vector<Type::complex>&] TODO
 * @param[in] N_c [std::size_t] TODO
 * @param[in] N_r [std::size_t] TODO
 * @param[in] dx [double] Grid spacing per column and row; pass <= 0 to skip the energy term.
 * @param[in] dy [double] Grid spacing per column and row; pass <= 0 to skip the energy term.
 * @param[in] hbar [double] TODO
 * @param[in] meff [double] TODO
 * @param[in] g_c [double] TODO
 * @return [FieldComparison] TODO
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
 * @param[in] wf [const Type::host_vector<Type::complex>&] TODO
 * @param[in] N_c [std::size_t] TODO
 * @param[in] N_r [std::size_t] TODO
 * @param[in] dx [double] TODO
 * @param[in] dy [double] TODO
 * @param[in] hbar [double] TODO
 * @param[in] meff [double] TODO
 * @param[in] g_c [double] TODO
 * @return [double] TODO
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
 * @param[in] kind [DeltaKind] TODO
 * @param[in] a [const Type::host_vector<Type::complex>&] TODO
 * @param[in] b [const Type::host_vector<Type::complex>&] TODO
 * @param[in,out] out [Type::host_vector<Type::complex>&] TODO
 * @note Every kind yields a complex field so one colorization path serves all four.
 * @warning @p out is resized to a.size(); its content is unspecified when the sizes differ.
 */
void buildDeltaField( DeltaKind kind,
                      const Type::host_vector<Type::complex>& a,
                      const Type::host_vector<Type::complex>& b,
                      Type::host_vector<Type::complex>& out );

}
