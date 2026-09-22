#pragma once

/**
 * @file snapshot_compare.hpp
 * @brief Numeric comparison of two complex fields on the same grid.
 *
 * Host-side and GUI-independent: used by the GUI's snapshot-comparison window
 * and available to any other consumer (pyphoenix). No backend, display or
 * DeviceMatrix dependency — everything here works on plain host vectors of
 * Type::complex, which is what snapshots and live-state downloads already are.
 */

#include <cstddef>
#include "core/types.hpp"

namespace PHOENIX::Analysis {

/** @brief Scalar comparison numbers for one pair of fields. */
struct FieldComparison {
    bool valid = false;       ///< false when the two fields have differing sizes

    double l2_diff     = 0.0; ///< sqrt(Σ_i |A_i − B_i|²)
    double l2_norm_a   = 0.0; ///< sqrt(Σ_i |A_i|²)
    double l2_norm_b   = 0.0; ///< sqrt(Σ_i |B_i|²)
    double max_abs_dev = 0.0; ///< max_i |A_i − B_i|

    /**
     * @brief |⟨A|B⟩|² / (‖A‖²·‖B‖²) ∈ [0,1]; 1 = the fields differ only by a global
     * phase/scale, 0 = orthogonal.
     */
    double overlap = 0.0;

    /**
     * @brief |E(A) − E(B)| under the documented fieldEnergyApprox approximation.
     * has_energy is false when no energy was requested (dx/dy not given).
     */
    bool   has_energy  = false;
    double energy_diff = 0.0;
};

/**
 * @brief Compute the scalar metrics for two same-sized complex fields on an N_c×N_r
 * grid (a.size()==b.size()==N_c*N_r). `dx`/`dy` are the grid spacings (physical
 * length per column/row). Pass dx<=0 or dy<=0 to skip the energy term
 * (has_energy stays false). `hbar`, `meff`, `g_c` feed the energy approximation
 * only; they default to 1.0/1.0/0.0 when unknown so the energy stays a
 * qualitative scale rather than 0.
 */
FieldComparison compareFields( const Type::host_vector<Type::complex>& a,
                               const Type::host_vector<Type::complex>& b,
                               std::size_t N_c, std::size_t N_r,
                               double dx = 0.0, double dy = 0.0,
                               double hbar = 1.0, double meff = 1.0, double g_c = 0.0 );

/**
 * @brief DOCUMENTED APPROXIMATION: a total-field energy estimate for one complex field
 * on an N_c×N_r grid with spacing dx×dy, using the 2D Gross–Pitaevskii
 * functional with two terms:
 *   kinetic:  ½·ħ²/m · Σ |∇ψ|² · dV   (central-difference gradient, periodic wrap)
 *   contact:  ½·g_c · Σ |ψ|⁴ · dV
 * It is an ORDER-OF-MAGNITUDE comparison helper, not the solver's energy: it
 * omits trap/pump/exchange contributions and treats the field as free-space
 * periodic. `hbar`/`meff`/`g_c` that are non-positive fall back to 1.0/1.0/0.0.
 */
double fieldEnergyApprox( const Type::host_vector<Type::complex>& wf,
                          std::size_t N_c, std::size_t N_r,
                          double dx, double dy,
                          double hbar = 1.0, double meff = 1.0, double g_c = 0.0 );

/**
 * @brief Difference-field builders for the comparison window's difference panel. Every
 * kind produces a complex field so ONE colorization path serves all four:
 *   Complex    -> z = A − B                    (colorize as Real / Abs / Abs²)
 *   AbsDelta   -> z = |A| − |B|                (colorize as Real)
 *   PhaseDelta -> z = exp(i·(arg A − arg B))   (colorize as Phase)
 *   Abs2Delta  -> z = |A|² − |B|²              (colorize as Real)
 * `out` is resized to a.size(). Its content is unspecified when the two fields
 * differ in size (callers guard on that via compareFields first).
 */
enum class DeltaKind {
    Complex,    ///< z = A − B.
    AbsDelta,   ///< z = |A| − |B|.
    PhaseDelta, ///< z = exp(i·(arg A − arg B)).
    Abs2Delta,  ///< z = |A|² − |B|².
};

void buildDeltaField( DeltaKind kind,
                      const Type::host_vector<Type::complex>& a,
                      const Type::host_vector<Type::complex>& b,
                      Type::host_vector<Type::complex>& out );

} // namespace PHOENIX::Analysis
