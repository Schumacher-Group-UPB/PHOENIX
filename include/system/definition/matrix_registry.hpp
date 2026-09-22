#pragma once

// C1 subplan 04 — the declared matrix registry.
//
// A `SystemDocument` declares the matrices a system owns (name, role, element
// type union, group count, feature guard, init layers, ...). This module turns
// that declaration into an ordered `MatrixRegistry` of `MatrixSlot`s with the
// precomputed lookups every consumer needs:
//
//   * the ordered `state` component list the solver integrates (D-C1-12/13),
//     consumed by subplans 10/11;
//   * the per-slot init layers, including the `envelope` layers synthesized
//     from the `-- Envelopes --` section (one per envelope slot that targets the
//     matrix), so layered initialization is described, not hard-coded;
//   * the allocation gate result (`active`) from `only_when` / `-dense`.
//
// Host-only and backend-neutral: it stores descriptors and precomputed indices,
// never device memory. `MatrixContainer` (subplan 04) binds each slot to its
// concrete typed storage; the solver hot loop then uses those handles directly
// (no per-step string lookup or dispatch).
//
// The allocation gate consumes the evaluated guard map from
// `System::evaluateGuards` (subplan 05) when available; the legacy `use_*`
// boolean mapping remains as a fallback so a partially wired caller (or the
// registry unit test) keeps its pre-C1 behaviour.

#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

// Everything the registry needs beyond the document itself. Group counts come
// from the envelope sizes at runtime (the document does not declare them yet);
// the geometry and flags drive the allocation gate.
struct MatrixBuildOptions {
    Type::uint32 N_c = 0;
    Type::uint32 N_r = 0;
    DSL::PrecisionCeiling ceiling = DSL::PrecisionCeiling::FP32;

    int groups_plus = 1;  // pulse/pump/potential group counts (plus side)
    int groups_minus = 1; // pulse/pump/potential group counts (minus side)

    // C1 subplan 19: per-`& envelope`-matrix group counts, from the envelope
    // registry's envelope sizes (name -> groupSize()). A name absent from the
    // map resolves to 0 groups (an unpopulated envelope allocates nothing).
    std::map<std::string, int> envelope_groups;

    // Allocation gates, mapped from the legacy `SystemParameters` booleans.
    bool use_twin_mode = false;
    bool use_reservoir = false;
    bool use_fft = false;
    bool use_stochastic = false;
    bool dense = false; // force every declared matrix to allocate

    // C1 subplan 05: the evaluated guard map (`name -> 0|1`) from
    // `evaluateGuards`. When a slot's `only_when` names a guard present here,
    // that value decides allocation. Absent, the legacy boolean mapping below
    // is used (the subplan-04 seam), so a partially wired caller keeps working.
    std::map<std::string, int> guards;
};

// One declared matrix, resolved.
struct MatrixSlot {
    std::string name;
    MatrixRole role = MatrixRole::Auxiliary;
    std::vector<DSL::VectorType> types; // highest-first
    int group_count = 1;
    bool output = false;
    // On-disk output name (C1 subplan 12); never empty — resolves to the matrix
    // name when the declaration gives none.
    std::string output_name;
    bool optional = false;
    bool regen = false;
    bool normalize = false;
    std::string default_text;
    std::optional<std::string> fft_filter_by;
    std::optional<std::string> only_when;
    std::optional<std::string> group;

    // Matrix-declared layers (C1 subplan 19: envelopes are their own matrices,
    // so no envelope layers are synthesized here).
    std::vector<InitLayer> init;

    bool complex_family = true; // element family, from the declared type union
    bool active = true;         // allocation gate result
    // C1 subplan 18: a grid matrix owns an N_c x N_r buffer (state/input/aux
    // matrices and the FFT scratch/mask). The temporal-amplitude buffers
    // (`<slot>_amp` / `<slot>_amp_next`) and the noise field `dW` are 1-D, so
    // they are excluded from the `all` output token.
    bool grid = true;
    int line = 0;
};

class MatrixRegistry {
   public:
    MatrixRegistry() = default;

    // Build the ordered slot list from `doc` + `opts`. Idempotent: rebuilding
    // clears the previous state.
    void build( const SystemDocument& doc, const MatrixBuildOptions& opts );

    const std::vector<MatrixSlot>& slots() const { return slots_; }
    bool empty() const { return slots_.empty(); }
    std::size_t size() const { return slots_.size(); }

    int find( const std::string& name ) const {
        const auto it = index_.find( name );
        return it == index_.end() ? -1 : it->second;
    }
    bool contains( const std::string& name ) const { return find( name ) >= 0; }

    const MatrixSlot* slot( const std::string& name ) const {
        const int i = find( name );
        return i < 0 ? nullptr : &slots_[(std::size_t)i];
    }
    const MatrixSlot& slot( std::size_t index ) const { return slots_[index]; }

    // Ordered indices of the `state` matrices (the components the solver
    // integrates). Subplans 10/11 consume this.
    std::vector<int> stateComponents() const;
    // The ordered state component indices whose `group` tag equals `group`
    // (empty when no state slot carries that tag).
    std::vector<int> stateComponentsInGroup( const std::string& group ) const;

    // Evaluate the allocation gate for `slot`. Exposed for tests and for
    // subplan 05 to replace with the full guard evaluator.
    static bool evaluateGate( const MatrixSlot& slot, const MatrixBuildOptions& opts );

   private:
    std::vector<MatrixSlot> slots_;
    std::unordered_map<std::string, int> index_;
};

// ---------------------------------------------------------------------------
// Declarative output selection (C1 subplan 12, extended by subplan 18).
//
// `--output` carries a token list (`SystemParameters::output_keys`). Tokens are
// separated by whitespace and/or commas. A token is one of:
//
//   * `all`  — every active, guard-allowed *grid* matrix (1-D amplitude/noise
//              buffers are excluded; the caller filters active + guard);
//   * `mat`  — the `& output`-flagged set (the default runtime set);
//   * a declared matrix name, its on-disk `output_name`, or a glob (`*`/`?`)
//     matching either — an explicit match always selects, even when the matrix
//     is not `& output`-flagged;
//   * `not <pattern>` — removes the matrices matching `<pattern>` from the set;
//   * `scalar` / `max` — accepted, select no matrix;
//   * `initial` — selects the startup dump (grid matrices).
//
// Tokens are evaluated in order, so the last matching operation wins:
// `all not fft*` writes everything but the FFT buffers, while `not fft* all`
// re-adds them. The two predicates differ only in which keywords apply (the
// runtime pass ignores `initial`; the startup pass treats `mat`/`all`/`initial`
// alike). The caller filters inactive and guard-off slots before calling them.
struct OutputToken {
    std::string pattern;
    bool exclude = false; // `not <pattern>`
};

// Split the raw `--output` key list into tokens (whitespace and/or comma
// separated) and resolve the `not` prefix.
std::vector<OutputToken> parseOutputTokens( const std::vector<std::string>& keys );

// True when `pattern` contains a glob metacharacter (`*` or `?`).
bool isGlobPattern( const std::string& pattern );

// True when `pattern` matches the slot's declared name or on-disk output name.
// Literal patterns compare exactly; globs use the CLI glob matcher.
bool outputPatternMatches( const MatrixSlot& slot, const std::string& pattern );

bool isOutputKeyword( const std::string& key );
bool selectedForRuntimeOutput( const MatrixSlot& slot, const std::vector<std::string>& keys );
bool selectedForInitialOutput( const MatrixSlot& slot, const std::vector<std::string>& keys );

} // namespace PHOENIX::System
