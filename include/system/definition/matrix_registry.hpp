#pragma once

/**
 * @file matrix_registry.hpp
 * @brief The declared matrix registry.
 *
 * A `SystemDocument` declares the matrices a system owns (name, role, element
 * type union, group count, feature guard, init layers, ...). This module turns
 * that declaration into an ordered `MatrixRegistry` of `MatrixSlot`s with the
 * precomputed lookups every consumer needs:
 *
 *   - the ordered `state` component list the solver integrates;
 *   - the per-slot init layers declared on the matrix, so layered
 *     initialization is described, not hard-coded;
 *   - the allocation gate result (`active`) from `only_when` / `-dense`.
 *
 * Host-only and backend-neutral: it stores descriptors and precomputed indices,
 * never device memory. `MatrixContainer` binds each slot to its concrete typed
 * storage; the solver hot loop then uses those handles directly (no per-step
 * string lookup or dispatch).
 *
 * The allocation gate consumes the evaluated guard map from
 * `System::evaluateGuards` when available; the `use_*` boolean mapping remains
 * as a fallback so a partially wired caller (or the registry unit test) keeps
 * working.
 */

#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/types.hpp"
#include "dsl/kernel_format.hpp"
#include "system/definition/system_document.hpp"

namespace PHOENIX::System {

/**
 * @brief Everything the registry needs beyond the document itself.
 *
 * Group counts come from the envelope sizes at runtime (the document does not
 * declare them yet); the geometry and flags drive the allocation gate.
 */
struct MatrixBuildOptions {
    Type::uint32 N_c = 0; ///< Grid columns.
    Type::uint32 N_r = 0; ///< Grid rows.
    DSL::PrecisionCeiling ceiling = DSL::PrecisionCeiling::FP32; ///< Device precision ceiling.

    /**
     * @brief Per-`& envelope`-matrix group counts, from the envelope registry's
     * envelope sizes (name -> groupSize()). A name absent from the map resolves
     * to 0 groups (an unpopulated envelope allocates nothing).
     */
    std::map<std::string, int> envelope_groups;

    /**
     * @brief The evaluated guard map (`name -> 0|1`) from `evaluateGuards`. When a
     * slot's `only_when` names a guard present here, that value decides
     * allocation. Absent, the boolean mapping above is used, so a partially
     * wired caller keeps working.
     */
    std::map<std::string, int> guards;
};

/** @brief One declared matrix, resolved. */
struct MatrixSlot {
    std::string name;                   ///< Matrix name.
    MatrixRole role = MatrixRole::Auxiliary; ///< Declared role.
    std::vector<DSL::VectorType> types; ///< Highest-first.
    int group_count = 1;                ///< Number of groups.
    bool output = false;                ///< True when flagged for per-step output.

    /**
     * @brief On-disk output name (MatrixDecl::fileName()); never empty — resolves to
     * the matrix name when the declaration gives no `& file_name`.
     */
    std::string output_name;

    bool regen = false;                 ///< Re-evaluate init layers per iteration.
    bool normalize = false;             ///< Imaginary-time normalization target.
    std::string default_text;           ///< Default fill literal.

    bool fft = false;                            ///< Matrix is FFT'd each scheduled FFT step.
    std::optional<std::string> fft_mask;         ///< Filter mask named by `& fft mask <matrix>`.
    std::optional<std::string> fft_target;       ///< For a synthesized `<name>_fft` slot: the matrix it is the spectrum of.
    bool fft_scratch = false;                    ///< True for a synthesized `<name>_fft` spectrum slot.
    bool is_fft_mask = false;                    ///< True when another matrix's `& fft mask` names this slot.

    bool error_exclude = false;         ///< Excluded from the adaptive error norm (state only).
    bool random = false;                ///< True when an `init random` layer is declared (the regen noise field).
    /**
     * @brief A state's `& init envelope <slot>` / `& init copy <slot>` source. Such
     * a slot feeds a state's initial-condition HOST vector and is not allocated
     * as a grid matrix of its own.
     */
    bool init_source = false;
    std::string label;                  ///< GUI display label (empty => matrix name).

    std::optional<std::string> only_when;     ///< Guard gating allocation.
    std::optional<std::string> group;         ///< Grouping tag (metadata only).

    /**
     * @brief Matrix-declared init layers (envelopes are their own matrices, so no
     * envelope layers are synthesized here).
     */
    std::vector<InitLayer> init;

    bool complex_family = true; ///< Element family, from the declared type union.
    bool active = true;         ///< Allocation gate result.

    /**
     * @brief A grid matrix owns an `N_c x N_r` buffer (state/input/aux matrices,
     * the `& regen` noise field, and the FFT scratch/mask). The temporal-amplitude
     * buffers (`<slot>_amp` / `<slot>_amp_next`) are 1-D, so they are excluded
     * from the `all` output token.
     */
    bool grid = true;

    int line = 0; ///< Source line of the declaration.
};

/**
 * @brief The ordered set of matrices declared by a document, with precomputed
 *        name lookups and allocation-gate results.
 */
class MatrixRegistry {
   public:
    /** @brief Default constructor. */
    MatrixRegistry() = default;

    /**
     * @brief Build the ordered slot list from `doc` + `opts`. Idempotent: rebuilding
     * clears the previous state.
     */
    void build( const SystemDocument& doc, const MatrixBuildOptions& opts );

    /** @brief The ordered slots. */
    const std::vector<MatrixSlot>& slots() const { return slots_; }
    /** @brief True when no slots were built. */
    bool empty() const { return slots_.empty(); }
    /** @brief Number of slots. */
    std::size_t size() const { return slots_.size(); }

    /** @brief Index of the slot named `name`, or -1. */
    int find( const std::string& name ) const {
        const auto it = index_.find( name );
        return it == index_.end() ? -1 : it->second;
    }
    /** @brief True when a slot named `name` exists. */
    bool contains( const std::string& name ) const { return find( name ) >= 0; }

    /** @brief The slot named `name`, or nullptr. */
    const MatrixSlot* slot( const std::string& name ) const {
        const int i = find( name );
        return i < 0 ? nullptr : &slots_[(std::size_t)i];
    }
    /** @brief The slot at `index`. */
    const MatrixSlot& slot( std::size_t index ) const { return slots_[index]; }

    /**
     * @brief Ordered indices of the `state` matrices (the components the solver
     * integrates).
     */
    std::vector<int> stateComponents() const;
    /**
     * @brief The ordered state component indices whose `group` tag equals `group`
     * (empty when no state slot carries that tag).
     */
    std::vector<int> stateComponentsInGroup( const std::string& group ) const;

    /**
     * @brief Evaluate the allocation gate for `slot`. Exposed for tests and for the
     * full guard evaluator to build on.
     */
    static bool evaluateGate( const MatrixSlot& slot, const MatrixBuildOptions& opts );

   private:
    std::vector<MatrixSlot> slots_; ///< The ordered slots.
    std::unordered_map<std::string, int> index_; ///< name -> slots_ index.
};

/**
 * @brief Declarative output selection.
 *
 * `--output` carries a token list (`SystemParameters::output_keys`). Tokens are
 * separated by whitespace and/or commas. A token is one of:
 *
 *   - `all`  — every active, guard-allowed *grid* matrix (1-D amplitude/noise
 *              buffers are excluded; the caller filters active + guard);
 *   - `mat`  — the `& output`-flagged set (the default runtime set);
 *   - a declared matrix name, its on-disk `output_name`, or a glob (`*`/`?`)
 *     matching either — an explicit match always selects, even when the matrix
 *     is not `& output`-flagged;
 *   - `not <pattern>` — removes the matrices matching `<pattern>` from the set;
 *   - `scalar` / `max` — accepted, select no matrix;
 *   - `initial` — selects the startup dump (grid matrices).
 *
 * Tokens are evaluated in order, so the last matching operation wins:
 * `all not fft*` writes everything but the FFT buffers, while `not fft* all`
 * re-adds them. The two predicates differ only in which keywords apply (the
 * runtime pass ignores `initial`; the startup pass treats `mat`/`all`/`initial`
 * alike). The caller filters inactive and guard-off slots before calling them.
 *
 * `never` is the switch-off marker: it deselects everything after it, so the
 * single-token list `{ "never" }` written by `--output never` selects nothing.
 */
struct OutputToken {
    std::string pattern;  ///< Name or glob to match.
    bool exclude = false; ///< `not <pattern>`.
};

/**
 * @brief Split the raw `--output` key list into tokens (whitespace and/or comma
 * separated) and resolve the `not` prefix.
 */
std::vector<OutputToken> parseOutputTokens( const std::vector<std::string>& keys );

/** @brief True when `pattern` contains a glob metacharacter (`*` or `?`). */
bool isGlobPattern( const std::string& pattern );

/**
 * @brief True when `pattern` matches the slot's declared name or on-disk output name.
 * Literal patterns compare exactly; globs use the CLI glob matcher.
 */
bool outputPatternMatches( const MatrixSlot& slot, const std::string& pattern );

/** @brief True when `key` is a reserved `--output` keyword rather than a matrix name. */
bool isOutputKeyword( const std::string& key );

/**
 * @brief True when a *pseudo* output (`scalar`, and the `all`/`max` aliases that
 *        imply it) is selected by @p keys, honouring `not` and `never`.
 *
 * The pseudo-keywords select no matrix, so the slot predicates above cannot
 * answer for them. This is the same left-to-right evaluation over a token
 * identity instead of a slot: `all not scalar` is false, `mat` is false,
 * `scalar` is true, `{ "never" }` is false.
 */
bool selectionSelects( const std::vector<std::string>& keys, std::initializer_list<const char*> aliases );
/** @brief True when `slot` is selected by `keys` for per-step runtime output. */
bool selectedForRuntimeOutput( const MatrixSlot& slot, const std::vector<std::string>& keys );
/** @brief True when `slot` is selected by `keys` for the startup initial dump. */
bool selectedForInitialOutput( const MatrixSlot& slot, const std::vector<std::string>& keys );

} // namespace PHOENIX::System
