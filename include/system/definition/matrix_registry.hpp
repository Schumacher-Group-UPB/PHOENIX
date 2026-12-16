#pragma once

/**
 * @file matrix_registry.hpp
 * @brief The declared matrix registry.
 *
 * Turns a document's matrix declarations into an ordered `MatrixSlot` list with the
 * precomputed lookups every consumer needs: the state component order, each slot's init
 * layers, and the `only_when` allocation gate.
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
 * @note Group counts come from the envelope sizes at run time; the geometry and guards
 * drive the allocation gate.
 */
struct MatrixBuildOptions {
    Type::uint32 N_c = 0; ///< Grid columns.
    Type::uint32 N_r = 0; ///< Grid rows.
    DSL::PrecisionCeiling ceiling = DSL::PrecisionCeiling::FP32; ///< Device precision ceiling.

    std::map<std::string, int> envelope_groups; ///< Per-`& envelope`-matrix group counts, from the envelope sizes. A name absent from the map resolves to 0 groups.

    std::map<std::string, int> guards; ///< The evaluated guard map (`name -> 0|1`). When a slot's `only_when` names a guard present here, that value decides allocation; otherwise the fallback mapping is used.
};

/**
 * @brief One declared matrix, resolved.
 */
struct MatrixSlot {
    std::string name;                   ///< Matrix name.
    MatrixRole role = MatrixRole::Auxiliary; ///< Declared role.
    std::vector<DSL::VectorType> types; ///< Highest-first.
    int group_count = 1;                ///< Number of groups.
    bool output = false;                ///< True when flagged for per-step output.

    std::string output_name; ///< On-disk output name; never empty, resolving to the matrix name when the declaration gives no `& file_name`.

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
    bool init_source = false; ///< A state's `& init envelope <slot>` / `& init copy <slot>` source. Such a slot feeds a state's initial-condition host vector and owns no grid matrix.
    std::string label;                  ///< GUI display label (empty => matrix name).

    std::optional<std::string> only_when;     ///< Guard gating allocation.
    std::optional<std::string> group;         ///< Grouping tag (metadata only).

    std::vector<InitLayer> init; ///< Matrix-declared init layers. Envelopes are their own matrices, so no envelope layers are synthesized here.

    bool complex_family = true; ///< Element family, from the declared type union.
    bool active = true;         ///< Allocation gate result.

    bool grid = true; ///< A grid matrix owns an `N_c x N_r` buffer; the 1-D temporal-amplitude buffers are excluded, which is why they never match the `all` token.

    int line = 0; ///< Source line of the declaration.
};

/**
 * @brief The ordered set of matrices declared by a document, with precomputed
 *        name lookups and allocation-gate results.
 */
class MatrixRegistry {
   public:
    /**
     * @brief Default constructor.
     */
    MatrixRegistry() = default;

    /**
     * @brief Build the ordered slot list from `doc` + `opts`. Idempotent: rebuilding
     * clears the previous state.
     * @param[in] doc [const SystemDocument&] System document declaring the matrices.
     * @param[in] opts [const MatrixBuildOptions&] Grid size, precision ceiling, envelope group counts and evaluated guards.
     */
    void build( const SystemDocument& doc, const MatrixBuildOptions& opts );

    /**
     * @brief The ordered slots.
     * @return [const std::vector<MatrixSlot>&] Slots in declaration order.
     */
    const std::vector<MatrixSlot>& slots() const { return slots_; }
    /**
     * @brief True when no slots were built.
     * @return [bool] true when the registry has no slots.
     */
    bool empty() const { return slots_.empty(); }
    /**
     * @brief Number of slots.
     * @return [std::size_t] Slot count.
     */
    std::size_t size() const { return slots_.size(); }

    /**
     * @brief Index of the slot named `name`, or -1.
     * @param[in] name [const std::string&] Matrix name.
     * @return [int] Slot index, or -1 when no slot has that name.
     */
    int find( const std::string& name ) const {
        const auto it = index_.find( name );
        return it == index_.end() ? -1 : it->second;
    }
    /**
     * @brief True when a slot named `name` exists.
     * @param[in] name [const std::string&] Matrix name.
     * @return [bool] true when the slot exists.
     */
    bool contains( const std::string& name ) const { return find( name ) >= 0; }

    /**
     * @brief The slot named `name`, or nullptr.
     * @param[in] name [const std::string&] Matrix name.
     * @return [const MatrixSlot*] Matching slot, or nullptr.
     */
    const MatrixSlot* slot( const std::string& name ) const {
        const int i = find( name );
        return i < 0 ? nullptr : &slots_[(std::size_t)i];
    }
    /**
     * @brief The slot at `index`.
     * @param[in] index [std::size_t] Zero-based slot index; must be below size().
     * @return [const MatrixSlot&] Slot at that index.
     */
    const MatrixSlot& slot( std::size_t index ) const { return slots_[index]; }

    /**
     * @brief Ordered indices of the `state` matrices (the components the solver
     * integrates).
     * @return [std::vector<int>] Slot indices of the state matrices in declaration order.
     */
    std::vector<int> stateComponents() const;
    /**
     * @brief The ordered state component indices whose `group` tag equals `group`
     * (empty when no state slot carries that tag).
     * @param[in] group [const std::string&] Group tag to match.
     * @return [std::vector<int>] Slot indices of the matching state matrices in declaration order.
     */
    std::vector<int> stateComponentsInGroup( const std::string& group ) const;

    /**
     * @brief Evaluate the allocation gate for `slot`. Exposed for tests and for the
     * full guard evaluator to build on.
     * The evaluated guard map is the single source of truth, so a gate is decided by
     * its boolean expression and never by a hard-coded guard name. A guard the
     * caller did not evaluate (the registry unit test) leaves the slot active rather
     * than silently dropping it.
     * @param[in] slot [const MatrixSlot&] Slot whose `only_when` gate is evaluated.
     * @param[in] opts [const MatrixBuildOptions&] Guard map supplying the gate's boolean value.
     * @return [bool] true when the slot is to be allocated.
     */
    static bool evaluateGate( const MatrixSlot& slot, const MatrixBuildOptions& opts );

   private:
    std::vector<MatrixSlot> slots_; ///< The ordered slots.
    std::unordered_map<std::string, int> index_; ///< name -> slots_ index.
};

/**
 * @brief Declarative output selection: one `--output` token.
 * @note Tokens are evaluated in order, so the last matching operation wins; `never`
 * deselects everything after it, and the single-token list `{ "never" }` selects nothing.
 */
struct OutputToken {
    std::string pattern;  ///< Name or glob to match.
    bool exclude = false; ///< `not <pattern>`.
};

/**
 * @brief Split the raw `--output` key list into tokens (whitespace and/or comma
 * separated) and resolve the `not` prefix.
 * @param[in] keys [const std::vector<std::string>&] Raw `--output` keys.
 * @return [std::vector<OutputToken>] Tokens in order, with the `not` prefix resolved into `exclude`.
 */
std::vector<OutputToken> parseOutputTokens( const std::vector<std::string>& keys );

/**
 * @brief True when `pattern` contains a glob metacharacter (`*` or `?`).
 * @param[in] pattern [const std::string&] Candidate pattern.
 * @return [bool] true when the pattern contains `*` or `?`.
 */
bool isGlobPattern( const std::string& pattern );

/**
 * @brief True when `pattern` matches the slot's declared name or on-disk output name.
 * Literal patterns compare exactly; globs use the CLI glob matcher.
 * A glob without a leading wildcard also matches a whole `_`-delimited segment,
 * so `fft*` reaches the synthesized `psi_fft`. The shared CLIO::globMatch stays
 * anchored because `--help` and the benchmark filters depend on that; the
 * segment rule is an output-selection rule only.
 * @param[in] slot [const MatrixSlot&] Slot whose names are matched.
 * @param[in] pattern [const std::string&] Literal name or glob.
 * @return [bool] true when the pattern matches the slot's name or output name.
 */
bool outputPatternMatches( const MatrixSlot& slot, const std::string& pattern );

/**
 * @brief True when `key` is a reserved `--output` keyword rather than a matrix name.
 * @param[in] key [const std::string&] Candidate key.
 * @return [bool] true when the key is a reserved keyword.
 */
bool isOutputKeyword( const std::string& key );

/**
 * @brief True when a pseudo output (`scalar`, and the `all`/`max` aliases that imply it)
 * is selected by @p keys, honouring `not` and `never`.
 * @param[in] keys [const std::vector<std::string>&] Raw `--output` keys, evaluated left to right.
 * @param[in] aliases [std::initializer_list<const char*>] Pseudo-output keywords that count as selecting it.
 * @return [bool] true when the final matching token selects the pseudo output.
 * @note These keywords select no matrix, so the slot predicates cannot answer for them;
 * this is the same left-to-right evaluation over a token identity instead.
 */
bool selectionSelects( const std::vector<std::string>& keys, std::initializer_list<const char*> aliases );
/**
 * @brief True when @p slot is selected by @p keys for per-step runtime output.
 * @param[in] slot [const MatrixSlot&] Slot to test.
 * @param[in] keys [const std::vector<std::string>&] Raw `--output` keys.
 * @return [bool] true when the slot is selected for per-step output.
 */
bool selectedForRuntimeOutput( const MatrixSlot& slot, const std::vector<std::string>& keys );
/**
 * @brief True when @p slot is selected by @p keys for the startup initial dump.
 * @param[in] slot [const MatrixSlot&] Slot to test.
 * @param[in] keys [const std::vector<std::string>&] Raw `--output` keys.
 * @return [bool] true when the slot is selected for the initial dump.
 */
bool selectedForInitialOutput( const MatrixSlot& slot, const std::vector<std::string>& keys );

}

