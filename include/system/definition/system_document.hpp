#pragma once

/**
 * @file system_document.hpp
 * @brief System-file data model and parser entry point.
 *
 * A *system file* is a self-contained, DSL-like text document that declares a
 * solver's parameters, matrices, envelope slots, guards and kernels. The two
 * built-in systems (`gpscalar`/`gptetm`) are the same text embedded in the
 * binary; one parser (source/system/definition/system_parser.cpp) turns both an
 * embedded string and an external file into an immutable `SystemDocument`.
 *
 * Grammar (line-oriented; `#` and `//` start comments outside kernel bodies):
 *
 * ```
 *   -- System --                       (optional metadata)
 *   name : gpscalar
 *   version : 1
 *
 *   -- Parameters --
 *   gamma_c : float64 = 0.15 [0, inf)
 *   gamma_r : float64 = 1.0
 *   n_pulses : int32 = 1
 *   use_fft : bool = false
 *   magic_timestep : FORMULA(2.0 * pi / N)
 *
 *   -- Matrices --
 *   psi_plus : complex64 | complex32 & matrix & state & default 0.0 & fft mask filtermat_plus
 *   n_plus   : complex64 | complex32 & matrix & state & only_when GUARD_RESERVOIR & error_exclude
 *   dW       : float64 | float32 & matrix & regen & only_when GUARD_STOCHASTIC
 *   filtermat_plus : float16 & matrix & input & default 1.0
 *   pulse_plus : complex64 | complex32 & matrix & input & envelope & default 0.0
 *
 *   (There is no separate `-- Envelopes --` section: an `& envelope` on an
 *    input/auxiliary matrix is the single envelope declaration. The parser
 *    synthesizes `<name>_amp` / `<name>_amp_next` auxiliary matrices and the
 *    Int32 `n_<name>` scalar from it, and `--envelope <name> ...` populates it.
 *    `& envelope` is illegal on a `state` matrix — states are never envelopes.)
 *
 *   -- Guards --
 *   GUARD_TETM       : psi_minus not empty
 *   GUARD_RESERVOIR  : n_plus not empty or pump not empty
 *   GUARD_STOCHASTIC : dW != 0
 *
 *   -- Kernel --                       (required; the compute kernel)
 *       var wf = in(psi_plus)[i];
 *       ...
 *       out(psi_plus)[i] = result;
 *   -- Kernel SSFM Linear --           (optional; all three or none)
 *   -- Kernel SSFM Nonlinear --
 *   -- Kernel SSFM Independent --
 *   -- Summation Hook --               (optional)
 *       out(psi_plus)[i] += ...;
 * ```
 *
 * Surface rules:
 *   - Type alternatives use `|`, attributes use `&`.
 *   - Parameters declare `name : <type-list> = <default> [range | {set}]
 *     [unit <u>] [description "<text>"] [example "<cmd>"] [live] [restart]
 *     [structural]`, or the derived form `name : FORMULA(<expr>)`. The
 *     `description` text feeds `--help` / the GUI hover; `example` may repeat.
 *   - Matrix roles are `state` / `input` / `output` / `auxiliary`; `& output`
 *     additionally marks the matrix for disk output (default role becomes
 *     `output` when no state/input role is given). `& output <file>` also sets
 *     the on-disk name; the name-only `& output_name <file>` sets it without
 *     enabling per-step output (the initial-matrix dump uses it).
 *   - `& envelope` marks an input/auxiliary matrix as an envelope slot. It is
 *     mutually exclusive with `& state`. The slot name is the matrix name;
 *     `--envelope <name> ...` populates it.
 *   - `& fft` marks a non-envelope matrix as FFT'd each scheduled FFT step; the
 *     parser synthesizes a child spectrum slot `<name>_fft`. `& fft mask <m>`
 *     additionally names `<m>` as the k-space filter mask. With no mask clause,
 *     no mask buffer is ever allocated.
 *   - `& error_exclude` (state matrices only) removes the component from the
 *     adaptive-timestep error norm.
 *   - `& label "<text>"` sets the GUI display label (default: the matrix name).
 *   - `in(<matrix>)` / `out(<matrix>)` are the only way a kernel body binds a
 *     matrix, and they are legal for `state` matrices only.
 *   - Guards are boolean expressions over declared parameters, matrices and
 *     envelope slots: comparisons (`== != < <= > >=`), presence (`x empty`,
 *     `x not empty`, bare `x`), combined with `and` / `or` / `not` and
 *     parentheses.
 *
 * Diagnostics are collected (not thrown per line) so one run reports every error
 * with its line number. A result with a non-empty `diagnostics` vector is
 * invalid; consumers must check `ok()` before using the document.
 */

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::System {

/**
 * @brief What kind of value a parameter holds.
 *
 * Numeric parameters carry a highest-first precision union from the DSL catalog
 * (so the emitter can pick per runtime ceiling); bool/string are CLI-only and
 * never reach a kernel.
 */
enum class ScalarKind { Numeric, Bool, String };

/** @brief The declared type of one parameter. */
struct TypeDecl {
    ScalarKind kind = ScalarKind::Numeric; ///< Declared value kind.
    std::vector<DSL::VectorType> numeric; ///< Highest-first; non-empty when Numeric.

    /** @brief True when the declared kind is numeric. */
    bool isNumeric() const { return kind == ScalarKind::Numeric; }
    /** @brief The highest-precision numeric type, or Float32 when none was declared. */
    DSL::VectorType primary() const {
        return numeric.empty() ? DSL::VectorType::Float32 : numeric.front();
    }
};

/** @brief Matrix roles. `State` matrices are the ones the solver integrates. */
enum class MatrixRole { State, Input, Output, Auxiliary };

/** @brief Human-readable name of a matrix role. */
inline const char* matrixRoleName( MatrixRole r ) {
    switch ( r ) {
        case MatrixRole::State:     return "state";
        case MatrixRole::Input:     return "input";
        case MatrixRole::Output:    return "output";
        case MatrixRole::Auxiliary: return "auxiliary";
    }
    return "?";
}

/** @brief Parse a matrix role name into `out`. Returns false when unrecognized. */
inline bool matrixRoleFromString( const std::string& s, MatrixRole& out ) {
    if ( s == "state" ) { out = MatrixRole::State; return true; }
    if ( s == "input" ) { out = MatrixRole::Input; return true; }
    if ( s == "output" ) { out = MatrixRole::Output; return true; }
    if ( s == "auxiliary" ) { out = MatrixRole::Auxiliary; return true; }
    return false;
}

/** @brief Named kernel blocks. */
enum class KernelKind { Compute, SsfmLinear, SsfmNonlinear, SsfmIndependent };

/** @brief Human-readable name of a kernel kind. */
inline const char* kernelKindName( KernelKind k ) {
    switch ( k ) {
        case KernelKind::Compute:        return "compute";
        case KernelKind::SsfmLinear:     return "ssfm-linear";
        case KernelKind::SsfmNonlinear:  return "ssfm-nonlinear";
        case KernelKind::SsfmIndependent:return "ssfm-independent";
    }
    return "?";
}

/** @brief Layered per-matrix initialization. */
enum class InitKind { Default, Envelope, File, Empty, Random, Copy };

/** @brief Human-readable name of an init kind. */
inline const char* initKindName( InitKind k ) {
    switch ( k ) {
        case InitKind::Default:  return "default";
        case InitKind::Envelope: return "envelope";
        case InitKind::File:     return "file";
        case InitKind::Empty:    return "empty";
        case InitKind::Random:   return "random";
        case InitKind::Copy:     return "copy";
    }
    return "?";
}

/** @brief One `init` layer of a matrix declaration. */
struct InitLayer {
    InitKind kind = InitKind::Empty; ///< Init operation.
    std::string arg;    ///< Copy source / file path / rng flavour / default literal.
    std::string detail; ///< Reserved for future parameters.
    int line = 0;       ///< Source line.
};

/** @brief A half-open numeric range. `inf`/`-inf` are allowed for either bound. */
struct Range {
    double min = 0.0;           ///< Lower bound.
    bool min_inclusive = true;  ///< True when the lower bound is inclusive.
    double max = 0.0;           ///< Upper bound.
    bool max_inclusive = false; ///< True when the upper bound is inclusive.
};

/** @brief An expression AST node, shared by guards and derived formulas. */
struct ExprAst {
    /** @brief Node kind; `text`/`op`/`children` are interpreted per kind. */
    enum class Kind {
        Number,     ///< text = literal
        Identifier, ///< text = name
        Unary,      ///< op = "not" | "-" | "+"; children = {operand}
        Binary,     ///< op = "and"/"or"/"+"/.../"=="; children = {lhs, rhs}
        Call,       ///< text = function name; children = args
        Empty,      ///< text = symbol; `x empty`
        NotEmpty,   ///< text = symbol; `x not empty`
        Present,    ///< text = symbol; bare truthy identifier
    };
    Kind kind = Kind::Number;      ///< Node kind.
    std::string text;              ///< Literal / name / function / symbol, per kind.
    std::string op;                ///< Operator, per kind.
    std::vector<ExprAst> children; ///< Operands / arguments, per kind.
    int line = 0;                  ///< Source line.
};

/** @brief One declared parameter. */
struct ParameterDecl {
    std::string name;                  ///< Parameter name.
    TypeDecl type;                     ///< Declared type.
    std::string default_text;          ///< Default literal.
    std::optional<Range> range;        ///< Declared numeric range, if any.
    std::vector<std::string> set;      ///< Non-empty when declared `{a, b, c}`.
    std::string unit;                  ///< Physical unit.
    std::string description;           ///< Human help text (`description "..."`).
    std::vector<std::string> examples; ///< Example invocations (`example "..."`), repeatable.
    std::optional<ExprAst> derived_formula; ///< Derived-formula AST, when declared `FORMULA(...)`.
    bool live = false;                 ///< Runtime-updatable.
    bool restart = false;              ///< Requires a restart to apply.
    bool structural = false;           ///< Fixed at startup.
    int line = 0;                      ///< Source line.
};

/** @brief One declared matrix. */
struct MatrixDecl {
    std::string name;                   ///< Matrix name.
    std::vector<DSL::VectorType> types; ///< Highest-first.
    MatrixRole role = MatrixRole::Auxiliary; ///< Declared role.
    int group_count = 1;                ///< Number of groups.
    bool output = false;                ///< True when flagged for per-step output.

    /**
     * @brief On-disk name for output/history. Empty => the matrix name is used. Set by
     * `& output <file>` (runtime output + name) or the name-only
     * `& output_name <file>` (naming without enabling per-step output, e.g. an
     * input envelope dumped only at initialization).
     */
    std::string output_name;

    bool optional = false;  ///< True when the matrix may be absent.
    bool regen = false;     ///< Re-evaluate init layers per iteration.
    bool normalize = false; ///< Imaginary-time normalization target.

    /**
     * @brief True when this input/auxiliary matrix is an envelope slot. The slot name
     * is the matrix name; the parser synthesizes `<name>_amp` / `<name>_amp_next`
     * and the Int32 `n_<name>` scalar. Illegal on a `state` matrix.
     */
    bool envelope = false;

    std::string default_text;                        ///< Default fill literal.

    /**
     * @brief This matrix is FFT'd each scheduled FFT step. The parser synthesizes
     * a child spectrum slot `<name>_fft`; `fft_mask` optionally names a declared
     * matrix used as the k-space filter mask. With no mask, no mask buffer is
     * ever allocated.
     */
    bool fft = false;
    std::optional<std::string> fft_mask;             ///< Filter mask named by `& fft mask <matrix>`.
    std::optional<std::string> fft_target;           ///< For a synthesized `<name>_fft` slot: the matrix it holds the spectrum of.

    /**
     * @brief Excludes this state component from the adaptive-timestep error norm
     * (e.g. a reservoir that is advanced but not part of the error estimate).
     * Legal on `state` matrices only.
     */
    bool error_exclude = false;

    /** @brief GUI/output display label (optional; empty => the matrix name). */
    std::string label;

    std::optional<std::string> only_when;            ///< Guard gating allocation.
    std::optional<std::string> group;  ///< Grouping tag (display/normalization metadata only).
    std::vector<InitLayer> init;                     ///< Declared init layers.
    int line = 0;                                    ///< Source line.
};

/** @brief One declared guard: a name bound to a boolean expression. */
struct GuardDecl {
    std::string name; ///< Guard name.
    ExprAst expr;     ///< Boolean expression AST.
    int line = 0;     ///< Source line.
};

/** @brief One matrix binding referenced by a kernel body. */
struct BindingDecl {
    std::string name;       ///< Matrix name.
    bool is_output = false; ///< `out(...)` vs `in(...)`.

    /**
     * @brief True for an `in(<matrix>)` / `out(<matrix>)` accessor, false for a bare
     * matrix reference (an auxiliary/input matrix named directly in the body).
     * The emitter binds accessors as `in_<name>` / `out_<name>` and bare
     * references under the matrix's own name.
     */
    bool accessor = false;

    int line = 0; ///< Source line.
};

/** @brief One named kernel block with its verbatim Slang body and its bindings. */
struct KernelBlock {
    KernelKind kind = KernelKind::Compute; ///< Block kind.
    std::vector<BindingDecl> inputs;       ///< Input bindings.
    std::vector<BindingDecl> outputs;      ///< Output bindings.
    std::vector<std::string> scalars;     ///< Declared parameter names referenced by the body.
    std::vector<std::string> identifiers; ///< Every identifier in the body (declaration order).
    std::string body;                     ///< Verbatim Slang.
    int line = 0;                         ///< Source line.
};

/** @brief The optional system-wide `-- Summation Hook --` block. */
struct SummationHook {
    std::vector<BindingDecl> bindings;    ///< Matrix bindings.
    std::vector<std::string> identifiers; ///< Every identifier in the body (declaration order).
    std::string body;                     ///< Verbatim Slang.
    int line = 0;                         ///< Source line.
};

/**
 * @brief One `-- Observables --` declaration (M6.2).
 *
 * A named reduced scalar over a pointwise real-valued expression of the system's
 * matrices/parameters, evaluated each cadence. The plan's intent is a device
 * reduction; the implementation evaluates on the host through the same
 * AnalysisEngine/MatrixSource path the matrix-stats fallback uses, so the
 * feature needs no new kernel family. `key` selects where the value lands:
 * `scalar` appends a column to `scalar.txt`, `analysis` writes a CSV under
 * `analysis/`.
 */
struct ObservableDecl {
    std::string name;       ///< Observable name (the scalar column / CSV stem).
    std::string reducer;    ///< sum | mean | max | min | absmax.
    std::string expression; ///< Pointwise real-valued expression text (accessor/params/coords).
    std::string unit;       ///< Optional unit annotation.
    int every = 1;          ///< Sample every Nth cadence hit (analysis key only).
    std::string key = "scalar"; ///< scalar | analysis.
    int line = 0;           ///< Source line.
};

/** @brief The parsed system definition: metadata, declarations, kernels and lookups. */
struct SystemDocument {
    std::string name;      ///< Declared system name.
    std::string version;   ///< Declared version.
    std::string generator; ///< Declared generator.

    std::vector<ParameterDecl> params;   ///< Declared parameters.
    std::vector<MatrixDecl> matrices;    ///< Declared matrices.
    std::vector<GuardDecl> guards;       ///< Declared guards.
    std::vector<KernelBlock> kernels; ///< At most one per KernelKind.
    std::optional<SummationHook> summation; ///< The optional summation hook.
    std::vector<ObservableDecl> observables; ///< Declared `-- Observables --` entries.

    /** @brief Precomputed lookups (populated by the parser; no hot-loop string hashing). */
    std::unordered_map<std::string, int> param_index;  ///< name -> params index.
    std::unordered_map<std::string, int> matrix_index; ///< name -> matrices index.
    std::unordered_map<std::string, int> guard_index;  ///< name -> guards index.
    std::unordered_map<std::string, int> observable_index; ///< name -> observables index.

    /** @brief Index of the parameter named `n`, or -1. */
    int findParameter( const std::string& n ) const {
        const auto it = param_index.find( n );
        return it == param_index.end() ? -1 : it->second;
    }
    /** @brief Index of the matrix named `n`, or -1. */
    int findMatrix( const std::string& n ) const {
        const auto it = matrix_index.find( n );
        return it == matrix_index.end() ? -1 : it->second;
    }
    /** @brief Index of the guard named `n`, or -1. */
    int findGuard( const std::string& n ) const {
        const auto it = guard_index.find( n );
        return it == guard_index.end() ? -1 : it->second;
    }
    /** @brief Index of the observable named `n`, or -1. */
    int findObservable( const std::string& n ) const {
        const auto it = observable_index.find( n );
        return it == observable_index.end() ? -1 : it->second;
    }

    /** @brief The parameter named `n`, or nullptr. */
    const ParameterDecl* parameter( const std::string& n ) const {
        const int i = findParameter( n );
        return i < 0 ? nullptr : &params[(std::size_t)i];
    }
    /** @brief The matrix named `n`, or nullptr. */
    const MatrixDecl* matrix( const std::string& n ) const {
        const int i = findMatrix( n );
        return i < 0 ? nullptr : &matrices[(std::size_t)i];
    }
    /** @brief The guard named `n`, or nullptr. */
    const GuardDecl* guard( const std::string& n ) const {
        const int i = findGuard( n );
        return i < 0 ? nullptr : &guards[(std::size_t)i];
    }
    /** @brief The block of the given kind, or nullptr. */
    const KernelBlock* kernel( KernelKind k ) const {
        for ( const KernelBlock& b : kernels )
            if ( b.kind == k ) return &b;
        return nullptr;
    }

    /** @brief All three SSFM blocks present ⇒ operator-split (SSFM) is available. */
    bool hasSsfm() const {
        return kernel( KernelKind::SsfmLinear ) != nullptr
            && kernel( KernelKind::SsfmNonlinear ) != nullptr
            && kernel( KernelKind::SsfmIndependent ) != nullptr;
    }

    /** @brief Ordered indices of the `state` matrices (the components the solver integrates). */
    std::vector<int> stateMatrices() const {
        std::vector<int> out;
        for ( std::size_t i = 0; i < matrices.size(); ++i )
            if ( matrices[i].role == MatrixRole::State ) out.push_back( (int)i );
        return out;
    }

    /** @brief Ordered indices of the `& envelope` matrices (the declared envelope slots). */
    std::vector<int> envelopeMatrices() const {
        std::vector<int> out;
        for ( std::size_t i = 0; i < matrices.size(); ++i )
            if ( matrices[i].envelope ) out.push_back( (int)i );
        return out;
    }

    /** @brief True when `name` names an `& envelope` matrix. */
    bool isEnvelopeMatrix( const std::string& name ) const {
        const MatrixDecl* m = matrix( name );
        return m && m->envelope;
    }
};

/** @brief A single parse diagnostic, with its source location. */
struct Diagnostic {
    int line = 0;              ///< Source line.
    int column = 0;            ///< Source column.
    std::string message;       ///< Diagnostic text.
    std::string source_line;   ///< The offending source line.
};

/** @brief The result of parsing a system source. */
struct SystemParseResult {
    SystemDocument document;            ///< The parsed document.
    std::vector<Diagnostic> diagnostics; ///< Parse diagnostics (empty when ok).

    /** @brief True when parsing produced no diagnostics. */
    bool ok() const { return diagnostics.empty(); }
};

/**
 * @brief Parse a system-file text.
 *
 * `source_name` is used in diagnostics (file path or embedded-system name).
 * Never throws on malformed input; every problem is reported through
 * `diagnostics`.
 */
SystemParseResult parseSystemSource( const std::string& text,
                                     const std::string& source_name = {} );

/** @brief Render one diagnostic as a human-readable, line-numbered message. */
std::string formatDiagnostic( const Diagnostic& d, const std::string& source_name );
/** @brief Render every diagnostic, one per line. */
std::string formatDiagnostics( const std::vector<Diagnostic>& ds, const std::string& source_name );

} // namespace PHOENIX::System
