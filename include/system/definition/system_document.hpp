#pragma once

/**
 * @file system_document.hpp
 * @brief System-file data model and parser entry point.
 *
 * A *system file* is a self-contained, DSL-like text document that declares a
 * solver's parameters, matrices, envelope slots, guards and kernels. The
 * built-in systems (`gpscalar`, `gptetm`, `nlse2d`; systems/*.system) are the
 * same text embedded in the binary; one parser
 * (source/system/definition/system_parser.cpp) turns both an embedded string
 * and an external file into an immutable `SystemDocument`.
 *
 * Grammar (v2, line-oriented):
 *
 * ```
 *   -- System --                       (optional metadata)
 *   name        : gpscalar
 *   version     : 1
 *   title       : Gross-Pitaevskii scalar
 *   description : "One complex wavefunction plus a reservoir."
 *
 *   -- Parameters --
 *   gamma_c  : float64 | float32 = 0.15 & range [0, inf) & unit ps^-1 & live
 *            & description "Cavity photon loss rate."
 *   n_pulses : int32 = 1 & set {1, 2, 4}
 *   use_fft  : bool = false
 *   omega    : float64 | float32 = FORMULA(2.0 * pi / N_c)
 *   minus_i_over_h : complex64 | complex32 = FORMULA(minus_i / h_bar_s)
 *
 *   -- Matrices --
 *   psi_plus : complex64 | complex32 = 0.0 & state & output & fft mask mask_plus
 *   n_plus   : complex64 | complex32 = 0.0 & state & error_exclude
 *            & only_when GUARD_RESERVOIR
 *   dW       : complex64 | complex32 & auxiliary & regen & only_when GUARD_STOCHASTIC
 *            & init random gaussian scale amp
 *   mask_plus  : float64 | float32 | float16 = 1.0 & input & envelope
 *   pulse_plus : complex64 | complex32 = 0.0 & input & envelope & file_name pulse
 *
 *   -- Guards --
 *   GUARD_RESERVOIR  : n_plus not empty or pump not empty
 *   GUARD_STOCHASTIC : amp > 0.0
 *
 *   -- Observables --                  (optional)
 *   norm : sum cabs2(in(psi_plus)) & unit 1 & key analysis & every 2
 *
 *   -- Units --                        (optional; SI grammar is hardcoded)
 *   length : mum                       (internal/base unit for a dimension)
 *   time   : ps
 *   energy : eV
 *   lattice = 2 mum                    (custom unit: name = factor ref)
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
 * Declarations (`-- Parameters --` and `-- Matrices --` share one form):
 *
 * ```
 *   <name> : <type> { | <type> } [ = <literal> | = FORMULA(<expr>) ] { & <attribute> [<args>] }
 * ```
 *
 *   - Type alternatives use `|` (highest precision first), attributes use `&`.
 *     The attribute tail is split on `&` outside quotes and outside `( )`,
 *     `[ ]` and `{ }`, so a quoted description may contain `&`.
 *   - A line whose first non-blank character is `&` continues the previous
 *     declaration of the same section; a blank or comment line ends it.
 *   - Comments outside kernel and hook bodies are `//` only (full-line or
 *     trailing; a `//` inside a quoted string is kept). `#` is reserved for the
 *     kernel preprocessor, so a `#` line outside a body is an error. Kernel and
 *     Summation Hook bodies are verbatim Slang.
 *   - Removed v1 forms (`& matrix`, `& default <v>`, `& optional`,
 *     `& output <file>`, `& output_name`, the untyped `name : FORMULA(...)`,
 *     space-separated parameter/observable attributes, `desc`/`examples`, `#`
 *     comments) are rejected with a diagnostic naming the replacement.
 *
 * Parameter attributes: `& range [a, b)` (any bracket pair; `inf` allowed),
 * `& set {a, b}`, `& unit <u>`, `& description "<text>"` (feeds `--help` / the
 * GUI hover), `& example "<cmd>"` (repeatable), and at most one of `& live` /
 * `& restart` / `& structural`.
 *   - A base parameter needs `= <literal>`. Complex types are allowed for
 *     derived parameters only.
 *   - `= FORMULA(<expr>)` declares a derived parameter; it needs a numeric type
 *     and takes no range or set. A formula may reference the built-in scalars
 *     (builtin_scalars.hpp: grid geometry such as `dx` / `dV`, `pi`,
 *     `imag_unit` / `minus_i` / `half_i`, and the fixed SI constants `h_bar`,
 *     `m_e`, `e_e`) except the time-varying `t` / `dt` / `t_max` / `w`, and
 *     parameters declared EARLIER; formulas evaluate in declaration order at
 *     setup and after every edit, never per step. A parameter may not shadow a
 *     built-in. `dt_default` is reserved: when declared it is the default
 *     timestep (else 0.5 * dx * dy).
 *
 * Matrix attributes:
 *   - exactly one role: `& state` (integrated by the solver), `& input` or
 *     `& auxiliary`.
 *   - flags: `& output` (per-step disk output), `& envelope` (an input/auxiliary
 *     envelope slot; illegal on a state), `& normalize`, `& error_exclude`
 *     (state only: left out of the adaptive error norm), `& regen`.
 *   - `& file_name <name>`: the on-disk name (default: the matrix name).
 *   - `& fft` / `& fft mask <matrix>`: FFT'd each scheduled FFT step; the parser
 *     synthesizes the spectrum slot `<name>_fft`, and `mask` names the k-space
 *     filter. Without a mask no mask buffer is allocated.
 *   - `& label "<text>"` (GUI label), `& group <tag>`, `& count <n>` (group
 *     count), `& only_when <guard>` (allocated only when the guard holds).
 *   - `& init envelope <m>` | `& init file "<path>"` | `& init copy <m>` |
 *     `& init random <flavour> [scale <param>]` | `& init empty` (repeatable,
 *     layered). `scale` names the parameter scaling a `& regen` noise field.
 *   - `= <literal>` after the type is the fill default; it becomes the first
 *     (`default`) init layer.
 *   - An `& envelope` matrix IS the envelope slot: the parser synthesizes
 *     `<name>_amp` / `<name>_amp_next` and the Int32 `n_<name>` scalar, and
 *     `--envelope <name> ...` populates it.
 *
 * Other sections:
 *   - `-- System --` lines are `key : value` (name / version / generator, plus the
 *     optional GUI metadata title / description).
 *   - Guards are `NAME : <boolean expr>` over declared parameters, matrices and
 *     envelope slots: comparisons (`== != < <= > >=`), presence (`x empty`,
 *     `x not empty`, bare `x`), combined with `and` / `or` / `not` and
 *     parentheses.
 *   - Observables are `<name> : <reducer> <expression>` with `& unit <u>`,
 *     `& every <n>` and `& key scalar|analysis`. A trailing `//` comment is
 *     allowed.
 *   - `-- Units --` lines are `<dimension> : <unit>` (base/internal unit per
 *     dimension) or `<name> = <factor> <unit-expr>` (custom unit). The SI unit
 *     grammar is hardcoded; the section only selects/extends it.
 *   - `in(<matrix>)` / `out(<matrix>)` are the only way a kernel body binds a
 *     matrix, and they are legal for `state` matrices only.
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

/**
 * @brief Matrix roles. `State` matrices are the ones the solver integrates.
 *
 * Disk output is the independent `& output` flag (MatrixDecl::output), not a role.
 */
enum class MatrixRole { State, Input, Auxiliary };

/** @brief Human-readable name of a matrix role. */
inline const char* matrixRoleName( MatrixRole r ) {
    switch ( r ) {
        case MatrixRole::State:     return "state";
        case MatrixRole::Input:     return "input";
        case MatrixRole::Auxiliary: return "auxiliary";
    }
    return "?";
}

/** @brief Parse a matrix role name into `out`. Returns false when unrecognized. */
inline bool matrixRoleFromString( const std::string& s, MatrixRole& out ) {
    if ( s == "state" ) { out = MatrixRole::State; return true; }
    if ( s == "input" ) { out = MatrixRole::Input; return true; }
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

    /**
     * @brief Random layers only: the declared parameter scaling the regenerated
     * noise amplitude (`& init random <flavour> scale <param>`); empty => 1.0.
     */
    std::string scale;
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
    std::string description;           ///< Human help text (`& description "..."`).
    std::vector<std::string> examples; ///< Example invocations (`& example "..."`), repeatable.
    std::optional<ExprAst> derived_formula; ///< Derived-formula AST, when declared `FORMULA(...)`.
    bool live = false;                 ///< Runtime-updatable (`& live`).
    bool restart = false;              ///< Requires a restart to apply (`& restart`).
    bool structural = false;           ///< Fixed at startup (`& structural`). At most one of the three is set.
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
     * @brief On-disk name for output/history, set by `& file_name <name>`. Empty =>
     * the matrix name is used; read it through fileName(). Independent of the
     * `& output` flag (an input envelope dumped only at initialization still
     * uses it).
     */
    std::string file_name;

    bool regen = false;     ///< Re-evaluate init layers per iteration.
    bool normalize = false; ///< Imaginary-time normalization target.

    /**
     * @brief True when this input/auxiliary matrix is an envelope slot. The slot name
     * is the matrix name; the parser synthesizes `<name>_amp` / `<name>_amp_next`
     * and the Int32 `n_<name>` scalar. Illegal on a `state` matrix.
     */
    bool envelope = false;

    std::string default_text;                        ///< Default fill literal (`name : <types> = <literal>`).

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

    std::optional<std::string> only_when;            ///< Guard gating allocation (implies the matrix is optional).
    std::optional<std::string> group;  ///< Grouping tag (display/normalization metadata only).
    std::vector<InitLayer> init;                     ///< Declared init layers (a `= <literal>` default first).
    int line = 0;                                    ///< Source line.

    /** @brief The effective on-disk name: `file_name`, or the matrix name when none is declared. */
    const std::string& fileName() const { return file_name.empty() ? name : file_name; }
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

    /**
     * @brief True when the block was declared as the single token `auto`.
     *
     * Only legal on `-- Kernel SSFM Nonlinear --`. The body is then synthesized
     * by the kernel-binding bridge from the `-- Kernel --` (compute) body: every
     * built-in stencil call and every non-centre state read is replaced by a
     * typed zero, leaving the space-diagonal RHS, which the generated body
     * exponentiates (wavefunctions) or Euler-steps (reservoir components).
     * `body` is empty for an auto block.
     */
    bool auto_body = false;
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
    std::string unit;       ///< Optional unit annotation (`& unit <u>`).
    int every = 1;          ///< Sample every Nth cadence hit (`& every <n>`; analysis key only).
    std::string key = "scalar"; ///< scalar | analysis (`& key <k>`).
    int line = 0;           ///< Source line.
};

/** @brief The parsed system definition: metadata, declarations, kernels and lookups. */
struct SystemDocument {
    std::string name;        ///< Declared system name (the `--system` token for built-ins).
    std::string version;     ///< Declared version.
    std::string generator;   ///< Declared generator.
    std::string title;       ///< Friendly display name (`title`); empty => use the name/stem.
    std::string description; ///< Short human-readable summary (`description`).

    std::vector<ParameterDecl> params;   ///< Declared parameters.
    std::vector<MatrixDecl> matrices;    ///< Declared matrices.
    std::vector<GuardDecl> guards;       ///< Declared guards.
    std::vector<KernelBlock> kernels; ///< At most one per KernelKind.
    std::optional<SummationHook> summation; ///< The optional summation hook.
    std::vector<ObservableDecl> observables; ///< Declared `-- Observables --` entries.

    /**
     * @brief Raw lines of the optional `-- Units --` section.
     *
     * Each line is either `<dimension> : <unit>` (set the internal/base unit for
     * a dimension) or `<name> = <factor> <unit-expr>` (define a custom unit).
     * Kept verbatim (just trimmed) so the unit grammar lives in system/units.cpp;
     * the run's PHOENIX::Units::UnitSystem is built from this list at startup.
     */
    std::vector<std::string> unit_decls;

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
