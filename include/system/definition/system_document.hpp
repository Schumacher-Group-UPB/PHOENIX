#pragma once

/**
 * @file system_document.hpp
 * @brief The system-file data model and the parser entry point.
 *
 * A system file declares parameters, matrices, envelope slots, guards, observables and
 * kernels. The parser turns an embedded string or an external file into an immutable,
 * fully indexed document; consumers must check `ok()` before using one.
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
 * @note Numeric parameters carry a highest-first precision union so the emitter can pick
 * per runtime ceiling; bool and string are CLI-only and never reach a kernel.
 */
enum class ScalarKind { Numeric, Bool, String };

/**
 * @brief The declared type of one parameter.
 */
struct TypeDecl {
    ScalarKind kind = ScalarKind::Numeric; ///< Declared value kind.
    std::vector<DSL::VectorType> numeric; ///< Highest-first; non-empty when Numeric.

    /**
     * @brief True when the declared kind is numeric.
     * @return [bool] true when the kind is numeric.
     */
    bool isNumeric() const { return kind == ScalarKind::Numeric; }
    /**
     * @brief The highest-precision numeric type, or Float32 when none was declared.
     * @return [DSL::VectorType] Highest-precision declared type, or Float32 when none.
     */
    DSL::VectorType primary() const {
        return numeric.empty() ? DSL::VectorType::Float32 : numeric.front();
    }
};

/**
 * @brief Matrix roles; `State` matrices are the ones the solver integrates.
 * @note Disk output is the independent `& output` flag, not a role.
 */
enum class MatrixRole { State, Input, Auxiliary };

/**
 * @brief Human-readable name of a matrix role.
 * @param[in] r [MatrixRole] Role to name.
 * @return [const char*] Lowercase role name.
 */
inline const char* matrixRoleName( MatrixRole r ) {
    switch ( r ) {
        case MatrixRole::State:     return "state";
        case MatrixRole::Input:     return "input";
        case MatrixRole::Auxiliary: return "auxiliary";
    }
    return "?";
}

/**
 * @brief Parse a matrix role name into `out`. Returns false when unrecognized.
 * @param[in] s [const std::string&] Role name.
 * @param[in,out] out [MatrixRole&] Receives the role on success.
 * @return [bool] true when the name is a known role.
 */
inline bool matrixRoleFromString( const std::string& s, MatrixRole& out ) {
    if ( s == "state" ) { out = MatrixRole::State; return true; }
    if ( s == "input" ) { out = MatrixRole::Input; return true; }
    if ( s == "auxiliary" ) { out = MatrixRole::Auxiliary; return true; }
    return false;
}

/**
 * @brief Named kernel blocks.
 */
enum class KernelKind { Compute, SsfmLinear, SsfmNonlinear, SsfmIndependent };

/**
 * @brief Human-readable name of a kernel kind.
 * @param[in] k [KernelKind] Kernel kind to name.
 * @return [const char*] Kernel kind name.
 */
inline const char* kernelKindName( KernelKind k ) {
    switch ( k ) {
        case KernelKind::Compute:        return "compute";
        case KernelKind::SsfmLinear:     return "ssfm-linear";
        case KernelKind::SsfmNonlinear:  return "ssfm-nonlinear";
        case KernelKind::SsfmIndependent:return "ssfm-independent";
    }
    return "?";
}

/**
 * @brief Layered per-matrix initialization.
 */
enum class InitKind { Default, Envelope, File, Empty, Random, Copy };

/**
 * @brief Human-readable name of an init kind.
 * @param[in] k [InitKind] Init kind to name.
 * @return [const char*] Init kind name.
 */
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

/**
 * @brief One `init` layer of a matrix declaration.
 */
struct InitLayer {
    InitKind kind = InitKind::Empty; ///< Init operation.
    std::string arg;    ///< Copy source / file path / rng flavour / default literal.
    std::string detail; ///< Reserved for future parameters.
    int line = 0;       ///< Source line.

    std::string scale; ///< Random layers only: the declared parameter scaling the regenerated noise amplitude; empty means 1.0.
};

/**
 * @brief A half-open numeric range. `inf`/`-inf` are allowed for either bound.
 */
struct Range {
    double min = 0.0;           ///< Lower bound.
    bool min_inclusive = true;  ///< True when the lower bound is inclusive.
    double max = 0.0;           ///< Upper bound.
    bool max_inclusive = false; ///< True when the upper bound is inclusive.
};

/**
 * @brief An expression AST node, shared by guards and derived formulas.
 */
struct ExprAst {
    /**
     * @brief Node kind; `text`/`op`/`children` are interpreted per kind.
     */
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

/**
 * @brief One declared parameter.
 */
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

/**
 * @brief One declared matrix.
 */
struct MatrixDecl {
    std::string name;                   ///< Matrix name.
    std::vector<DSL::VectorType> types; ///< Highest-first.
    MatrixRole role = MatrixRole::Auxiliary; ///< Declared role.
    int group_count = 1;                ///< Number of groups.
    bool output = false;                ///< True when flagged for per-step output.

    std::string file_name; ///< On-disk name for output/history, set by `& file_name <name>`; read it through fileName(). Independent of the `& output` flag.

    bool regen = false;     ///< Re-evaluate init layers per iteration.
    bool normalize = false; ///< Imaginary-time normalization target.

    bool envelope = false; ///< True when this input/auxiliary matrix is an envelope slot. @note The parser synthesizes `<name>_amp` / `<name>_amp_next` and the Int32 `n_<name>` scalar. Illegal on a `state` matrix.

    std::string default_text;                        ///< Default fill literal (`name : <types> = <literal>`).

    bool fft = false; ///< This matrix is FFT'd each scheduled FFT step. @note The parser synthesizes a child spectrum slot `<name>_fft`; `fft_mask` optionally names the k-space filter, and with no mask no buffer is allocated.
    std::optional<std::string> fft_mask;             ///< Filter mask named by `& fft mask <matrix>`.
    std::optional<std::string> fft_target;           ///< For a synthesized `<name>_fft` slot: the matrix it holds the spectrum of.

    bool error_exclude = false; ///< Excludes this state component from the adaptive-timestep error norm. @note Legal on `state` matrices only.

    std::string label; ///< GUI/output display label (optional; empty => the matrix name).

    std::optional<std::string> only_when;            ///< Guard gating allocation (implies the matrix is optional).
    std::optional<std::string> group;  ///< Grouping tag (display/normalization metadata only).
    std::vector<InitLayer> init;                     ///< Declared init layers (a `= <literal>` default first).
    int line = 0;                                    ///< Source line.

    /**
     * @brief The effective on-disk name: `file_name`, or the matrix name when none is declared.
     * @return [const std::string&] On-disk file name.
     */
    const std::string& fileName() const { return file_name.empty() ? name : file_name; }
};

/**
 * @brief One declared guard: a name bound to a boolean expression.
 */
struct GuardDecl {
    std::string name; ///< Guard name.
    ExprAst expr;     ///< Boolean expression AST.
    int line = 0;     ///< Source line.
};

/**
 * @brief One matrix binding referenced by a kernel body.
 */
struct BindingDecl {
    std::string name;       ///< Matrix name.
    bool is_output = false; ///< `out(...)` vs `in(...)`.

    bool accessor = false; ///< True for an `in(<matrix>)` / `out(<matrix>)` accessor, false for a bare matrix reference. @note The emitter binds accessors as `in_<name>` / `out_<name>` and bare references under the matrix's own name.

    int line = 0; ///< Source line.
};

/**
 * @brief One named kernel block with its verbatim Slang body and its bindings.
 */
struct KernelBlock {
    KernelKind kind = KernelKind::Compute; ///< Block kind.
    std::vector<BindingDecl> inputs;       ///< Input bindings.
    std::vector<BindingDecl> outputs;      ///< Output bindings.
    std::vector<std::string> scalars;     ///< Declared parameter names referenced by the body.
    std::vector<std::string> identifiers; ///< Every identifier in the body (declaration order).
    std::string body;                     ///< Verbatim Slang.
    int line = 0;                         ///< Source line.

    bool auto_body = false; ///< True when the block was declared as the single token `auto`. @note Only legal on `-- Kernel SSFM Nonlinear --`. The body is then synthesized from the compute body: built-in stencil calls and non-centre state reads become typed zeros, leaving the space-diagonal RHS. `body` is empty for an auto block.
};

/**
 * @brief The optional system-wide `-- Summation Hook --` block.
 */
struct SummationHook {
    std::vector<BindingDecl> bindings;    ///< Matrix bindings.
    std::vector<std::string> identifiers; ///< Every identifier in the body (declaration order).
    std::string body;                     ///< Verbatim Slang.
    int line = 0;                         ///< Source line.
};

/**
 * @brief One `-- Observables --` declaration: a named reduced scalar over a pointwise
 * real-valued expression of the system's matrices and parameters.
 * @note `key` selects where the value lands: `scalar` appends a column to `scalar.txt`,
 * `analysis` writes a CSV under `analysis/`.
 */
struct ObservableDecl {
    std::string name;       ///< Observable name (the scalar column / CSV stem).
    std::string reducer;    ///< sum | mean | max | min | absmax | field (`none` is stored as `field`).
    std::string expression; ///< Pointwise real-valued expression text (accessor/params/coords).
    std::string unit;       ///< Optional unit annotation (`& unit <u>`).
    int every = 1;          ///< Sample every Nth cadence hit (`& every <n>`; analysis key only).
    std::string key = "scalar"; ///< scalar | analysis (`& key <k>`).
    int line = 0;           ///< Source line.
};

/**
 * @brief The parsed system definition: metadata, declarations, kernels and lookups.
 */
struct SystemDocument {
    std::string name;        ///< Declared system name (the `--system` token for built-ins).
    std::string version;     ///< Declared version.
    std::string generator;   ///< Declared generator.
    std::string title;       ///< Friendly display name (`title`); empty => use the name/stem.
    std::string description; ///< Short human-readable summary (`description`).
    std::string stability_omega; ///< Pointwise nonlinear angular-frequency expression in 1/ps (`stability_omega`); empty when the system declares none.
    int stability_omega_line = 0; ///< Source line of `stability_omega`, 0 when absent.

    std::vector<ParameterDecl> params;   ///< Declared parameters.
    std::vector<MatrixDecl> matrices;    ///< Declared matrices.
    std::vector<GuardDecl> guards;       ///< Declared guards.
    std::vector<KernelBlock> kernels; ///< At most one per KernelKind.
    std::optional<SummationHook> summation; ///< The optional summation hook.
    std::vector<ObservableDecl> observables; ///< Declared `-- Observables --` entries.

    std::vector<std::string> unit_decls; ///< Raw lines of the optional `-- Units --` section, kept verbatim so the unit grammar stays in the units module.

    std::unordered_map<std::string, int> param_index;  ///< Precomputed lookups (populated by the parser; no hot-loop string hashing).
    std::unordered_map<std::string, int> matrix_index; ///< name -> matrices index.
    std::unordered_map<std::string, int> guard_index;  ///< name -> guards index.
    std::unordered_map<std::string, int> observable_index; ///< name -> observables index.

    /**
     * @brief Index of the parameter named `n`, or -1.
     * @param[in] n [const std::string&] Parameter name.
     * @return [int] Parameter index, or -1 when undeclared.
     */
    int findParameter( const std::string& n ) const {
        const auto it = param_index.find( n );
        return it == param_index.end() ? -1 : it->second;
    }
    /**
     * @brief Index of the matrix named `n`, or -1.
     * @param[in] n [const std::string&] Matrix name.
     * @return [int] Matrix index, or -1 when undeclared.
     */
    int findMatrix( const std::string& n ) const {
        const auto it = matrix_index.find( n );
        return it == matrix_index.end() ? -1 : it->second;
    }
    /**
     * @brief Index of the guard named `n`, or -1.
     * @param[in] n [const std::string&] Guard name.
     * @return [int] Guard index, or -1 when undeclared.
     */
    int findGuard( const std::string& n ) const {
        const auto it = guard_index.find( n );
        return it == guard_index.end() ? -1 : it->second;
    }
    /**
     * @brief Index of the observable named `n`, or -1.
     * @param[in] n [const std::string&] Observable name.
     * @return [int] Observable index, or -1 when undeclared.
     */
    int findObservable( const std::string& n ) const {
        const auto it = observable_index.find( n );
        return it == observable_index.end() ? -1 : it->second;
    }

    /**
     * @brief The parameter named `n`, or nullptr.
     * @param[in] n [const std::string&] Parameter name.
     * @return [const ParameterDecl*] Matching declaration, or nullptr.
     */
    const ParameterDecl* parameter( const std::string& n ) const {
        const int i = findParameter( n );
        return i < 0 ? nullptr : &params[(std::size_t)i];
    }
    /**
     * @brief The matrix named `n`, or nullptr.
     * @param[in] n [const std::string&] Matrix name.
     * @return [const MatrixDecl*] Matching declaration, or nullptr.
     */
    const MatrixDecl* matrix( const std::string& n ) const {
        const int i = findMatrix( n );
        return i < 0 ? nullptr : &matrices[(std::size_t)i];
    }
    /**
     * @brief The guard named `n`, or nullptr.
     * @param[in] n [const std::string&] Guard name.
     * @return [const GuardDecl*] Matching declaration, or nullptr.
     */
    const GuardDecl* guard( const std::string& n ) const {
        const int i = findGuard( n );
        return i < 0 ? nullptr : &guards[(std::size_t)i];
    }
    /**
     * @brief The block of the given kind, or nullptr.
     * @param[in] k [KernelKind] Kernel kind.
     * @return [const KernelBlock*] Matching block, or nullptr.
     */
    const KernelBlock* kernel( KernelKind k ) const {
        for ( const KernelBlock& b : kernels )
            if ( b.kind == k ) return &b;
        return nullptr;
    }

    /**
     * @brief All three SSFM blocks present ⇒ operator-split (SSFM) is available.
     * @return [bool] true when the linear, nonlinear and independent SSFM blocks all exist.
     */
    bool hasSsfm() const {
        return kernel( KernelKind::SsfmLinear ) != nullptr
            && kernel( KernelKind::SsfmNonlinear ) != nullptr
            && kernel( KernelKind::SsfmIndependent ) != nullptr;
    }

    /**
     * @brief Ordered indices of the `state` matrices (the components the solver integrates).
     * @return [std::vector<int>] Matrix indices in declaration order.
     */
    std::vector<int> stateMatrices() const {
        std::vector<int> out;
        for ( std::size_t i = 0; i < matrices.size(); ++i )
            if ( matrices[i].role == MatrixRole::State ) out.push_back( (int)i );
        return out;
    }

    /**
     * @brief Ordered indices of the `& envelope` matrices (the declared envelope slots).
     * @return [std::vector<int>] Matrix indices in declaration order.
     */
    std::vector<int> envelopeMatrices() const {
        std::vector<int> out;
        for ( std::size_t i = 0; i < matrices.size(); ++i )
            if ( matrices[i].envelope ) out.push_back( (int)i );
        return out;
    }

    /**
     * @brief True when `name` names an `& envelope` matrix.
     * @param[in] name [const std::string&] Matrix name.
     * @return [bool] true when the matrix is declared as an envelope.
     */
    bool isEnvelopeMatrix( const std::string& name ) const {
        const MatrixDecl* m = matrix( name );
        return m && m->envelope;
    }
};

/**
 * @brief A single parse diagnostic, with its source location.
 */
struct Diagnostic {
    int line = 0;              ///< Source line.
    int column = 0;            ///< Source column.
    std::string message;       ///< Diagnostic text.
    std::string source_line;   ///< The offending source line.
};

/**
 * @brief The result of parsing a system source.
 */
struct SystemParseResult {
    SystemDocument document;            ///< The parsed document.
    std::vector<Diagnostic> diagnostics; ///< Parse diagnostics (empty when ok).

    /**
     * @brief True when parsing produced no diagnostics.
     * @return [bool] true when @c diagnostics is empty.
     */
    bool ok() const { return diagnostics.empty(); }
};

/**
 * @brief Parses a system text into a document plus diagnostics.
 * @param[in] text [const std::string&] System definition text.
 * @param[in] source_name [const std::string&] Used in diagnostics (file path or embedded-system name).
 * @return [SystemParseResult] Parsed document and its diagnostics.
 * @note Never throws on malformed input; every problem arrives through `diagnostics`.
 */
SystemParseResult parseSystemSource( const std::string& text,
                                     const std::string& source_name = {} );

/**
 * @brief Render one diagnostic as a human-readable, line-numbered message.
 * @param[in] d [const Diagnostic&] Diagnostic to render.
 * @param[in] source_name [const std::string&] Name of the source shown in the message, typically a file path or built-in name.
 * @return [std::string] Rendered message.
 */
std::string formatDiagnostic( const Diagnostic& d, const std::string& source_name );
/**
 * @brief Render every diagnostic, one per line.
 * @param[in] ds [const std::vector<Diagnostic>&] Diagnostics to render.
 * @param[in] source_name [const std::string&] Name of the source shown in the messages.
 * @return [std::string] Rendered messages joined by newlines.
 */
std::string formatDiagnostics( const std::vector<Diagnostic>& ds, const std::string& source_name );

}

