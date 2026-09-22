#pragma once

// C1 system-file data model + parser entry point (subplan 01).
//
// A *system file* is a self-contained, DSL-like text document that declares a
// solver's parameters, matrices, envelope slots, guards and kernels. The two
// built-in systems (`gpscalar`/`gptetm`) are the same text embedded in the
// binary; one parser (source/system/definition/system_parser.cpp) turns both an
// embedded string and an external file into an immutable `SystemDocument`.
//
// Grammar (line-oriented; `#` and `//` start comments outside kernel bodies):
//
//   -- System --                       (optional metadata)
//   name : gpscalar
//   version : 1
//
//   -- Parameters --
//   gamma_c : float64 = 0.15 [0, inf)
//   gamma_r : float64 = 1.0
//   n_pulses : int32 = 1
//   use_fft : bool = false
//   magic_timestep : FORMULA(2.0 * pi / N)
//
//   -- Matrices --
//   psi_plus : complex64 | complex32 & matrix & state & default 0.0
//   n_plus   : complex64 | complex32 & matrix & state & only_when GUARD_RESERVOIR
//   dW       : float64 | float32 & matrix & regen & only_when GUARD_STOCHASTIC
//   filtermat_plus : float16 & matrix & input & default 1.0 & fft filter_by filtermat_plus
//   pulse_plus : complex64 | complex32 & matrix & input & envelope & default 0.0
//
//   (There is no separate `-- Envelopes --` section: an `& envelope` on an
//    input/auxiliary matrix is the single envelope declaration. The parser
//    synthesizes `<name>_amp` / `<name>_amp_next` auxiliary matrices and the
//    Int32 `n_<name>` scalar from it, and `--envelope <name> ...` populates it.
//    `& envelope` is illegal on a `state` matrix — states are never envelopes.)
//
//   -- Guards --
//   GUARD_TETM       : psi_minus not empty
//   GUARD_RESERVOIR  : n_plus not empty or pump not empty
//   GUARD_STOCHASTIC : dW != 0
//
//   -- Kernel --                       (required; the compute kernel)
//       var wf = in(psi_plus)[i];
//       ...
//       out(psi_plus)[i] = result;
//   -- Kernel SSFM Linear --           (optional; all three or none)
//   -- Kernel SSFM Nonlinear --
//   -- Kernel SSFM Independent --
//   -- Summation Hook --               (optional)
//       out(psi_plus)[i] += ...;
//
// Surface rules:
//   * Type alternatives use `|`, attributes use `&` (DSL-consistent, D-C1-31).
//   * Parameters declare `name : <type-list> = <default> [range | {set}] [unit <u>]
//     [live] [restart] [structural]`, or the derived form `name : FORMULA(<expr>)`.
//   * Matrix roles are `state` / `input` / `output` / `auxiliary`; `& output`
//     additionally marks the matrix for disk output (default role becomes
//     `output` when no state/input role is given). `& output <file>` also sets
//     the on-disk name; the name-only `& output_name <file>` sets it without
//     enabling per-step output (the initial-matrix dump uses it).
//   * `& envelope` marks an input/auxiliary matrix as an envelope slot
//     (D-C1-48/49). It is mutually exclusive with `& state`. The slot name is
//     the matrix name; `--envelope <name> ...` populates it.
//   * `in(<matrix>)` / `out(<matrix>)` are the only way a kernel body binds a
//     matrix, and they are legal for `state` matrices only (D-C1-43).
//   * Guards are boolean expressions over declared parameters, matrices and
//     envelope slots: comparisons (`== != < <= > >=`), presence (`x empty`,
//     `x not empty`, bare `x`), combined with `and` / `or` / `not` and
//     parentheses.
//
// Diagnostics are collected (not thrown per line) so one run reports every
// error with its line number. A result with a non-empty `diagnostics` vector is
// invalid; consumers must check `ok()` before using the document.

#include <cstddef>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "dsl/kernel_format.hpp"

namespace PHOENIX::System {

// ---------------------------------------------------------------------------
// Declared types
// ---------------------------------------------------------------------------

// What kind of value a parameter holds. Numeric parameters carry a
// highest-first precision union from the DSL catalog (so the emitter can pick
// per runtime ceiling); bool/string are CLI-only and never reach a kernel.
enum class ScalarKind { Numeric, Bool, String };

struct TypeDecl {
    ScalarKind kind = ScalarKind::Numeric;
    std::vector<DSL::VectorType> numeric; // highest-first; non-empty when Numeric

    bool isNumeric() const { return kind == ScalarKind::Numeric; }
    DSL::VectorType primary() const {
        return numeric.empty() ? DSL::VectorType::Float32 : numeric.front();
    }
};

// Matrix roles (D-C1-12). `State` matrices are the ones the solver integrates.
enum class MatrixRole { State, Input, Output, Auxiliary };

inline const char* matrixRoleName( MatrixRole r ) {
    switch ( r ) {
        case MatrixRole::State:     return "state";
        case MatrixRole::Input:     return "input";
        case MatrixRole::Output:    return "output";
        case MatrixRole::Auxiliary: return "auxiliary";
    }
    return "?";
}

inline bool matrixRoleFromString( const std::string& s, MatrixRole& out ) {
    if ( s == "state" ) { out = MatrixRole::State; return true; }
    if ( s == "input" ) { out = MatrixRole::Input; return true; }
    if ( s == "output" ) { out = MatrixRole::Output; return true; }
    if ( s == "auxiliary" ) { out = MatrixRole::Auxiliary; return true; }
    return false;
}

// Named kernel blocks (D-C1-25).
enum class KernelKind { Compute, SsfmLinear, SsfmNonlinear, SsfmIndependent };

inline const char* kernelKindName( KernelKind k ) {
    switch ( k ) {
        case KernelKind::Compute:        return "compute";
        case KernelKind::SsfmLinear:     return "ssfm-linear";
        case KernelKind::SsfmNonlinear:  return "ssfm-nonlinear";
        case KernelKind::SsfmIndependent:return "ssfm-independent";
    }
    return "?";
}

// Layered per-matrix initialization (D-C1-16).
enum class InitKind { Default, Envelope, File, Empty, Random, Copy };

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

struct InitLayer {
    InitKind kind = InitKind::Empty;
    std::string arg;    // copy source / file path / rng flavour / default literal
    std::string detail; // reserved for future parameters
    int line = 0;
};

// A half-open numeric range. `inf`/`-inf` are allowed for either bound.
struct Range {
    double min = 0.0;
    bool min_inclusive = true;
    double max = 0.0;
    bool max_inclusive = false;
};

// ---------------------------------------------------------------------------
// Expression AST (guards + derived formulas)
// ---------------------------------------------------------------------------

struct ExprAst {
    enum class Kind {
        Number,     // text = literal
        Identifier, // text = name
        Unary,      // op = "not" | "-" | "+"; children = {operand}
        Binary,     // op = "and"/"or"/"+"/.../"=="; children = {lhs, rhs}
        Call,       // text = function name; children = args
        Empty,      // text = symbol; `x empty`
        NotEmpty,   // text = symbol; `x not empty`
        Present,    // text = symbol; bare truthy identifier
    };
    Kind kind = Kind::Number;
    std::string text;
    std::string op;
    std::vector<ExprAst> children;
    int line = 0;
};

// ---------------------------------------------------------------------------
// Declarations
// ---------------------------------------------------------------------------

struct ParameterDecl {
    std::string name;
    TypeDecl type;
    std::string default_text;
    std::optional<Range> range;
    std::vector<std::string> set;      // non-empty when declared `{a, b, c}`
    std::string unit;
    std::optional<ExprAst> derived_formula;
    bool live = false;                 // runtime-updatable
    bool restart = false;              // requires a restart to apply
    bool structural = false;           // fixed at startup
    int line = 0;
};

struct MatrixDecl {
    std::string name;
    std::vector<DSL::VectorType> types; // highest-first
    MatrixRole role = MatrixRole::Auxiliary;
    int group_count = 1;
    bool output = false;
    // On-disk name for output/history (C1 subplan 12). Empty => the matrix
    // name is used. Set by `& output <file>` (runtime output + name) or the
    // name-only `& output_name <file>` (naming without enabling per-step
    // output, e.g. an input envelope dumped only at initialization).
    std::string output_name;
    bool optional = false;
    bool regen = false;                // re-evaluate init layers per iteration (D-C1-45)
    bool normalize = false;            // imaginary-time normalization target (D-C1-28)
    // C1 subplan 19 (D-C1-48/49): this input/auxiliary matrix is an envelope
    // slot. The slot name is the matrix name; the parser synthesizes
    // `<name>_amp` / `<name>_amp_next` and the Int32 `n_<name>` scalar. Illegal
    // on a `state` matrix.
    bool envelope = false;
    std::string default_text;
    std::optional<std::string> fft_filter_by;
    std::optional<std::string> only_when;
    std::optional<std::string> group;  // grouping tag (D-C1-13; display/normalization metadata only)
    std::vector<InitLayer> init;
    int line = 0;
};

struct GuardDecl {
    std::string name;
    ExprAst expr;
    int line = 0;
};

struct BindingDecl {
    std::string name;
    bool is_output = false; // out(...) vs in(...)
    // True for an `in(<matrix>)` / `out(<matrix>)` accessor, false for a bare
    // matrix reference (an auxiliary/input matrix named directly in the body).
    // The emitter binds accessors as `in_<name>` / `out_<name>` and bare
    // references under the matrix's own name.
    bool accessor = false;
    int line = 0;
};

struct KernelBlock {
    KernelKind kind = KernelKind::Compute;
    std::vector<BindingDecl> inputs;
    std::vector<BindingDecl> outputs;
    std::vector<std::string> scalars;     // declared parameter names referenced by the body
    std::vector<std::string> identifiers; // every identifier in the body (declaration order)
    std::string body;                     // verbatim Slang
    int line = 0;
};

struct SummationHook {
    std::vector<BindingDecl> bindings;
    std::vector<std::string> identifiers; // every identifier in the body (declaration order)
    std::string body;
    int line = 0;
};

// ---------------------------------------------------------------------------
// Document
// ---------------------------------------------------------------------------

struct SystemDocument {
    std::string name;
    std::string version;
    std::string generator;

    std::vector<ParameterDecl> params;
    std::vector<MatrixDecl> matrices;
    std::vector<GuardDecl> guards;
    std::vector<KernelBlock> kernels; // at most one per KernelKind
    std::optional<SummationHook> summation;

    // Precomputed lookups (populated by the parser; no hot-loop string hashing).
    std::unordered_map<std::string, int> param_index;
    std::unordered_map<std::string, int> matrix_index;
    std::unordered_map<std::string, int> guard_index;

    int findParameter( const std::string& n ) const {
        const auto it = param_index.find( n );
        return it == param_index.end() ? -1 : it->second;
    }
    int findMatrix( const std::string& n ) const {
        const auto it = matrix_index.find( n );
        return it == matrix_index.end() ? -1 : it->second;
    }
    int findGuard( const std::string& n ) const {
        const auto it = guard_index.find( n );
        return it == guard_index.end() ? -1 : it->second;
    }

    const ParameterDecl* parameter( const std::string& n ) const {
        const int i = findParameter( n );
        return i < 0 ? nullptr : &params[(std::size_t)i];
    }
    const MatrixDecl* matrix( const std::string& n ) const {
        const int i = findMatrix( n );
        return i < 0 ? nullptr : &matrices[(std::size_t)i];
    }
    const GuardDecl* guard( const std::string& n ) const {
        const int i = findGuard( n );
        return i < 0 ? nullptr : &guards[(std::size_t)i];
    }
    const KernelBlock* kernel( KernelKind k ) const {
        for ( const KernelBlock& b : kernels )
            if ( b.kind == k ) return &b;
        return nullptr;
    }

    // All three SSFM blocks present ⇒ operator-split (SSFM) is available (D-C1-22).
    bool hasSsfm() const {
        return kernel( KernelKind::SsfmLinear ) != nullptr
            && kernel( KernelKind::SsfmNonlinear ) != nullptr
            && kernel( KernelKind::SsfmIndependent ) != nullptr;
    }

    // Ordered indices of the `state` matrices (the components the solver integrates).
    std::vector<int> stateMatrices() const {
        std::vector<int> out;
        for ( std::size_t i = 0; i < matrices.size(); ++i )
            if ( matrices[i].role == MatrixRole::State ) out.push_back( (int)i );
        return out;
    }

    // Ordered indices of the `& envelope` matrices (the declared envelope slots,
    // C1 subplan 19).
    std::vector<int> envelopeMatrices() const {
        std::vector<int> out;
        for ( std::size_t i = 0; i < matrices.size(); ++i )
            if ( matrices[i].envelope ) out.push_back( (int)i );
        return out;
    }

    // True when `name` names an `& envelope` matrix.
    bool isEnvelopeMatrix( const std::string& name ) const {
        const MatrixDecl* m = matrix( name );
        return m && m->envelope;
    }
};

// ---------------------------------------------------------------------------
// Parser API
// ---------------------------------------------------------------------------

struct Diagnostic {
    int line = 0;
    int column = 0;
    std::string message;
    std::string source_line;
};

struct SystemParseResult {
    SystemDocument document;
    std::vector<Diagnostic> diagnostics;

    bool ok() const { return diagnostics.empty(); }
};

// Parse a system-file text. `source_name` is used in diagnostics (file path or
// embedded-system name). Never throws on malformed input; every problem is
// reported through `diagnostics`.
SystemParseResult parseSystemSource( const std::string& text,
                                     const std::string& source_name = {} );

std::string formatDiagnostic( const Diagnostic& d, const std::string& source_name );
std::string formatDiagnostics( const std::vector<Diagnostic>& ds, const std::string& source_name );

} // namespace PHOENIX::System
