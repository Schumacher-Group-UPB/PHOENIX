#pragma once

/**
 * @file parser_internal.hpp
 * @brief Private interface shared by the translation units of the `.system` parser.
 *
 * Declares the line scanner state, the lexical and attribute helpers, the expression
 * entry points and the `Parser` class whose members are spread over
 * `system_parser.cpp`, `system_parser_declarations.cpp` and `system_parser_validate.cpp`.
 * Nothing here is part of the public parsing API; use `system_document.hpp` instead.
 */

#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "system/definition/system_document.hpp"

namespace PHOENIX::System::detail {

/**
 * @brief One physical source line with its position in the source text.
 */
struct Line {
    std::string text; ///< Line content without the line terminator.
    std::size_t offset = 0; ///< Byte offset of the line start in the source text.
    std::size_t raw_len = 0; ///< Byte length of the line, excluding the trailing '\n'.
};

/**
 * @brief The line-oriented section a declaration belongs to.
 */
enum class Section { None, System, Parameters, Matrices, Guards, Observables, Units };

/**
 * @brief One `&` attribute segment: keyword, raw remainder and split arguments.
 */
struct Attribute {
    std::string key; ///< First whitespace-delimited word of the segment.
    std::string rest; ///< Trimmed text following the keyword.
    std::vector<std::string> args; ///< `rest` split into tokens by `splitAttrs()`.
    int line = 0; ///< 1-based source line of the segment.
};

/**
 * @brief One declaration: its head up to the first top-level `&`, plus every segment.
 */
struct Declaration {
    Section section = Section::None; ///< Section the declaration was written in.
    std::string head; ///< Text before the first top-level `&`.
    int line = 0; ///< 1-based source line of the head.
    std::vector<Attribute> attrs; ///< Every `&` segment, in source order.
    bool poisoned = false; ///< A malformed segment was reported; swallow the rest silently.
};

/**
 * @brief ASCII case-insensitive equality.
 * @param[in] a [const std::string&] First string.
 * @param[in] b [const std::string&] Second string.
 * @return [bool] True when both strings have the same length and equal characters ignoring ASCII case.
 */
bool iequals( const std::string& a, const std::string& b );

/**
 * @brief Splits on every occurrence of `delim`, keeping empty fields.
 * @param[in] s [const std::string&] Text to split.
 * @param[in] delim [char] Field separator.
 * @return [std::vector<std::string>] The fields; a text without `delim` yields one field.
 */
std::vector<std::string> splitChar( const std::string& s, char delim );

/**
 * @brief Splits on runs of whitespace, dropping empty fields.
 * @param[in] s [const std::string&] Text to split.
 * @return [std::vector<std::string>] The whitespace-delimited tokens.
 */
std::vector<std::string> splitWhitespace( const std::string& s );

/**
 * @brief Splits an attribute tail into tokens, keeping quoted tokens whole.
 * A quoted token loses its quotes, so `label "Debug: RK error"` stays one token.
 * @param[in] raw [const std::string&] Attribute text after the keyword.
 * @return [std::vector<std::string>] The tokens, with quotes removed and escapes resolved.
 */
std::vector<std::string> splitAttrs( const std::string& raw );

/**
 * @brief Collapses whitespace runs to single spaces, for section-name canonicalisation.
 * @param[in] s [const std::string&] Text to normalise.
 * @return [std::string] `s` without leading or trailing whitespace and with inner runs reduced to one space.
 */
std::string collapseWhitespace( const std::string& s );

/**
 * @brief True when `s` is a reserved word: a kernel-body builtin, an accessor name or a role keyword.
 * @param[in] s [const std::string&] Candidate declaration name.
 * @return [bool] True when `s` may not name a parameter, matrix, guard or observable.
 */
bool isReservedName( const std::string& s );

/**
 * @brief Splits the source into lines, recording each line's byte offset.
 * A trailing '\r' is removed from `Line::text` but still counted in `Line::raw_len`.
 * @param[in] text [const std::string&] Whole source text.
 * @return [std::vector<Line>] One entry per line, including a final empty line after a trailing newline.
 */
std::vector<Line> splitLines( const std::string& text );

/**
 * @brief Removes a trailing `//` comment from one non-body line.
 * Outside kernel and hook bodies `//` is the only comment form, either on its own
 * line or trailing. The scan is quote-aware, so a `//` inside a quoted string is
 * kept.
 * @param[in] s [const std::string&] One source line.
 * @return [std::string] `s` up to the first `//` outside quotes.
 */
std::string stripTrailingComment( const std::string& s );

/**
 * @brief Splits on `delim` at bracket depth zero and outside quotes.
 * One splitter serves parameters, matrices and observables. The bracket depth is
 * kind-agnostic — `(`, `[` and `{` all count — so a half-open range `[0, inf)`
 * still balances.
 * @param[in] s [const std::string&] Text to split.
 * @param[in] delim [char] Separator, honoured only at depth zero outside quotes.
 * @return [std::vector<std::string>] The fields, quotes and brackets preserved.
 */
std::vector<std::string> splitTopLevel( const std::string& s, char delim );

/**
 * @brief Recognises a `-- Name --` section marker and lowercases its name.
 * @param[in] line [const std::string&] One source line.
 * @param[in,out] name_out [std::string&] Receives the canonical lowercase section name when `line` is a marker.
 * @return [bool] True when `line` is a section marker.
 */
bool isSectionMarker( const std::string& line, std::string& name_out );

/**
 * @brief Records the accessors and identifiers of a verbatim kernel or hook body.
 * The walk skips comments and string/char literals, so an `in(...)` written inside
 * either is not a binding. Every other identifier is recorded too: it is how the
 * parser learns which declared parameters the body references.
 * @param[in] body [const std::string&] Verbatim body text.
 * @param[in] start_line [int] 1-based source line of the body's first line.
 * @param[in,out] inputs [std::vector<BindingDecl>&] Receives each `in(<name>)` accessor.
 * @param[in,out] outputs [std::vector<BindingDecl>&] Receives each `out(<name>)` accessor.
 * @param[in,out] identifiers [std::vector<std::string>&] Receives every other identifier, in order of appearance.
 */
void scanBody( const std::string& body, int start_line,
               std::vector<BindingDecl>& inputs, std::vector<BindingDecl>& outputs,
               std::vector<std::string>& identifiers );

/**
 * @brief Parses one range bound, accepting the spelled-out infinities.
 * @param[in] text [const std::string&] Bound text such as `0`, `1e-3`, `inf` or `-infinity`.
 * @param[in,out] out [double&] Receives the parsed value.
 * @return [bool] False when `text` is neither a number nor an infinity spelling.
 */
bool parseBound( const std::string& text, double& out );

/**
 * @brief Removes one matching pair of surrounding quotes, after trimming.
 * @param[in] s [std::string] Text to unquote.
 * @return [std::string] The trimmed text without one enclosing `"` or `'` pair.
 */
std::string stripQuotes( std::string s );

/**
 * @brief Takes the leading value token and leaves the remainder in `rest`.
 * A quoted value may contain spaces; an unquoted one ends at whitespace or at the
 * start of a range/set, so `= 0.5 & range [0, inf)` splits cleanly.
 * @param[in] s [const std::string&] Text starting at the value.
 * @param[in,out] rest [std::string&] Receives the text after the token.
 * @return [std::string] The value, without quotes when it was quoted.
 */
std::string takeValueToken( const std::string& s, std::string& rest );

/**
 * @brief Parses `text` as a guard expression.
 * Guard expressions add `and` / `or` / `not` and the `empty` forms to comparisons.
 * @param[in] text [const std::string&] Expression text.
 * @param[in] line_no [int] 1-based source line stamped on every AST node.
 * @param[in,out] out [ExprAst&] Receives the tree on success.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @param[in,out] err_col [int&] Receives the 1-based column of the failure within `text`.
 * @return [bool] False with `err` and `err_col` set when `text` is not a valid guard expression.
 */
bool parseGuardExpression( const std::string& text, int line_no, ExprAst& out, std::string& err, int& err_col );

/**
 * @brief Parses `text` as an arithmetic formula.
 * Formulas add `+ - * / ^`, unary signs and function calls; they take no boolean operators.
 * @param[in] text [const std::string&] Expression text.
 * @param[in] line_no [int] 1-based source line stamped on every AST node.
 * @param[in,out] out [ExprAst&] Receives the tree on success.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @param[in,out] err_col [int&] Receives the 1-based column of the failure within `text`.
 * @return [bool] False with `err` and `err_col` set when `text` is not a valid formula.
 */
bool parseFormulaExpression( const std::string& text, int line_no, ExprAst& out, std::string& err, int& err_col );

/**
 * @brief One parse of one source: line scanner, declaration assembly and validation.
 * Members are defined in `system_parser.cpp` (scanner, declaration assembly and kernel
 * blocks), `system_parser_declarations.cpp` (per-section declaration parsing) and
 * `system_parser_validate.cpp` (synthesis, index building and validation).
 */
class Parser {
   public:
    /**
     * @brief Creates a parser over one source text.
     * @param[in] text [std::string] Whole `.system` source.
     * @param[in] source_name [std::string] Name used in diagnostics and as the document name fallback; an empty name becomes `<system>`.
     */
    Parser( std::string text, std::string source_name )
        : text_( std::move( text ) ), source_( std::move( source_name ) ) {
        if ( source_.empty() ) source_ = "<system>";
    }

    /**
     * @brief Scans every line, then synthesizes and validates the document.
     * A kernel or hook body is verbatim Slang up to the next section marker, so `#if`
     * and `//` inside it belong to the body and never reach the line scanner.
     * @return [SystemParseResult] The document and every collected diagnostic.
     * @note A file with no `-- System --` name is named after its source: the
     *       embedded built-in name or the caller's file path.
     */
    SystemParseResult run();

   private:
    /**
     * @brief Reports one diagnostic, attaching the offending source line.
     * @param[in] line [int] 1-based source line.
     * @param[in] col [int] 1-based column.
     * @param[in] message [const std::string&] Diagnostic text.
     */
    void error( int line, int col, const std::string& message ) {
        Diagnostic d;
        d.line = line;
        d.column = col;
        d.message = message;
        if ( line >= 1 && (std::size_t)line <= raw_lines_.size() ) d.source_line = raw_lines_[(std::size_t)( line - 1 )];
        result_.diagnostics.push_back( std::move( d ) );
    }

    /**
     * @brief Registers `name` in one namespace, or reports a duplicate.
     * Uniqueness is per declaration kind: parameters, matrices, guards and
     * observables are separate namespaces. An `& envelope` matrix *is* the slot,
     * named after the matrix, so no separate envelope-slot namespace exists.
     * @param[in,out] names [std::map<std::string, int>&] Name to first-declaration line for this kind.
     * @param[in] name [const std::string&] Name being declared.
     * @param[in] line [int] 1-based source line of the declaration.
     * @param[in] what [const char*] Declaration kind used in the duplicate message.
     * @return [bool] False when `name` was already declared.
     */
    bool declare( std::map<std::string, int>& names, const std::string& name, int line, const char* what ) {
        const auto it = names.find( name );
        if ( it != names.end() ) {
            error( line, 1, "'" + name + "' already declared as a " + std::string( what ) + " (first at line "
                                 + std::to_string( it->second ) + ")" );
            return false;
        }
        names[name] = line;
        return true;
    }

    /**
     * @brief Opens a declaration from its head line.
     * A malformed segment poisons the whole declaration: one diagnostic, no
     * half-built declaration, and its continuation lines are swallowed.
     * @param[in] section [Section] Section the declaration belongs to.
     * @param[in] code [const std::string&] Comment-free, trimmed head line.
     * @param[in] line_no [int] 1-based source line.
     */
    void beginDeclaration( Section section, const std::string& code, int line_no );

    /**
     * @brief Appends the `&` segments of a continuation line to the open declaration.
     * @param[in] code [const std::string&] Comment-free, trimmed line starting with `&`.
     * @param[in] line_no [int] 1-based source line.
     */
    void continueDeclaration( const std::string& code, int line_no );

    /**
     * @brief Hands the open declaration to its section handler, unless it was poisoned.
     */
    void flushDeclaration();

    /**
     * @brief Appends the attribute segments from `first` to the open declaration.
     * @param[in,out] d [Declaration&] Declaration receiving the attributes.
     * @param[in] segments [const std::vector<std::string>&] Result of splitting the line on top-level `&`.
     * @param[in] first [std::size_t] Index of the first attribute segment.
     * @param[in] line_no [int] 1-based source line stamped on each attribute.
     * @return [bool] False on an empty segment (`& &`, or a trailing `&`).
     */
    bool appendAttributes( Declaration& d, const std::vector<std::string>& segments, std::size_t first, int line_no );

    /**
     * @brief Parses one `key : value` line of the `-- System --` section.
     * @param[in] code [const std::string&] Comment-free, trimmed line.
     * @param[in] line_no [int] 1-based source line.
     */
    void parseSystemLine( const std::string& code, int line_no );

    /**
     * @brief Records one `-- Units --` line verbatim.
     * `<dimension> : <unit>` sets a base unit and `<name> = <factor> <unit-expr>`
     * defines a custom one; only trimming is applied here so the unit grammar stays
     * in PHOENIX::Units.
     * @param[in] code [const std::string&] Comment-free, trimmed line.
     * @param[in] line_no [int] 1-based source line.
     */
    void parseUnitLine( const std::string& code, int line_no );

    /**
     * @brief Parses one `-- Parameters --` declaration and registers it.
     * @param[in] decl [const Declaration&] Assembled declaration.
     * @note The removed v1 forms are reported and the declaration still registers
     *       (with the offending tail ignored), so a v1 file yields one migration
     *       diagnostic per form instead of a cascade of unknown-identifier errors.
     */
    void parseParameter( const Declaration& decl );

    /**
     * @brief Parses one `-- Matrices --` declaration and registers it.
     * @param[in] decl [const Declaration&] Assembled declaration.
     * @note A removed v1 form is reported and skipped while the declaration still
     *       registers, so a v1 file yields one migration diagnostic per form instead
     *       of a cascade of unknown-matrix errors from the kernel bodies. A missing
     *       or repeated role is reported but the matrix is still registered.
     */
    void parseMatrix( const Declaration& decl );

    /**
     * @brief Parses one `-- Guards --` line into a boolean expression.
     * @param[in] code [const std::string&] Comment-free, trimmed `NAME : <expression>` line.
     * @param[in] line_no [int] 1-based source line.
     */
    void parseGuard( const std::string& code, int line_no );

    /**
     * @brief Parses one `-- Observables --` declaration and registers it.
     * @param[in] decl [const Declaration&] Assembled declaration.
     * @note A v1 attribute tail left inside the expression (`unit`, `every`, `key`)
     *       is reported as a migration error rather than silently absorbed.
     */
    void parseObservable( const Declaration& decl );

    /**
     * @brief Adds one kernel block, rejecting a duplicate kind or a misplaced `auto`.
     * @param[in] kind [KernelKind] Kernel block kind.
     * @param[in] body [const std::string&] Verbatim body text.
     * @param[in] line_no [int] 1-based source line of the section marker.
     */
    void addKernel( KernelKind kind, const std::string& body, int line_no );

    /**
     * @brief Adds the single `-- Summation Hook --` block, rejecting a duplicate.
     * @param[in] body [const std::string&] Verbatim body text.
     * @param[in] line_no [int] 1-based source line of the section marker.
     */
    void addSummation( const std::string& body, int line_no );

    /**
     * @brief Parses a `|`-separated type list into a `TypeDecl`.
     * bool and string must be declared alone; numeric families cannot be mixed and
     * must be listed highest precision first. `matrix` rejects bool/string outright.
     * @param[in] type_text [const std::string&] Text between `:` and `=`.
     * @param[in] line_no [int] 1-based source line for diagnostics.
     * @param[in,out] out [TypeDecl&] Receives the parsed type union.
     * @param[in] matrix [bool] True when parsing a matrix datatype.
     * @return [bool] False after reporting a diagnostic.
     */
    bool parseTypeList( const std::string& type_text, int line_no, TypeDecl& out, bool matrix );

    /**
     * @brief Parses `[lo, hi]` / `(lo, hi)` from the head of `s`, consuming it.
     * @param[in,out] s [std::string&] Text starting at the range; the range is removed on success.
     * @param[in] line_no [int] 1-based source line for diagnostics.
     * @param[in,out] out [Range&] Receives the bounds and their inclusivity.
     * @return [bool] False when `s` does not start with a range, or the range is malformed.
     */
    bool parseRange( std::string& s, int line_no, Range& out );

    /**
     * @brief Parses `{a, b, ...}` from the head of `s`, consuming it.
     * @param[in,out] s [std::string&] Text starting at the set; the set is removed on success.
     * @param[in] line_no [int] 1-based source line for diagnostics.
     * @param[in,out] out [std::vector<std::string>&] Receives the unquoted, non-empty members.
     * @return [bool] False when `s` does not start with a value set.
     */
    bool parseSet( std::string& s, int line_no, std::vector<std::string>& out );

    /**
     * @brief Parses `text` as a guard expression into `out`, reporting a diagnostic on failure.
     * @param[in] text [const std::string&] Expression text.
     * @param[in] line_no [int] 1-based source line.
     * @param[in,out] out [ExprAst&] Receives the tree on success.
     * @return [bool] False after reporting a diagnostic.
     */
    bool parseGuardExpr( const std::string& text, int line_no, ExprAst& out );

    /**
     * @brief Parses `text` as an arithmetic formula into `out`, reporting a diagnostic on failure.
     * @param[in] text [const std::string&] Expression text.
     * @param[in] line_no [int] 1-based source line.
     * @param[in,out] out [ExprAst&] Receives the tree on success.
     * @return [bool] False after reporting a diagnostic.
     */
    bool parseFormulaExpr( const std::string& text, int line_no, ExprAst& out );

    /**
     * @brief Runs every cross-reference check, after synthesis and index building.
     * Order is kernel set, parameters, matrices, guard symbols, then bodies. Each
     * check resolves names through the indexes, so all of it must run after
     * buildIndexes().
     */
    void validate();

    /**
     * @brief Requires a compute block and an all-or-nothing SSFM set.
     * `auto` derives the nonlinear step from the compute block, so the compute block
     * must assign `out(<state>)` for every state component; otherwise the generated
     * exponential would consume a buffer nobody writes.
     */
    void validateKernelSet();

    /**
     * @brief Checks `dt_default`'s type and every derived formula's identifiers.
     * Derived formulas are evaluated at setup and after every edit, so each
     * identifier must be a built-in scalar or a parameter declared earlier, and never
     * one of the per-step time built-ins (`t`, `dt`, `t_max`, `w`).
     */
    void validateParameters();

    /**
     * @brief Checks matrix cross-references and on-disk name uniqueness.
     * File names must be unique because they are on-disk names: two matrices
     * resolving to the same name would overwrite each other's output.
     */
    void validateMatrices();

    /**
     * @brief Validates kernel and hook bodies: accessor legality and binding lists.
     * `in()` / `out()` are reserved for state matrices. A bare reference to an
     * auxiliary or input matrix becomes a read input unless an accessor already binds
     * it, so a state name surviving the accessor scan is a bare use and an error.
     */
    void validateBodies();

    /**
     * @brief Rebuilds the four name-to-index maps from the declaration lists.
     */
    void buildIndexes();

    /**
     * @brief Synthesizes the 1-D `<name>_amp` / `<name>_amp_next` buffers of every `& envelope` matrix.
     * Must run before buildIndexes() and validate().
     */
    void synthesizeEnvelopeAmplitudes();

    /**
     * @brief Synthesizes the `<matrix>_fft` spectrum slot of every `& fft` matrix.
     * The child is a complex auxiliary grid buffer flagged `& output`, carrying the
     * owner's `only_when` gate and label; it is never hand-declared. Must run before
     * buildIndexes() and validate().
     */
    void synthesizeFftSpectra();

    /**
     * @brief True when `name` resolves as a parameter, matrix or guard.
     * @param[in] name [const std::string&] Identifier to resolve.
     * @return [bool] True when the document declares `name` as a parameter, matrix or guard.
     */
    bool symbolExists( const std::string& name ) const;

    /**
     * @brief Reports every unresolved identifier in an expression tree.
     * @param[in] e [const ExprAst&] Expression to walk.
     * @param[in] where [const std::string&] Prefix naming the owner in each diagnostic.
     */
    void validateExprSymbols( const ExprAst& e, const std::string& where );

    std::string text_; ///< Whole source text.
    std::string source_; ///< Source name used in diagnostics.
    SystemParseResult result_; ///< Document and diagnostics under construction.
    std::vector<std::string> raw_lines_; ///< Source lines, indexed by line number minus one.
    std::optional<Declaration> pending_; ///< The open declaration `&` lines continue.
    std::map<std::string, int> param_line_; ///< Parameter name to first-declaration line.
    std::map<std::string, int> matrix_line_; ///< Matrix name to first-declaration line, including synthesized matrices.
    std::map<std::string, int> guard_line_; ///< Guard name to first-declaration line.
    std::map<std::string, int> observable_line_; ///< Observable name to first-declaration line.
};

}
