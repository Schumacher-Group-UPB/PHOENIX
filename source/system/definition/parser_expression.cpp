/**
 * @file parser_expression.cpp
 * @brief Tokenizer and recursive-descent readers for guard expressions and derived-parameter formulas.
 */

#include "system/definition/detail/parser_internal.hpp"

#include "misc/string_util.hpp"

#include <cctype>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::System::detail {

namespace {

/**
 * @brief One lexical token of an expression body.
 */
struct Tok {
    /**
     * @brief Lexical class of a token.
     */
    enum class Kind { Ident, Number, Op, LParen, RParen, Comma, End };
    Kind kind = Kind::End; ///< Token class.
    std::string text; ///< Source text of the token.
    int col = 0; ///< 1-based column of the first character.
};

/**
 * @brief True for the six comparison operators the guard grammar accepts.
 * @param[in] s [const std::string&] Operator text.
 * @return [bool] True when `s` is one of the six comparison operators.
 */
bool isComparisonOp( const std::string& s ) {
    return s == "==" || s == "!=" || s == "<" || s == "<=" || s == ">" || s == ">=";
}

/**
 * @brief Tokenises an expression body, appending a terminating End token.
 * @param[in] s [const std::string&] Expression body.
 * @param[in,out] out [std::vector<Tok>&] Receives the tokens in source order, ending with an End token.
 * @param[in,out] err [std::string&] Receives the failure message.
 * @param[in,out] err_col [int&] Receives the 1-based column of the offending character.
 * @return [bool] false with `err` and `err_col` set on an unknown character.
 */
bool tokenizeExpr( const std::string& s, std::vector<Tok>& out, std::string& err, int& err_col ) {
    const std::size_t n = s.size();
    std::size_t i = 0;
    while ( i < n ) {
        const char c = s[i];
        if ( std::isspace( static_cast<unsigned char>( c ) ) ) { ++i; continue; }
        Tok t;
        t.col = (int)i + 1;
        if ( Str::isIdentStart( c ) ) {
            std::size_t j = i + 1;
            while ( j < n && Str::isIdentChar( s[j] ) ) ++j;
            t.kind = Tok::Kind::Ident;
            t.text = s.substr( i, j - i );
            i = j;
        } else if ( std::isdigit( static_cast<unsigned char>( c ) )
                    || ( c == '.' && i + 1 < n && std::isdigit( static_cast<unsigned char>( s[i + 1] ) ) ) ) {
            std::size_t j = i;
            while ( j < n && std::isdigit( static_cast<unsigned char>( s[j] ) ) ) ++j;
            if ( j < n && s[j] == '.' ) {
                ++j;
                while ( j < n && std::isdigit( static_cast<unsigned char>( s[j] ) ) ) ++j;
            }
            if ( j < n && ( s[j] == 'e' || s[j] == 'E' ) ) {
                std::size_t k = j + 1;
                if ( k < n && ( s[k] == '+' || s[k] == '-' ) ) ++k;
                if ( k < n && std::isdigit( static_cast<unsigned char>( s[k] ) ) ) {
                    j = k;
                    while ( j < n && std::isdigit( static_cast<unsigned char>( s[j] ) ) ) ++j;
                }
            }
            t.kind = Tok::Kind::Number;
            t.text = s.substr( i, j - i );
            i = j;
        } else if ( c == '(' ) { t.kind = Tok::Kind::LParen; t.text = "("; ++i; }
        else if ( c == ')' ) { t.kind = Tok::Kind::RParen; t.text = ")"; ++i; }
        else if ( c == ',' ) { t.kind = Tok::Kind::Comma; t.text = ","; ++i; }
        else {
            const std::string two = ( i + 1 < n ) ? s.substr( i, 2 ) : std::string();
            if ( two == "==" || two == "!=" || two == "<=" || two == ">=" ) {
                t.kind = Tok::Kind::Op;
                t.text = two;
                i += 2;
            } else if ( std::strchr( "+-*/^<>", c ) != nullptr ) {
                t.kind = Tok::Kind::Op;
                t.text = std::string( 1, c );
                ++i;
            } else {
                err = std::string( "unexpected character '" ) + c + "' in expression";
                err_col = (int)i + 1;
                return false;
            }
        }
        out.push_back( std::move( t ) );
    }
    Tok end;
    end.kind = Tok::Kind::End;
    end.col = (int)n + 1;
    out.push_back( std::move( end ) );
    return true;
}

/**
 * @brief Recursive-descent expression reader over one token stream.
 * `guard()` and `formula()` are separate entry points on the same stream: guard
 * expressions add `and` / `or` / `not` and the `empty` forms, while formulas add
 * arithmetic and `^`. Neither may consume the other's grammar.
 */
struct ExprReader {
    const std::vector<Tok>& t; ///< Token stream being read; the last token is End.
    std::size_t pos = 0; ///< Index of the next unread token.
    int line = 0; ///< 1-based source line stamped on every node.
    std::string err; ///< First failure message; empty while no error occurred.
    int err_col = 0; ///< 1-based column of the first failure.

    /**
     * @brief True when every token before the terminating End has been consumed.
     * @return [bool] True at the end of the stream.
     */
    bool atEnd() const { return pos >= t.size() || t[pos].kind == Tok::Kind::End; }
    /**
     * @brief Returns the current token, clamped to the final token past the end.
     * @return [const Tok&] The token at `pos`.
     */
    const Tok& cur() const { return t[pos < t.size() ? pos : t.size() - 1]; }

    /**
     * @brief Records the first failure at the current token; later failures are ignored.
     * @param[in] m [const std::string&] Failure message.
     */
    void fail( const std::string& m ) {
        if ( err.empty() ) {
            err = m;
            err_col = cur().col;
        }
    }

    /**
     * @brief Consumes the current token when it is the identifier `id`, ignoring ASCII case.
     * @param[in] id [const char*] Identifier text to match.
     * @return [bool] True when the token was consumed.
     */
    bool acceptIdent( const char* id ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, id ) ) { ++pos; return true; }
        return false;
    }
    /**
     * @brief Consumes the current token when it is the operator `op`.
     * @param[in] op [const char*] Operator text to match.
     * @return [bool] True when the token was consumed.
     */
    bool acceptOp( const char* op ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Op && cur().text == op ) { ++pos; return true; }
        return false;
    }
    /**
     * @brief Consumes the current token when it has kind `k`.
     * @param[in] k [Tok::Kind] Token kind to match.
     * @return [bool] True when the token was consumed.
     */
    bool accept( Tok::Kind k ) {
        if ( !atEnd() && cur().kind == k ) { ++pos; return true; }
        return false;
    }

    /**
     * @brief Builds an AST node stamped with the reader source line.
     * @param[in] k [ExprAst::Kind] Node kind.
     * @param[in] text [std::string] Node text; empty for operators.
     * @param[in] op [std::string] Operator text; empty for leaf nodes.
     * @return [ExprAst] The new node, without children.
     */
    ExprAst make( ExprAst::Kind k, std::string text = {}, std::string op = {} ) {
        ExprAst e;
        e.kind = k;
        e.text = std::move( text );
        e.op = std::move( op );
        e.line = line;
        return e;
    }

    /**
     * @brief Parses a complete guard expression and requires the whole stream to be consumed.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool guard( ExprAst& out ) {
        if ( !parseOr( out ) ) return false;
        if ( !atEnd() ) { fail( "unexpected token '" + cur().text + "'" ); return false; }
        return true;
    }

    /**
     * @brief Parses `and`-terms joined by `or`, left-associative.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseOr( ExprAst& out ) {
        ExprAst left;
        if ( !parseAnd( left ) ) return false;
        while ( acceptIdent( "or" ) ) {
            ExprAst right;
            if ( !parseAnd( right ) ) return false;
            ExprAst n = make( ExprAst::Kind::Binary, {}, "or" );
            n.children.push_back( std::move( left ) );
            n.children.push_back( std::move( right ) );
            left = std::move( n );
        }
        out = std::move( left );
        return true;
    }

    /**
     * @brief Parses unary guard terms joined by `and`, left-associative.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseAnd( ExprAst& out ) {
        ExprAst left;
        if ( !parseUnary( left ) ) return false;
        while ( acceptIdent( "and" ) ) {
            ExprAst right;
            if ( !parseUnary( right ) ) return false;
            ExprAst n = make( ExprAst::Kind::Binary, {}, "and" );
            n.children.push_back( std::move( left ) );
            n.children.push_back( std::move( right ) );
            left = std::move( n );
        }
        out = std::move( left );
        return true;
    }

    /**
     * @brief Parses an optional prefix `not` followed by a guard primary.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseUnary( ExprAst& out ) {
        if ( acceptIdent( "not" ) ) {
            ExprAst c;
            if ( !parseUnary( c ) ) return false;
            ExprAst n = make( ExprAst::Kind::Unary, {}, "not" );
            n.children.push_back( std::move( c ) );
            out = std::move( n );
            return true;
        }
        return parseGuardPrimary( out );
    }

    /**
     * @brief Parses a guard primary: parenthesised group, or one of the four
     *        identifier forms.
     * Order matters. `x not empty` is tried before `x empty`, and it restores the
     * position when the `empty` does not follow, so a bare `not` never leaks into
     * the presence fallback. The remaining forms are `x <op> value` and the bare
     * presence test.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseGuardPrimary( ExprAst& out ) {
        if ( atEnd() ) { fail( "unexpected end of expression" ); return false; }
        if ( accept( Tok::Kind::LParen ) ) {
            ExprAst inner;
            if ( !parseOr( inner ) ) return false;
            if ( !accept( Tok::Kind::RParen ) ) { fail( "expected ')'" ); return false; }
            out = std::move( inner );
            return true;
        }
        if ( cur().kind != Tok::Kind::Ident ) { fail( "expected an identifier" ); return false; }
        const std::string name = cur().text;
        ++pos;

        if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, "not" ) ) {
            const std::size_t save = pos;
            ++pos;
            if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, "empty" ) ) {
                ++pos;
                out = make( ExprAst::Kind::NotEmpty, name );
                return true;
            }
            pos = save;
        }
        if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, "empty" ) ) {
            ++pos;
            out = make( ExprAst::Kind::Empty, name );
            return true;
        }
        if ( !atEnd() && cur().kind == Tok::Kind::Op && isComparisonOp( cur().text ) ) {
            const std::string op = cur().text;
            ++pos;
            if ( atEnd() || ( cur().kind != Tok::Kind::Number && cur().kind != Tok::Kind::Ident ) ) {
                fail( "expected a value after '" + op + "'" );
                return false;
            }
            ExprAst lhs = make( ExprAst::Kind::Identifier, name );
            ExprAst rhs = make( cur().kind == Tok::Kind::Number ? ExprAst::Kind::Number : ExprAst::Kind::Identifier,
                                cur().text );
            ++pos;
            ExprAst n = make( ExprAst::Kind::Binary, {}, op );
            n.children.push_back( std::move( lhs ) );
            n.children.push_back( std::move( rhs ) );
            out = std::move( n );
            return true;
        }
        out = make( ExprAst::Kind::Present, name );
        return true;
    }

    /**
     * @brief Parses a complete arithmetic formula and requires the whole stream to be consumed.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool formula( ExprAst& out ) {
        if ( !parseAdd( out ) ) return false;
        if ( !atEnd() ) { fail( "unexpected token '" + cur().text + "'" ); return false; }
        return true;
    }

    /**
     * @brief Parses products joined by `+` or `-`, left-associative.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseAdd( ExprAst& out ) {
        ExprAst left;
        if ( !parseMul( left ) ) return false;
        while ( !atEnd() && cur().kind == Tok::Kind::Op && ( cur().text == "+" || cur().text == "-" ) ) {
            const std::string op = cur().text;
            ++pos;
            ExprAst right;
            if ( !parseMul( right ) ) return false;
            ExprAst n = make( ExprAst::Kind::Binary, {}, op );
            n.children.push_back( std::move( left ) );
            n.children.push_back( std::move( right ) );
            left = std::move( n );
        }
        out = std::move( left );
        return true;
    }

    /**
     * @brief Parses unary terms joined by `*` or `/`, left-associative.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseMul( ExprAst& out ) {
        ExprAst left;
        if ( !parseFormulaUnary( left ) ) return false;
        while ( !atEnd() && cur().kind == Tok::Kind::Op && ( cur().text == "*" || cur().text == "/" ) ) {
            const std::string op = cur().text;
            ++pos;
            ExprAst right;
            if ( !parseFormulaUnary( right ) ) return false;
            ExprAst n = make( ExprAst::Kind::Binary, {}, op );
            n.children.push_back( std::move( left ) );
            n.children.push_back( std::move( right ) );
            left = std::move( n );
        }
        out = std::move( left );
        return true;
    }

    /**
     * @brief Parses an optional prefix `+` or `-` followed by a unary term or a power.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseFormulaUnary( ExprAst& out ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Op && ( cur().text == "-" || cur().text == "+" ) ) {
            const std::string op = cur().text;
            ++pos;
            ExprAst c;
            if ( !parseFormulaUnary( c ) ) return false;
            ExprAst n = make( ExprAst::Kind::Unary, {}, op );
            n.children.push_back( std::move( c ) );
            out = std::move( n );
            return true;
        }
        return parsePower( out );
    }

    /**
     * @brief Parses a primary with an optional right-associative `^` exponent.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parsePower( ExprAst& out ) {
        ExprAst left;
        if ( !parseFormulaPrimary( left ) ) return false;
        if ( !atEnd() && cur().kind == Tok::Kind::Op && cur().text == "^" ) {
            ++pos;
            ExprAst right;
            if ( !parseFormulaUnary( right ) ) return false;
            ExprAst n = make( ExprAst::Kind::Binary, {}, "^" );
            n.children.push_back( std::move( left ) );
            n.children.push_back( std::move( right ) );
            out = std::move( n );
            return true;
        }
        out = std::move( left );
        return true;
    }

    /**
     * @brief Parses a parenthesised sum, a number, an identifier or a function call.
     * @param[in,out] out [ExprAst&] Receives the parsed tree.
     * @return [bool] False with `err` set when the input does not match the grammar.
     */
    bool parseFormulaPrimary( ExprAst& out ) {
        if ( atEnd() ) { fail( "unexpected end of expression" ); return false; }
        if ( accept( Tok::Kind::LParen ) ) {
            ExprAst inner;
            if ( !parseAdd( inner ) ) return false;
            if ( !accept( Tok::Kind::RParen ) ) { fail( "expected ')'" ); return false; }
            out = std::move( inner );
            return true;
        }
        if ( cur().kind == Tok::Kind::Number ) {
            out = make( ExprAst::Kind::Number, cur().text );
            ++pos;
            return true;
        }
        if ( cur().kind == Tok::Kind::Ident ) {
            const std::string name = cur().text;
            ++pos;
            if ( !atEnd() && cur().kind == Tok::Kind::LParen ) {
                ++pos;
                ExprAst call = make( ExprAst::Kind::Call, name );
                if ( !accept( Tok::Kind::RParen ) ) {
                    for ( ;; ) {
                        ExprAst arg;
                        if ( !parseAdd( arg ) ) return false;
                        call.children.push_back( std::move( arg ) );
                        if ( accept( Tok::Kind::RParen ) ) break;
                        if ( !accept( Tok::Kind::Comma ) ) { fail( "expected ',' or ')'" ); return false; }
                    }
                }
                out = std::move( call );
                return true;
            }
            out = make( ExprAst::Kind::Identifier, name );
            return true;
        }
        fail( "expected a number, identifier or '('" );
        return false;
    }
};

}

bool parseGuardExpression( const std::string& text, int line_no, ExprAst& out, std::string& err, int& err_col ) {
    std::vector<Tok> toks;
    if ( !tokenizeExpr( text, toks, err, err_col ) ) return false;
    ExprReader r{ toks, 0, line_no, {}, 0 };
    if ( !r.guard( out ) ) {
        err_col = r.err_col;
        err = r.err.empty() ? std::string( "invalid guard expression" ) : r.err;
        return false;
    }
    return true;
}

bool parseFormulaExpression( const std::string& text, int line_no, ExprAst& out, std::string& err, int& err_col ) {
    std::vector<Tok> toks;
    if ( !tokenizeExpr( text, toks, err, err_col ) ) return false;
    ExprReader r{ toks, 0, line_no, {}, 0 };
    if ( !r.formula( out ) ) {
        err_col = r.err_col;
        err = r.err.empty() ? std::string( "invalid formula expression" ) : r.err;
        return false;
    }
    return true;
}
}
