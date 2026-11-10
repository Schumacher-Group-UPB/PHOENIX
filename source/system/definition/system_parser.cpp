/**
 * @file system_parser.cpp
 * @brief Parses a `.system` source into a `SystemDocument` with collected diagnostics.
 *
 * Line-oriented sections become declarations, and every problem is reported as
 * file:line:column plus its source line rather than stopping at the first. The
 * document is parsed once at startup and exposes precomputed name-to-index
 * lookups, so the hot loop never touches this module.
 */

#include "system/definition/system_document.hpp"

#include "dsl/stencil_emitter.hpp"
#include "system/definition/builtin_scalars.hpp"
#include "system/definition/formula_eval.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace PHOENIX::System {

namespace {

/**
 * @brief Strips leading and trailing whitespace.
 * @param[in] s [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string trim( const std::string& s ) {
    auto not_space = []( unsigned char c ) { return !std::isspace( c ); };
    std::size_t b = 0;
    while ( b < s.size() && std::isspace( static_cast<unsigned char>( s[b] ) ) ) ++b;
    std::size_t e = s.size();
    while ( e > b && std::isspace( static_cast<unsigned char>( s[e - 1] ) ) ) --e;
    return s.substr( b, e - b );
}

/**
 * @brief Lowercases every character of a copy of `s`.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string toLower( std::string s ) {
    for ( char& c : s ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
    return s;
}

/**
 * @brief Uppercases every character of a copy of `s`.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string toUpper( std::string s ) {
    for ( char& c : s ) c = static_cast<char>( std::toupper( static_cast<unsigned char>( c ) ) );
    return s;
}

/**
 * @brief ASCII case-insensitive equality.
 * @param[in] a [const std::string&] TODO
 * @param[in] b [const std::string&] TODO
 * @return [bool] TODO
 */
bool iequals( const std::string& a, const std::string& b ) {
    if ( a.size() != b.size() ) return false;
    for ( std::size_t i = 0; i < a.size(); ++i )
        if ( std::tolower( static_cast<unsigned char>( a[i] ) ) != std::tolower( static_cast<unsigned char>( b[i] ) ) )
            return false;
    return true;
}

/**
 * @brief True for the first character of a C identifier.
 * @param[in] c [char] TODO
 * @return [bool] TODO
 */
bool isIdentStart( char c ) {
    return std::isalpha( static_cast<unsigned char>( c ) ) || c == '_';
}

/**
 * @brief True for any subsequent character of a C identifier.
 * @param[in] c [char] TODO
 * @return [bool] TODO
 */
bool isIdentChar( char c ) {
    return std::isalnum( static_cast<unsigned char>( c ) ) || c == '_';
}

/**
 * @brief True when `s` is a C identifier.
 * @param[in] s [const std::string&] TODO
 * @return [bool] TODO
 */
bool isIdentifier( const std::string& s ) {
    if ( s.empty() || !isIdentStart( s[0] ) ) return false;
    for ( char c : s )
        if ( !isIdentChar( c ) ) return false;
    return true;
}

/**
 * @brief Splits on every occurrence of `delim`, keeping empty fields.
 * @param[in] s [const std::string&] TODO
 * @param[in] delim [char] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> splitChar( const std::string& s, char delim ) {
    std::vector<std::string> out;
    std::size_t start = 0;
    while ( start <= s.size() ) {
        const std::size_t d = s.find( delim, start );
        if ( d == std::string::npos ) {
            out.push_back( s.substr( start ) );
            break;
        }
        out.push_back( s.substr( start, d - start ) );
        start = d + 1;
    }
    return out;
}

/**
 * @brief Splits on runs of whitespace, dropping empty fields.
 * @param[in] s [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> splitWhitespace( const std::string& s ) {
    std::vector<std::string> out;
    std::istringstream iss( s );
    std::string tok;
    while ( iss >> tok ) out.push_back( tok );
    return out;
}

/**
 * @brief Splits an attribute tail into tokens, keeping quoted tokens whole.
 * A quoted token loses its quotes, so `label "Debug: RK error"` stays one token.
 * @param[in] raw [const std::string&] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> splitAttrs( const std::string& raw ) {
    std::vector<std::string> out;
    const std::string s = trim( raw );
    std::size_t i = 0;
    while ( i < s.size() ) {
        while ( i < s.size() && std::isspace( static_cast<unsigned char>( s[i] ) ) ) ++i;
        if ( i >= s.size() ) break;
        if ( s[i] == '"' || s[i] == '\'' ) {
            const char quote = s[i++];
            std::string v;
            while ( i < s.size() && s[i] != quote ) {
                if ( s[i] == '\\' && i + 1 < s.size() ) { v.push_back( s[i + 1] ); i += 2; continue; }
                v.push_back( s[i] );
                ++i;
            }
            if ( i < s.size() ) ++i;
            out.push_back( std::move( v ) );
        } else {
            std::size_t j = i;
            while ( j < s.size() && !std::isspace( static_cast<unsigned char>( s[j] ) ) ) ++j;
            out.push_back( s.substr( i, j - i ) );
            i = j;
        }
    }
    return out;
}

/**
 * @brief Collapses whitespace runs to single spaces, for section-name canonicalisation.
 * @param[in] s [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string collapseWhitespace( const std::string& s ) {
    std::string out;
    bool pending = false;
    for ( char c : s ) {
        if ( std::isspace( static_cast<unsigned char>( c ) ) ) {
            pending = !out.empty();
        } else {
            if ( pending ) out.push_back( ' ' );
            pending = false;
            out.push_back( c );
        }
    }
    return out;
}

/**
 * @brief True when `s` is a reserved word: a kernel-body builtin, an accessor name or a role keyword.
 * @param[in] s [const std::string&] TODO
 * @return [bool] TODO
 */
bool isReservedName( const std::string& s ) {
    return s == "arguments" || s == "i" || s == "row_stride" || s == "stage_stride"
        || s == "local_tid" || s == "group_id" || s == "tid" || s == "complex"
        || s == "Arguments" || s == "in" || s == "out" || s == "matrix"
        || s == "state" || s == "input" || s == "output" || s == "auxiliary";
}

/**
 * @brief TODO
 */
struct Line {
    std::string text; ///< TODO
    std::size_t offset = 0; ///< TODO
    std::size_t raw_len = 0; ///< Excludes the trailing '\n'.
};

/**
 * @brief Splits the source into lines, recording each line's byte offset.
 * @param[in] text [const std::string&] TODO
 * @return [std::vector<Line>] TODO
 */
std::vector<Line> splitLines( const std::string& text ) {
    std::vector<Line> out;
    std::size_t start = 0;
    while ( start <= text.size() ) {
        const std::size_t nl = text.find( '\n', start );
        Line l;
        l.offset = start;
        if ( nl == std::string::npos ) {
            l.text = text.substr( start );
            l.raw_len = l.text.size();
            start = text.size() + 1;
        } else {
            l.text = text.substr( start, nl - start );
            l.raw_len = l.text.size();
            start = nl + 1;
        }
        if ( !l.text.empty() && l.text.back() == '\r' ) l.text.pop_back();
        out.push_back( std::move( l ) );
    }
    return out;
}

/**
 * @brief Removes a trailing `//` comment from one non-body line.
 * Outside kernel and hook bodies `//` is the only comment form, either on its own
 * line or trailing. The scan is quote-aware, so a `//` inside a quoted string is
 * kept.
 * @param[in] s [const std::string&] TODO
 * @return [std::string] TODO
 */
std::string stripTrailingComment( const std::string& s ) {
    char quote = 0;
    for ( std::size_t i = 0; i < s.size(); ++i ) {
        const char c = s[i];
        if ( quote ) {
            if ( c == '\\' && i + 1 < s.size() ) { ++i; continue; }
            if ( c == quote ) quote = 0;
            continue;
        }
        if ( c == '"' || c == '\'' ) quote = c;
        else if ( c == '/' && i + 1 < s.size() && s[i + 1] == '/' ) return s.substr( 0, i );
    }
    return s;
}

/**
 * @brief Splits on `delim` at bracket depth zero and outside quotes.
 * One splitter serves parameters, matrices and observables. The bracket depth is
 * kind-agnostic — `(`, `[` and `{` all count — so a half-open range `[0, inf)`
 * still balances.
 * @param[in] s [const std::string&] TODO
 * @param[in] delim [char] TODO
 * @return [std::vector<std::string>] TODO
 */
std::vector<std::string> splitTopLevel( const std::string& s, char delim ) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    char quote = 0;
    for ( std::size_t i = 0; i < s.size(); ++i ) {
        const char c = s[i];
        if ( quote ) {
            cur.push_back( c );
            if ( c == '\\' && i + 1 < s.size() ) { cur.push_back( s[++i] ); continue; }
            if ( c == quote ) quote = 0;
            continue;
        }
        if ( c == '"' || c == '\'' ) quote = c;
        else if ( c == '(' || c == '[' || c == '{' ) ++depth;
        else if ( ( c == ')' || c == ']' || c == '}' ) && depth > 0 ) --depth;
        else if ( c == delim && depth == 0 ) {
            out.push_back( std::move( cur ) );
            cur.clear();
            continue;
        }
        cur.push_back( c );
    }
    out.push_back( std::move( cur ) );
    return out;
}

/**
 * @brief Recognises a `-- Name --` section marker and lowercases its name.
 * @param[in] line [const std::string&] TODO
 * @param[in,out] name_out [std::string&] TODO
 * @return [bool] TODO
 */
bool isSectionMarker( const std::string& line, std::string& name_out ) {
    const std::string t = trim( line );
    if ( t.size() < 4 || t.rfind( "--", 0 ) != 0 || t.substr( t.size() - 2 ) != "--" ) return false;
    name_out = toLower( collapseWhitespace( trim( t.substr( 2, t.size() - 4 ) ) ) );
    return true;
}

/**
 * @brief TODO
 */
struct Tok {
    /**
     * @brief TODO
     */
    enum class Kind { Ident, Number, Op, LParen, RParen, Comma, End };
    Kind kind = Kind::End; ///< TODO
    std::string text; ///< TODO
    int col = 0; ///< TODO
};

/**
 * @brief True for the six comparison operators the guard grammar accepts.
 * @param[in] s [const std::string&] TODO
 * @return [bool] TODO
 */
bool isComparisonOp( const std::string& s ) {
    return s == "==" || s == "!=" || s == "<" || s == "<=" || s == ">" || s == ">=";
}

/**
 * @brief Tokenises an expression body, appending a terminating End token.
 * @param[in] s [const std::string&] TODO
 * @param[in,out] out [std::vector<Tok>&] TODO
 * @param[in,out] err [std::string&] TODO
 * @param[in,out] err_col [int&] TODO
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
        if ( isIdentStart( c ) ) {
            std::size_t j = i + 1;
            while ( j < n && isIdentChar( s[j] ) ) ++j;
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
    const std::vector<Tok>& t; ///< TODO
    std::size_t pos = 0; ///< TODO
    int line = 0; ///< TODO
    std::string err; ///< TODO
    int err_col = 0; ///< TODO

    /**
     * @brief TODO
     * @return [bool] TODO
     */
    bool atEnd() const { return pos >= t.size() || t[pos].kind == Tok::Kind::End; }
    /**
     * @brief TODO
     * @return [const Tok&] TODO
     */
    const Tok& cur() const { return t[pos < t.size() ? pos : t.size() - 1]; }

    /**
     * @brief TODO
     * @param[in] m [const std::string&] TODO
     */
    void fail( const std::string& m ) {
        if ( err.empty() ) {
            err = m;
            err_col = cur().col;
        }
    }

    /**
     * @brief TODO
     * @param[in] id [const char*] TODO
     * @return [bool] TODO
     */
    bool acceptIdent( const char* id ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, id ) ) { ++pos; return true; }
        return false;
    }
    /**
     * @brief TODO
     * @param[in] op [const char*] TODO
     * @return [bool] TODO
     */
    bool acceptOp( const char* op ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Op && cur().text == op ) { ++pos; return true; }
        return false;
    }
    /**
     * @brief TODO
     * @param[in] k [Tok::Kind] TODO
     * @return [bool] TODO
     */
    bool accept( Tok::Kind k ) {
        if ( !atEnd() && cur().kind == k ) { ++pos; return true; }
        return false;
    }

    /**
     * @brief TODO
     * @param[in] k [ExprAst::Kind] TODO
     * @param[in] text [std::string] TODO
     * @param[in] op [std::string] TODO
     * @return [ExprAst] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
     */
    bool guard( ExprAst& out ) {
        if ( !parseOr( out ) ) return false;
        if ( !atEnd() ) { fail( "unexpected token '" + cur().text + "'" ); return false; }
        return true;
    }

    /**
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
     */
    bool formula( ExprAst& out ) {
        if ( !parseAdd( out ) ) return false;
        if ( !atEnd() ) { fail( "unexpected token '" + cur().text + "'" ); return false; }
        return true;
    }

    /**
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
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

/**
 * @brief Records the accessors and identifiers of a verbatim kernel or hook body.
 * The walk skips comments and string/char literals, so an `in(...)` written inside
 * either is not a binding. Every other identifier is recorded too: it is how the
 * parser learns which declared parameters the body references.
 * @param[in] body [const std::string&] TODO
 * @param[in] start_line [int] TODO
 * @param[in,out] inputs [std::vector<BindingDecl>&] TODO
 * @param[in,out] outputs [std::vector<BindingDecl>&] TODO
 * @param[in,out] identifiers [std::vector<std::string>&] TODO
 */
void scanBody( const std::string& body, int start_line,
               std::vector<BindingDecl>& inputs, std::vector<BindingDecl>& outputs,
               std::vector<std::string>& identifiers ) {
    const std::size_t n = body.size();
    std::size_t i = 0;
    int line = start_line;
    while ( i < n ) {
        const char c = body[i];
        if ( c == '\n' ) { ++line; ++i; continue; }
        if ( c == '/' && i + 1 < n && body[i + 1] == '/' ) {
            while ( i < n && body[i] != '\n' ) ++i;
            continue;
        }
        if ( c == '/' && i + 1 < n && body[i + 1] == '*' ) {
            i += 2;
            while ( i + 1 < n && !( body[i] == '*' && body[i + 1] == '/' ) ) {
                if ( body[i] == '\n' ) ++line;
                ++i;
            }
            i = ( i + 1 < n ) ? i + 2 : n;
            continue;
        }
        if ( c == '"' || c == '\'' ) {
            const char quote = c;
            ++i;
            while ( i < n && body[i] != quote ) {
                if ( body[i] == '\\' && i + 1 < n ) { i += 2; continue; }
                if ( body[i] == '\n' ) ++line;
                ++i;
            }
            if ( i < n ) ++i;
            continue;
        }
        if ( isIdentStart( c ) ) {
            std::size_t j = i + 1;
            while ( j < n && isIdentChar( body[j] ) ) ++j;
            const std::string id = body.substr( i, j - i );
            if ( id == "in" || id == "out" ) {
                std::size_t k = j;
                while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) {
                    if ( body[k] == '\n' ) ++line;
                    ++k;
                }
                if ( k < n && body[k] == '(' ) {
                    ++k;
                    while ( k < n && std::isspace( static_cast<unsigned char>( body[k] ) ) ) {
                        if ( body[k] == '\n' ) ++line;
                        ++k;
                    }
                    std::size_t m = k;
                    while ( m < n && isIdentChar( body[m] ) ) ++m;
                    const std::string target = body.substr( k, m - k );
                    while ( m < n && std::isspace( static_cast<unsigned char>( body[m] ) ) ) {
                        if ( body[m] == '\n' ) ++line;
                        ++m;
                    }
                    if ( !target.empty() && m < n && body[m] == ')' ) {
                        BindingDecl b;
                        b.name = target;
                        b.is_output = ( id == "out" );
                        b.accessor = true;
                        b.line = line;
                        if ( b.is_output ) outputs.push_back( std::move( b ) );
                        else inputs.push_back( std::move( b ) );
                        i = m + 1;
                        continue;
                    }
                }
            }
            identifiers.push_back( id );
            i = j;
            continue;
        }
        ++i;
    }
}

/**
 * @brief Parses one range bound, accepting the spelled-out infinities.
 * @param[in] text [const std::string&] TODO
 * @param[in,out] out [double&] TODO
 * @return [bool] TODO
 */
bool parseBound( const std::string& text, double& out ) {
    std::string t = toLower( trim( text ) );
    if ( t == "inf" || t == "+inf" || t == "infinity" || t == "+infinity" ) {
        out = std::numeric_limits<double>::infinity();
        return true;
    }
    if ( t == "-inf" || t == "-infinity" ) {
        out = -std::numeric_limits<double>::infinity();
        return true;
    }
    char* end = nullptr;
    out = std::strtod( t.c_str(), &end );
    return end != t.c_str() && *end == '\0';
}

/**
 * @brief Removes one matching pair of surrounding quotes, after trimming.
 * @param[in] s [std::string] TODO
 * @return [std::string] TODO
 */
std::string stripQuotes( std::string s ) {
    s = trim( s );
    if ( s.size() >= 2 && ( ( s.front() == '"' && s.back() == '"' ) || ( s.front() == '\'' && s.back() == '\'' ) ) )
        s = s.substr( 1, s.size() - 2 );
    return s;
}

/**
 * @brief Takes the leading value token and leaves the remainder in `rest`.
 * A quoted value may contain spaces; an unquoted one ends at whitespace or at the
 * start of a range/set, so `= 0.5 & range [0, inf)` splits cleanly.
 * @param[in] s [const std::string&] TODO
 * @param[in,out] rest [std::string&] TODO
 * @return [std::string] TODO
 */
std::string takeValueToken( const std::string& s, std::string& rest ) {
    std::size_t i = 0;
    while ( i < s.size() && std::isspace( static_cast<unsigned char>( s[i] ) ) ) ++i;
    if ( i >= s.size() ) { rest.clear(); return {}; }
    if ( s[i] == '"' || s[i] == '\'' ) {
        const char quote = s[i];
        std::size_t j = i + 1;
        std::string v;
        while ( j < s.size() && s[j] != quote ) {
            if ( s[j] == '\\' && j + 1 < s.size() ) { v.push_back( s[j + 1] ); j += 2; continue; }
            v.push_back( s[j] );
            ++j;
        }
        if ( j < s.size() ) ++j;
        rest = s.substr( j );
        return v;
    }
    std::size_t j = i;
    while ( j < s.size() && !std::isspace( static_cast<unsigned char>( s[j] ) )
            && s[j] != '[' && s[j] != '{' && s[j] != '(' ) {
        ++j;
    }
    const std::string v = s.substr( i, j - i );
    rest = s.substr( j );
    return v;
}

/**
 * @brief The line-oriented section a declaration belongs to.
 */
enum class Section { None, System, Parameters, Matrices, Guards, Observables, Units };

/**
 * @brief One `&` attribute segment: keyword, raw remainder and split arguments.
 */
struct Attribute {
    std::string key; ///< TODO
    std::string rest; ///< TODO
    std::vector<std::string> args; ///< TODO
    int line = 0; ///< TODO
};

/**
 * @brief One declaration: its head up to the first top-level `&`, plus every segment.
 */
struct Declaration {
    Section section = Section::None; ///< TODO
    std::string head; ///< TODO
    int line = 0; ///< TODO
    std::vector<Attribute> attrs; ///< TODO
    bool poisoned = false; ///< A malformed segment was reported; swallow the rest silently.
};

/**
 * @brief One parse of one source: line scanner, declaration assembly and validation.
 */
class Parser {
   public:
    /**
     * @brief TODO
     * @param[in] text [std::string] TODO
     * @param[in] source_name [std::string] TODO
     */
    Parser( std::string text, std::string source_name )
        : text_( std::move( text ) ), source_( std::move( source_name ) ) {
        if ( source_.empty() ) source_ = "<system>";
    }

    /**
     * @brief TODO
     * @return [SystemParseResult] TODO
     */
    SystemParseResult run();

   private:
    /**
     * @brief Reports one diagnostic, attaching the offending source line.
     * @param[in] line [int] TODO
     * @param[in] col [int] TODO
     * @param[in] message [const std::string&] TODO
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
     * @param[in,out] names [std::map<std::string, int>&] TODO
     * @param[in] name [const std::string&] TODO
     * @param[in] line [int] TODO
     * @param[in] what [const char*] TODO
     * @return [bool] TODO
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
     * @brief TODO
     * @param[in] section [Section] TODO
     * @param[in] code [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void beginDeclaration( Section section, const std::string& code, int line_no );
    /**
     * @brief TODO
     * @param[in] code [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void continueDeclaration( const std::string& code, int line_no );
    /**
     * @brief TODO
     */
    void flushDeclaration();
    /**
     * @brief TODO
     * @param[in,out] d [Declaration&] TODO
     * @param[in] segments [const std::vector<std::string>&] TODO
     * @param[in] first [std::size_t] TODO
     * @param[in] line_no [int] TODO
     * @return [bool] TODO
     */
    bool appendAttributes( Declaration& d, const std::vector<std::string>& segments, std::size_t first, int line_no );

    /**
     * @brief TODO
     * @param[in] code [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void parseSystemLine( const std::string& code, int line_no );
    /**
     * @brief TODO
     * @param[in] code [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void parseUnitLine( const std::string& code, int line_no );
    /**
     * @brief TODO
     * @param[in] decl [const Declaration&] TODO
     */
    void parseParameter( const Declaration& decl );
    /**
     * @brief TODO
     * @param[in] decl [const Declaration&] TODO
     */
    void parseMatrix( const Declaration& decl );
    /**
     * @brief TODO
     * @param[in] code [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void parseGuard( const std::string& code, int line_no );
    /**
     * @brief TODO
     * @param[in] decl [const Declaration&] TODO
     */
    void parseObservable( const Declaration& decl );

    /**
     * @brief TODO
     * @param[in] kind [KernelKind] TODO
     * @param[in] body [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void addKernel( KernelKind kind, const std::string& body, int line_no );
    /**
     * @brief TODO
     * @param[in] body [const std::string&] TODO
     * @param[in] line_no [int] TODO
     */
    void addSummation( const std::string& body, int line_no );

    /**
     * @brief TODO
     * @param[in] type_text [const std::string&] TODO
     * @param[in] line_no [int] TODO
     * @param[in,out] out [TypeDecl&] TODO
     * @param[in] matrix [bool] TODO
     * @return [bool] TODO
     */
    bool parseTypeList( const std::string& type_text, int line_no, TypeDecl& out, bool matrix );
    /**
     * @brief TODO
     * @param[in,out] s [std::string&] TODO
     * @param[in] line_no [int] TODO
     * @param[in,out] out [Range&] TODO
     * @return [bool] TODO
     */
    bool parseRange( std::string& s, int line_no, Range& out );
    /**
     * @brief TODO
     * @param[in,out] s [std::string&] TODO
     * @param[in] line_no [int] TODO
     * @param[in,out] out [std::vector<std::string>&] TODO
     * @return [bool] TODO
     */
    bool parseSet( std::string& s, int line_no, std::vector<std::string>& out );
    /**
     * @brief TODO
     * @param[in] text [const std::string&] TODO
     * @param[in] line_no [int] TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
     */
    bool parseGuardExpr( const std::string& text, int line_no, ExprAst& out );
    /**
     * @brief TODO
     * @param[in] text [const std::string&] TODO
     * @param[in] line_no [int] TODO
     * @param[in,out] out [ExprAst&] TODO
     * @return [bool] TODO
     */
    bool parseFormulaExpr( const std::string& text, int line_no, ExprAst& out );

    /**
     * @brief TODO
     */
    void validate();
    /**
     * @brief TODO
     */
    void validateKernelSet();
    /**
     * @brief TODO
     */
    void validateParameters();
    /**
     * @brief TODO
     */
    void validateMatrices();
    /**
     * @brief TODO
     */
    void validateBodies();
    /**
     * @brief TODO
     */
    void buildIndexes();

    /**
     * @brief Synthesises `<name>_amp` / `<name>_amp_next` for every `& envelope` matrix.
     * Must run before buildIndexes() and validate().
     */
    void synthesizeEnvelopeAmplitudes();
    /**
     * @brief Synthesises `<name>_amp` / `<name>_amp_next` for every `& envelope` matrix.
     * Must run before buildIndexes() and validate().
     */
    void synthesizeFftSpectra();
    /**
     * @brief Synthesises `<name>_amp` / `<name>_amp_next` for every `& envelope` matrix.
     * Must run before buildIndexes() and validate().
     * @param[in] name [const std::string&] TODO
     * @return [bool] TODO
     */
    bool symbolExists( const std::string& name ) const;
    /**
     * @brief Synthesises `<name>_amp` / `<name>_amp_next` for every `& envelope` matrix.
     * Must run before buildIndexes() and validate().
     * @param[in] e [const ExprAst&] TODO
     * @param[in] where [const std::string&] TODO
     */
    void validateExprSymbols( const ExprAst& e, const std::string& where );

    std::string text_; ///< TODO
    std::string source_; ///< TODO
    SystemParseResult result_; ///< TODO
    std::vector<std::string> raw_lines_; ///< TODO
    std::optional<Declaration> pending_; ///< The open declaration `&` lines continue.
    std::map<std::string, int> param_line_; ///< TODO
    std::map<std::string, int> matrix_line_; ///< TODO
    std::map<std::string, int> guard_line_; ///< TODO
    std::map<std::string, int> observable_line_; ///< TODO
};

/**
 * @brief Parses a `|`-separated type list into a `TypeDecl`.
 * bool and string must be declared alone; numeric families cannot be mixed and
 * must be listed highest precision first. `matrix` rejects bool/string outright.
 * @param[in] type_text [const std::string&] TODO
 * @param[in] line_no [int] TODO
 * @param[in,out] out [TypeDecl&] TODO
 * @param[in] matrix [bool] TODO
 * @return [bool] TODO
 */
bool Parser::parseTypeList( const std::string& type_text, int line_no, TypeDecl& out, bool matrix ) {
    out = TypeDecl{};
    const std::vector<std::string> toks = splitChar( type_text, '|' );
    bool has_bool = false, has_string = false;
    std::vector<DSL::VectorType> numeric;
    for ( const std::string& raw : toks ) {
        const std::string tok = trim( raw );
        if ( tok.empty() ) { error( line_no, 1, "empty datatype in '" + type_text + "'" ); return false; }
        if ( iequals( tok, "bool" ) ) { has_bool = true; continue; }
        if ( iequals( tok, "string" ) ) { has_string = true; continue; }
        DSL::VectorType vt{};
        if ( !DSL::vectorTypeFromString( tok, vt ) ) {
            error( line_no, 1, "unknown datatype '" + tok
                                   + "' (expected int32|int64|float16|float32|float64|complex32|complex64|bool|string)" );
            return false;
        }
        numeric.push_back( vt );
    }
    if ( matrix && ( has_bool || has_string ) ) {
        error( line_no, 1, "matrix datatype must be numeric (got bool/string)" );
        return false;
    }
    if ( ( has_bool || has_string ) && ( !numeric.empty() || ( has_bool && has_string ) ) ) {
        error( line_no, 1, "bool/string parameters must be declared alone (no precision union)" );
        return false;
    }
    if ( has_bool ) { out.kind = ScalarKind::Bool; return true; }
    if ( has_string ) { out.kind = ScalarKind::String; return true; }
    if ( numeric.empty() ) { error( line_no, 1, "no datatype given" ); return false; }
    for ( std::size_t k = 1; k < numeric.size(); ++k )
        if ( !DSL::sameFamily( numeric[0], numeric[k] ) ) {
            error( line_no, 1, "datatype '" + type_text + "' mixes datatype families" );
            return false;
        }
    for ( std::size_t k = 1; k < numeric.size(); ++k )
        if ( DSL::vectorRank( numeric[k - 1] ) < DSL::vectorRank( numeric[k] ) ) {
            error( line_no, 1, "datatype '" + type_text
                                   + "' must declare precisions highest first (e.g. 'float64 | float32')" );
            return false;
        }
    out.kind = ScalarKind::Numeric;
    out.numeric = std::move( numeric );
    return true;
}

/**
 * @brief Parses `[lo, hi]` / `(lo, hi)` from the head of `s`, consuming it.
 * @param[in,out] s [std::string&] TODO
 * @param[in] line_no [int] TODO
 * @param[in,out] out [Range&] TODO
 * @return [bool] false when `s` does not start with a range.
 */
bool Parser::parseRange( std::string& s, int line_no, Range& out ) {
    s = trim( s );
    if ( s.empty() || ( s[0] != '[' && s[0] != '(' ) ) return false;
    const char open = s[0];
    const std::size_t close = s.find_first_of( "])", 1 );
    if ( close == std::string::npos ) { error( line_no, 1, "unterminated range (expected ']' or ')')" ); return false; }
    const char close_ch = s[close];
    const std::vector<std::string> parts = splitChar( s.substr( 1, close - 1 ), ',' );
    if ( parts.size() != 2 ) { error( line_no, 1, "range needs two bounds, e.g. [0, inf)" ); return false; }
    double lo = 0.0, hi = 0.0;
    if ( !parseBound( parts[0], lo ) || !parseBound( parts[1], hi ) ) {
        error( line_no, 1, "invalid range bound in '" + s.substr( 0, close + 1 ) + "'" );
        return false;
    }
    out.min = lo;
    out.max = hi;
    out.min_inclusive = ( open == '[' );
    out.max_inclusive = ( close_ch == ']' );
    s = s.substr( close + 1 );
    return true;
}

/**
 * @brief Parses `{a, b, ...}` from the head of `s`, consuming it.
 * @param[in,out] s [std::string&] TODO
 * @param[in] line_no [int] TODO
 * @param[in,out] out [std::vector<std::string>&] TODO
 * @return [bool] false when `s` does not start with a value set.
 */
bool Parser::parseSet( std::string& s, int line_no, std::vector<std::string>& out ) {
    s = trim( s );
    if ( s.empty() || s[0] != '{' ) return false;
    const std::size_t close = s.find( '}' );
    if ( close == std::string::npos ) { error( line_no, 1, "unterminated value set (expected '}')" ); return false; }
    for ( const std::string& raw : splitChar( s.substr( 1, close - 1 ), ',' ) ) {
        const std::string v = stripQuotes( raw );
        if ( !v.empty() ) out.push_back( v );
    }
    s = s.substr( close + 1 );
    return true;
}

/**
 * @brief Parses `text` as a guard expression into `out`.
 * @param[in] text [const std::string&] TODO
 * @param[in] line_no [int] TODO
 * @param[in,out] out [ExprAst&] TODO
 * @return [bool] TODO
 */
bool Parser::parseGuardExpr( const std::string& text, int line_no, ExprAst& out ) {
    std::vector<Tok> toks;
    std::string err;
    int err_col = 0;
    if ( !tokenizeExpr( text, toks, err, err_col ) ) {
        error( line_no, err_col, err );
        return false;
    }
    ExprReader r{ toks, 0, line_no, {}, 0 };
    if ( !r.guard( out ) ) {
        error( line_no, r.err_col, r.err.empty() ? std::string( "invalid guard expression" ) : r.err );
        return false;
    }
    return true;
}

/**
 * @brief Parses `text` as an arithmetic formula into `out`.
 * @param[in] text [const std::string&] TODO
 * @param[in] line_no [int] TODO
 * @param[in,out] out [ExprAst&] TODO
 * @return [bool] TODO
 */
bool Parser::parseFormulaExpr( const std::string& text, int line_no, ExprAst& out ) {
    std::vector<Tok> toks;
    std::string err;
    int err_col = 0;
    if ( !tokenizeExpr( text, toks, err, err_col ) ) {
        error( line_no, err_col, err );
        return false;
    }
    ExprReader r{ toks, 0, line_no, {}, 0 };
    if ( !r.formula( out ) ) {
        error( line_no, r.err_col, r.err.empty() ? std::string( "invalid formula expression" ) : r.err );
        return false;
    }
    return true;
}

/**
 * @brief Appends the attribute segments from `first` to the open declaration.
 * @param[in,out] d [Declaration&] TODO
 * @param[in] segments [const std::vector<std::string>&] TODO
 * @param[in] first [std::size_t] TODO
 * @param[in] line_no [int] TODO
 * @return [bool] false on an empty segment (`& &`, or a trailing `&`).
 */
bool Parser::appendAttributes( Declaration& d, const std::vector<std::string>& segments, std::size_t first,
                               int line_no ) {
    for ( std::size_t k = first; k < segments.size(); ++k ) {
        const std::string seg = trim( segments[k] );
        if ( seg.empty() ) { error( line_no, 1, "empty '&' attribute" ); return false; }
        Attribute a;
        a.line = line_no;
        std::size_t e = 0;
        while ( e < seg.size() && !std::isspace( static_cast<unsigned char>( seg[e] ) ) ) ++e;
        a.key = seg.substr( 0, e );
        a.rest = trim( seg.substr( e ) );
        a.args = splitAttrs( a.rest );
        d.attrs.push_back( std::move( a ) );
    }
    return true;
}

/**
 * @brief Opens a declaration from its head line.
 * A malformed segment poisons the whole declaration: one diagnostic, no
 * half-built declaration, and its continuation lines are swallowed.
 * @param[in] section [Section] TODO
 * @param[in] code [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::beginDeclaration( Section section, const std::string& code, int line_no ) {
    const std::vector<std::string> segments = splitTopLevel( code, '&' );
    Declaration d;
    d.section = section;
    d.head = trim( segments[0] );
    d.line = line_no;
    d.poisoned = !appendAttributes( d, segments, 1, line_no );
    pending_ = std::move( d );
}

/**
 * @brief Appends the `&` segments of a continuation line to the open declaration.
 * @param[in] code [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::continueDeclaration( const std::string& code, int line_no ) {
    if ( !pending_ ) {
        error( line_no, 1, "'&' continuation line with no declaration to continue (a blank or comment line, "
                           "a section marker, or a -- Guards -- / -- System -- line ends a declaration)" );
        return;
    }
    if ( pending_->poisoned ) return;
    const std::vector<std::string> segments = splitTopLevel( code, '&' );
    pending_->poisoned = !appendAttributes( *pending_, segments, 1, line_no );
}

/**
 * @brief Hands the open declaration to its section handler, unless it was poisoned.
 */
void Parser::flushDeclaration() {
    if ( !pending_ ) return;
    const Declaration d = std::move( *pending_ );
    pending_.reset();
    if ( d.poisoned ) return;
    switch ( d.section ) {
        case Section::Parameters:  parseParameter( d ); break;
        case Section::Matrices:    parseMatrix( d ); break;
        case Section::Observables: parseObservable( d ); break;
        default: break;
    }
}

/**
 * @brief Parses one `key : value` line of the `-- System --` section.
 * @param[in] code [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::parseSystemLine( const std::string& code, int line_no ) {
    const std::size_t colon = code.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'key : value'" ); return; }
    const std::string key = toLower( trim( code.substr( 0, colon ) ) );
    const std::string value = stripQuotes( trim( code.substr( colon + 1 ) ) );
    SystemDocument& doc = result_.document;
    if ( key == "name" ) doc.name = value;
    else if ( key == "version" ) doc.version = value;
    else if ( key == "generator" ) doc.generator = value;
    else if ( key == "title" ) doc.title = value;
    else if ( key == "description" ) doc.description = value;
    else error( line_no, 1, "unknown system key '" + key + "' (expected name/version/title/description/generator)" );
}

/**
 * @brief Records one `-- Units --` line verbatim.
 * `<dimension> : <unit>` sets a base unit and `<name> = <factor> <unit-expr>`
 * defines a custom one; only trimming is applied here so the unit grammar stays
 * in PHOENIX::Units.
 * @param[in] code [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::parseUnitLine( const std::string& code, int line_no ) {
    const std::string line = trim( code );
    if ( line.empty() ) { error( line_no, 1, "empty unit declaration" ); return; }
    const bool has_colon = line.find( ':' ) != std::string::npos;
    const bool has_eq    = line.find( '=' ) != std::string::npos;
    if ( !has_colon && !has_eq ) {
        error( line_no, 1, "expected '<dimension> : <unit>' or '<name> = <factor> <unit-expr>'" );
        return;
    }
    result_.document.unit_decls.push_back( line );
}

/**
 * @brief Parses one `-- Parameters --` declaration and registers it.
 * @param[in] decl [const Declaration&] TODO
 * @note The removed v1 forms are reported and the declaration still registers
 *       (with the offending tail ignored), so a v1 file yields one migration
 *       diagnostic per form instead of a cascade of unknown-identifier errors.
 */
void Parser::parseParameter( const Declaration& decl ) {
    const int line_no = decl.line;
    const std::size_t colon = decl.head.find( ':' );
    if ( colon == std::string::npos ) {
        error( line_no, 1, "expected 'name : <type> = <default>'" );
        return;
    }
    const std::string name = trim( decl.head.substr( 0, colon ) );
    const std::string rhs = trim( decl.head.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid parameter name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( isBuiltinScalar( name ) ) {
        error( line_no, 1, "'" + name + "' is a built-in scalar (see builtin_scalars.hpp) and cannot be declared as a parameter" );
        return;
    }
    if ( toUpper( rhs ).rfind( "FORMULA", 0 ) == 0 ) {
        error( line_no, 1, "give the derived parameter a type: '" + name + " : float64 | float32 = FORMULA(...)'" );
        return;
    }

    ParameterDecl d;
    d.name = name;
    d.line = line_no;

    const std::size_t eq = rhs.find( '=' );
    if ( eq == std::string::npos ) { error( line_no, 1, "expected '=' before the default value" ); return; }
    const std::string type_text = trim( rhs.substr( 0, eq ) );
    const std::string value = trim( rhs.substr( eq + 1 ) );
    if ( !parseTypeList( type_text, line_no, d.type, false ) ) return;
    const bool complex_typed = d.type.kind == ScalarKind::Numeric && !d.type.numeric.empty()
                            && ( d.type.primary() == DSL::VectorType::Complex64
                                 || d.type.primary() == DSL::VectorType::Complex32 );

    const auto reject_bare_tail = [&]( const std::string& tail ) {
        error( line_no, 1, "unexpected '" + tail + "' after the default value: parameter attributes are "
                           "'&'-separated, e.g. '= 0.15 & range [0, inf) & description \"...\"'" );
    };
    if ( toUpper( value ).rfind( "FORMULA", 0 ) == 0 ) {
        if ( d.type.kind != ScalarKind::Numeric ) {
            error( line_no, 1, "a FORMULA parameter must be numeric (float or complex), not bool/string" );
            return;
        }
        std::size_t open = 7;
        while ( open < value.size() && std::isspace( static_cast<unsigned char>( value[open] ) ) ) ++open;
        if ( open >= value.size() || value[open] != '(' ) { error( line_no, 1, "expected '(' after FORMULA" ); return; }
        int depth = 0;
        std::size_t close = std::string::npos;
        for ( std::size_t k = open; k < value.size(); ++k ) {
            if ( value[k] == '(' ) ++depth;
            else if ( value[k] == ')' && --depth == 0 ) { close = k; break; }
        }
        if ( close == std::string::npos ) { error( line_no, 1, "unbalanced parentheses in FORMULA(...)" ); return; }
        const std::string expr = trim( value.substr( open + 1, close - open - 1 ) );
        if ( expr.empty() ) { error( line_no, 1, "FORMULA(...) needs an expression" ); return; }
        const std::string tail = trim( value.substr( close + 1 ) );
        if ( !tail.empty() ) reject_bare_tail( tail );
        ExprAst ast;
        if ( !parseFormulaExpr( expr, line_no, ast ) ) return;
        d.derived_formula = std::move( ast );
    } else {
        if ( complex_typed ) {
            error( line_no, 1, "complex types are only allowed for derived parameters ('" + name
                                   + " : complex64 | complex32 = FORMULA(...)')" );
            return;
        }
        std::string remaining;
        d.default_text = takeValueToken( value, remaining );
        if ( d.default_text.empty() ) { error( line_no, 1, "missing default value for '" + name + "'" ); return; }
        remaining = trim( remaining );
        if ( !remaining.empty() ) reject_bare_tail( remaining );
    }

    int lifecycle = 0;
    for ( const Attribute& a : decl.attrs ) {
        const int ln = a.line;
        const auto one_value = [&]( const char* what ) -> bool {
            if ( a.args.empty() ) { error( ln, 1, std::string( "'" ) + what + "' needs a value" ); return false; }
            if ( a.args.size() > 1 ) {
                error( ln, 1, std::string( "'" ) + what + "' takes one value (quote it to include spaces)" );
                return false;
            }
            return true;
        };
        if ( a.key == "range" || a.key == "set" ) {
            if ( d.derived_formula ) { error( ln, 1, "a FORMULA parameter takes no range or value set" ); return; }
            if ( d.range || !d.set.empty() ) {
                error( ln, 1, "parameter '" + name + "' declares more than one range/set" );
                return;
            }
            std::string s = a.rest;
            const std::size_t before = result_.diagnostics.size();
            bool ok = false;
            if ( a.key == "range" ) {
                Range r;
                ok = parseRange( s, ln, r );
                if ( ok ) d.range = r;
            } else {
                ok = parseSet( s, ln, d.set );
            }
            if ( !ok ) {
                if ( result_.diagnostics.size() == before )
                    error( ln, 1, a.key == "range" ? "'range' expects an interval, e.g. '& range [0, inf)'"
                                                   : "'set' expects a value set, e.g. '& set {a, b}'" );
                return;
            }
            if ( !trim( s ).empty() ) {
                error( ln, 1, "unexpected '" + trim( s ) + "' after the " + a.key + " of '" + name + "'" );
                return;
            }
        } else if ( a.key == "unit" ) {
            if ( !one_value( "unit" ) ) return;
            d.unit = a.args[0];
        } else if ( a.key == "description" ) {
            if ( !one_value( "description" ) ) return;
            d.description = a.args[0];
        } else if ( a.key == "example" ) {
            if ( !one_value( "example" ) ) return;
            d.examples.push_back( a.args[0] );
        } else if ( a.key == "live" || a.key == "restart" || a.key == "structural" ) {
            if ( !a.args.empty() ) { error( ln, 1, "'" + a.key + "' takes no value" ); return; }
            if ( ++lifecycle > 1 ) {
                error( ln, 1, "parameter '" + name + "' declares more than one of '& live', '& restart', '& structural'" );
                return;
            }
            if ( a.key == "live" ) d.live = true;
            else if ( a.key == "restart" ) d.restart = true;
            else d.structural = true;
        } else if ( a.key == "desc" || a.key == "examples" ) {
            error( ln, 1, "'" + a.key + "' was removed: use 'description' / 'example'" );
        } else {
            error( ln, 1, "unknown parameter attribute '" + a.key + "'" );
            return;
        }
    }

    if ( !declare( param_line_, name, line_no, "parameter" ) ) return;
    result_.document.params.push_back( std::move( d ) );
}

/**
 * @brief Parses one `-- Matrices --` declaration and registers it.
 * @param[in] decl [const Declaration&] TODO
 * @note A removed v1 form is reported and skipped while the declaration still
 *       registers, so a v1 file yields one migration diagnostic per form instead
 *       of a cascade of unknown-matrix errors from the kernel bodies. A missing
 *       or repeated role is reported but the matrix is still registered.
 */
void Parser::parseMatrix( const Declaration& decl ) {
    const int line_no = decl.line;
    const std::size_t colon = decl.head.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'name : <type> [= <default>] & <role> ...'" ); return; }
    const std::string name = trim( decl.head.substr( 0, colon ) );
    const std::string rhs = trim( decl.head.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid matrix name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }

    MatrixDecl d;
    d.name = name;
    d.line = line_no;

    const std::size_t eq = rhs.find( '=' );
    const std::string type_text = trim( eq == std::string::npos ? rhs : rhs.substr( 0, eq ) );
    if ( type_text.empty() ) { error( line_no, 1, "missing datatype for matrix '" + name + "'" ); return; }
    TypeDecl td;
    if ( !parseTypeList( type_text, line_no, td, true ) ) return;
    d.types = std::move( td.numeric );
    if ( eq != std::string::npos ) {
        std::string remaining;
        d.default_text = takeValueToken( rhs.substr( eq + 1 ), remaining );
        if ( d.default_text.empty() ) { error( line_no, 1, "missing default value after '=' for matrix '" + name + "'" ); return; }
        remaining = trim( remaining );
        if ( !remaining.empty() ) {
            error( line_no, 1, "unexpected '" + remaining + "' after the default of matrix '" + name
                                   + "': matrix attributes are '&'-separated, e.g. 'name : complex64 | complex32 = 0.0 & state'" );
            return;
        }
        InitLayer layer;
        layer.kind = InitKind::Default;
        layer.arg = d.default_text;
        layer.line = line_no;
        d.init.push_back( std::move( layer ) );
    }

    int roles = 0;
    for ( const Attribute& a : decl.attrs ) {
        const int ln = a.line;
        const std::vector<std::string>& args = a.args;
        const auto no_args = [&]() -> bool {
            if ( args.empty() ) return true;
            error( ln, 1, "'& " + a.key + "' takes no arguments on matrix '" + name + "'" );
            return false;
        };
        const auto one_arg = [&]( const char* what ) -> bool {
            if ( args.size() == 1 ) return true;
            error( ln, 1, std::string( "'" ) + a.key + "' needs exactly one " + what + " on matrix '" + name + "'" );
            return false;
        };

        if ( a.key == "state" || a.key == "input" || a.key == "auxiliary" ) {
            if ( !no_args() ) return;
            matrixRoleFromString( a.key, d.role );
            ++roles;
        } else if ( a.key == "output" ) {
            if ( !args.empty() ) error( ln, 1, "'& output <file>' was removed: use '& output & file_name <file>'" );
            d.output = true;
        } else if ( a.key == "envelope" ) {
            if ( !no_args() ) return;
            d.envelope = true;
        } else if ( a.key == "normalize" ) {
            if ( !no_args() ) return;
            d.normalize = true;
        } else if ( a.key == "error_exclude" ) {
            if ( !no_args() ) return;
            d.error_exclude = true;
        } else if ( a.key == "regen" ) {
            if ( !no_args() ) return;
            d.regen = true;
        } else if ( a.key == "file_name" ) {
            if ( !one_arg( "file name" ) ) return;
            d.file_name = args[0];
        } else if ( a.key == "fft" ) {
            d.fft = true;
            if ( args.size() == 1 && args[0] == "mask" ) {
                error( ln, 1, "'& fft mask' needs a matrix name on '" + name + "'" );
                return;
            }
            if ( !args.empty() ) {
                if ( args.size() != 2 || args[0] != "mask" ) {
                    error( ln, 1, "expected '& fft' or '& fft mask <matrix>' on matrix '" + name + "'" );
                    return;
                }
                d.fft_mask = args[1];
            }
        } else if ( a.key == "label" ) {
            if ( args.size() != 1 ) { error( ln, 1, "'label' needs exactly one value (quote it to include spaces)" ); return; }
            d.label = args[0];
        } else if ( a.key == "group" ) {
            if ( !one_arg( "tag" ) ) return;
            d.group = args[0];
        } else if ( a.key == "count" ) {
            if ( !one_arg( "integer" ) ) return;
            char* end = nullptr;
            const long v = std::strtol( args[0].c_str(), &end, 10 );
            if ( end == args[0].c_str() || *end != '\0' || v < 1 ) {
                error( ln, 1, "'count' must be a positive integer" );
                return;
            }
            d.group_count = (int)v;
        } else if ( a.key == "only_when" ) {
            if ( !one_arg( "guard name" ) ) return;
            d.only_when = args[0];
        } else if ( a.key == "init" ) {
            if ( args.empty() ) { error( ln, 1, "'init' needs a kind" ); return; }
            InitLayer layer;
            layer.line = ln;
            const std::string& kind = args[0];
            if ( kind == "envelope" ) {
                layer.kind = InitKind::Envelope;
                if ( args.size() >= 2 ) layer.arg = args[1];
            } else if ( kind == "file" ) {
                layer.kind = InitKind::File;
                for ( std::size_t k = 1; k < args.size(); ++k ) layer.arg += ( k == 1 ? "" : " " ) + args[k];
                if ( layer.arg.empty() ) { error( ln, 1, "'init file' needs a path" ); return; }
            } else if ( kind == "empty" ) {
                layer.kind = InitKind::Empty;
            } else if ( kind == "random" ) {
                layer.kind = InitKind::Random;
                if ( args.size() >= 2 ) layer.arg = args[1];
                if ( args.size() > 2 ) {
                    if ( args.size() != 4 || args[2] != "scale" ) {
                        error( ln, 1, "expected '& init random <flavour> [scale <parameter>]' on matrix '" + name + "'" );
                        return;
                    }
                    layer.scale = args[3];
                }
            } else if ( kind == "copy" ) {
                layer.kind = InitKind::Copy;
                if ( args.size() != 2 ) { error( ln, 1, "'init copy' needs exactly one matrix name" ); return; }
                layer.arg = args[1];
            } else {
                error( ln, 1, "unknown init kind '" + kind + "'" );
                return;
            }
            d.init.push_back( std::move( layer ) );
        } else if ( a.key == "matrix" ) {
            error( ln, 1, "'& matrix' was removed: every declaration in -- Matrices -- is a matrix; delete it" );
        } else if ( a.key == "default" ) {
            error( ln, 1, "'& default' was removed: write the default after the type: 'name : <types> = <v>'" );
        } else if ( a.key == "optional" ) {
            error( ln, 1, "'& optional' was removed: '& only_when <guard>' already makes a matrix optional" );
        } else if ( a.key == "output_name" ) {
            error( ln, 1, "'& output_name' was renamed to '& file_name <f>'" );
        } else {
            error( ln, 1, "unknown matrix attribute '" + a.key + "'" );
            return;
        }
    }

    if ( roles != 1 )
        error( line_no, 1, "matrix '" + name + "' needs exactly one role: '& state', '& input' or '& auxiliary'" );

    if ( !declare( matrix_line_, name, line_no, "matrix" ) ) return;
    result_.document.matrices.push_back( std::move( d ) );
}

/**
 * @brief Parses one `-- Guards --` line into a boolean expression.
 * @param[in] code [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::parseGuard( const std::string& code, int line_no ) {
    const std::size_t colon = code.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'NAME : <boolean expression>'" ); return; }
    const std::string name = trim( code.substr( 0, colon ) );
    const std::string rhs = trim( code.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid guard name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( rhs.empty() ) { error( line_no, 1, "guard '" + name + "' has no expression" ); return; }

    GuardDecl g;
    g.name = name;
    g.line = line_no;
    if ( !parseGuardExpr( rhs, line_no, g.expr ) ) return;

    if ( !declare( guard_line_, name, line_no, "guard" ) ) return;
    result_.document.guards.push_back( std::move( g ) );
}

/**
 * @brief Parses one `-- Observables --` declaration and registers it.
 * @param[in] decl [const Declaration&] TODO
 * @note A v1 attribute tail left inside the expression (`unit`, `every`, `key`)
 *       is reported as a migration error rather than silently absorbed.
 */
void Parser::parseObservable( const Declaration& decl ) {
    const int line_no = decl.line;
    const std::size_t colon = decl.head.find( ':' );
    if ( colon == std::string::npos ) {
        error( line_no, 1, "expected 'NAME : <reducer> <expression> [& unit <u>] [& every <n>] [& key <scalar|analysis>]'" );
        return;
    }
    const std::string name = trim( decl.head.substr( 0, colon ) );
    const std::string rhs  = trim( decl.head.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid observable name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( rhs.empty() ) { error( line_no, 1, "observable '" + name + "' has no definition" ); return; }

    const std::vector<std::string> toks = splitWhitespace( rhs );
    static const char* kReducers[] = { "sum", "mean", "max", "min", "absmax" };
    const std::string reducer = toLower( toks[0] );
    bool reducer_ok = false;
    for ( const char* r : kReducers )
        if ( reducer == r ) { reducer_ok = true; break; }
    if ( !reducer_ok ) {
        error( line_no, 1, "observable '" + name + "': unknown reducer '" + toks[0]
                               + "' (expected sum|mean|max|min|absmax)" );
        return;
    }

    ObservableDecl o;
    o.name    = name;
    o.reducer = reducer;
    o.line    = line_no;
    std::string expr;
    int paren = 0;
    for ( std::size_t k = 1; k < toks.size(); ++k ) {
        const std::string& tok = toks[k];
        if ( paren == 0 && k + 1 < toks.size() && ( tok == "unit" || tok == "every" || tok == "key" ) ) {
            error( line_no, 1, "observable '" + name + "': observable attributes are '&'-separated, e.g. "
                               "'sum cabs2(in(psi)) & unit 1 & key analysis & every 2'" );
            return;
        }
        expr += ( expr.empty() ? "" : " " ) + tok;
        for ( char c : tok ) {
            if ( c == '(' ) ++paren;
            else if ( c == ')' ) --paren;
        }
    }
    if ( expr.empty() ) { error( line_no, 1, "observable '" + name + "' has no expression" ); return; }
    if ( paren != 0 ) { error( line_no, 1, "observable '" + name + "': unbalanced parentheses" ); return; }
    o.expression = expr;

    for ( const Attribute& a : decl.attrs ) {
        const int ln = a.line;
        if ( a.args.size() != 1 ) {
            error( ln, 1, "observable '" + name + "': '" + a.key + "' needs exactly one value" );
            return;
        }
        if ( a.key == "unit" ) {
            o.unit = a.args[0];
        } else if ( a.key == "every" ) {
            char* end = nullptr;
            const long v = std::strtol( a.args[0].c_str(), &end, 10 );
            if ( end == a.args[0].c_str() || *end != '\0' || v < 1 ) {
                error( ln, 1, "observable '" + name + "': 'every' must be a positive integer" );
                return;
            }
            o.every = (int)v;
        } else if ( a.key == "key" ) {
            o.key = toLower( a.args[0] );
            if ( o.key != "scalar" && o.key != "analysis" ) {
                error( ln, 1, "observable '" + name + "': key must be 'scalar' or 'analysis'" );
                return;
            }
        } else {
            error( ln, 1, "observable '" + name + "': unknown attribute '" + a.key + "' (expected unit|every|key)" );
            return;
        }
    }

    if ( !declare( observable_line_, name, line_no, "observable" ) ) return;
    result_.document.observables.push_back( std::move( o ) );
}

/**
 * @brief Adds one kernel block, rejecting a duplicate kind or a misplaced `auto`.
 * @param[in] kind [KernelKind] TODO
 * @param[in] body [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::addKernel( KernelKind kind, const std::string& body, int line_no ) {
    SystemDocument& doc = result_.document;
    for ( const KernelBlock& existing : doc.kernels ) {
        if ( existing.kind == kind ) {
            error( line_no, 1, std::string( "duplicate kernel block '" ) + kernelKindName( kind )
                                 + "' (first at line " + std::to_string( existing.line ) + ")" );
            return;
        }
    }
    KernelBlock block;
    block.kind = kind;
    block.line = line_no;
    if ( trim( body ) == "auto" ) {
        if ( kind != KernelKind::SsfmNonlinear ) {
            error( line_no, 1, std::string( "'auto' is only valid in the '-- Kernel SSFM Nonlinear --' block (found in '" )
                                   + kernelKindName( kind ) + "')" );
            return;
        }
        block.auto_body = true;
        block.body.clear();
        doc.kernels.push_back( std::move( block ) );
        return;
    }
    block.body = body;
    std::vector<std::string> ids;
    scanBody( body, line_no + 1, block.inputs, block.outputs, ids );
    doc.kernels.push_back( std::move( block ) );
}

/**
 * @brief Adds the single `-- Summation Hook --` block, rejecting a duplicate.
 * @param[in] body [const std::string&] TODO
 * @param[in] line_no [int] TODO
 */
void Parser::addSummation( const std::string& body, int line_no ) {
    SystemDocument& doc = result_.document;
    if ( doc.summation ) {
        error( line_no, 1, "duplicate '-- Summation Hook --' block (first at line "
                               + std::to_string( doc.summation->line ) + ")" );
        return;
    }
    SummationHook hook;
    hook.line = line_no;
    hook.body = body;
    std::vector<std::string> ids;
    std::vector<BindingDecl> inputs, outputs;
    scanBody( body, line_no + 1, inputs, outputs, ids );
    hook.bindings = std::move( inputs );
    hook.bindings.insert( hook.bindings.end(), outputs.begin(), outputs.end() );
    hook.identifiers = std::move( ids );
    doc.summation = std::move( hook );
}

/**
 * @brief True when `name` resolves as a parameter, matrix or guard.
 * @param[in] name [const std::string&] TODO
 * @return [bool] TODO
 */
bool Parser::symbolExists( const std::string& name ) const {
    const SystemDocument& doc = result_.document;
    return doc.findParameter( name ) >= 0 || doc.findMatrix( name ) >= 0
        || doc.findGuard( name ) >= 0;
}

/**
 * @brief Reports every unresolved identifier in an expression tree.
 * @param[in] e [const ExprAst&] TODO
 * @param[in] where [const std::string&] TODO
 */
void Parser::validateExprSymbols( const ExprAst& e, const std::string& where ) {
    switch ( e.kind ) {
        case ExprAst::Kind::Identifier:
        case ExprAst::Kind::Empty:
        case ExprAst::Kind::NotEmpty:
        case ExprAst::Kind::Present:
            if ( !symbolExists( e.text ) )
                error( e.line, 1, where + ": unknown identifier '" + e.text + "'" );
            break;
        case ExprAst::Kind::Number:
            break;
        case ExprAst::Kind::Unary:
        case ExprAst::Kind::Binary:
        case ExprAst::Kind::Call:
            for ( const ExprAst& c : e.children ) validateExprSymbols( c, where );
            break;
    }
}

/**
 * @brief Runs every cross-reference check, after synthesis and index building.
 * Order is kernel set, parameters, matrices, guard symbols, then bodies. Each
 * check resolves names through the indexes, so all of it must run after
 * buildIndexes().
 */
void Parser::validate() {
    validateKernelSet();
    validateParameters();
    validateMatrices();
    for ( const GuardDecl& g : result_.document.guards ) validateExprSymbols( g.expr, "guard '" + g.name + "'" );
    validateBodies();
}

/**
 * @brief Requires a compute block and an all-or-nothing SSFM set.
 * `auto` derives the nonlinear step from the compute block, so the compute block
 * must assign `out(<state>)` for every state component; otherwise the generated
 * exponential would consume a buffer nobody writes.
 */
void Parser::validateKernelSet() {
    const SystemDocument& doc = result_.document;
    bool has_compute = false;
    int ssfm_count = 0;
    int first_ssfm_line = 0;
    for ( const KernelBlock& k : doc.kernels ) {
        if ( k.kind == KernelKind::Compute ) has_compute = true;
        else {
            if ( first_ssfm_line == 0 ) first_ssfm_line = k.line;
            ++ssfm_count;
        }
    }
    if ( !has_compute ) error( 1, 1, "missing required '-- Kernel --' (compute) block" );
    if ( ssfm_count > 0 && ssfm_count < 3 )
        error( first_ssfm_line, 1, "SSFM blocks must be declared all three (Linear/Nonlinear/Independent) or none" );

    const KernelBlock* auto_block = nullptr;
    for ( const KernelBlock& k : doc.kernels )
        if ( k.auto_body ) auto_block = &k;
    if ( auto_block ) {
        const KernelBlock* compute = doc.kernel( KernelKind::Compute );
        if ( compute ) {
            for ( const int mi : doc.stateMatrices() ) {
                const std::string& name = doc.matrices[(std::size_t)mi].name;
                bool assigned = false;
                for ( const BindingDecl& b : compute->outputs )
                    if ( b.name == name ) { assigned = true; break; }
                if ( !assigned )
                    error( auto_block->line, 1,
                           "kernel 'ssfm-nonlinear' ('auto'): the '-- Kernel --' block never assigns out(" + name +
                               "), so the derived nonlinear step has no right-hand side for that state" );
            }
        }
    }
}

/**
 * @brief Checks matrix cross-references and on-disk name uniqueness.
 * File names must be unique because they are on-disk names: two matrices
 * resolving to the same name would overwrite each other's output.
 */
void Parser::validateMatrices() {
    const SystemDocument& doc = result_.document;
    for ( const MatrixDecl& m : doc.matrices ) {
        if ( m.envelope && m.role == MatrixRole::State )
            error( m.line, 1, "matrix '" + m.name + "' cannot be both '& state' and '& envelope' (a state is never an envelope)" );
        if ( m.only_when && !doc.guard( *m.only_when ) )
            error( m.line, 1, "matrix '" + m.name + "' references unknown guard '" + *m.only_when + "'" );
        if ( m.fft_mask && doc.findMatrix( *m.fft_mask ) < 0 )
            error( m.line, 1, "matrix '" + m.name + "' references unknown fft mask '" + *m.fft_mask + "'" );
        if ( m.fft_target && doc.findMatrix( *m.fft_target ) < 0 )
            error( m.line, 1, "fft spectrum slot '" + m.name + "' references unknown matrix '" + *m.fft_target + "'" );
        if ( m.error_exclude && m.role != MatrixRole::State )
            error( m.line, 1, "matrix '" + m.name + "' uses '& error_exclude' but is not a '& state' matrix" );
        if ( m.envelope && m.fft )
            error( m.line, 1, "matrix '" + m.name + "' cannot be both '& envelope' and '& fft'" );
        for ( const InitLayer& l : m.init ) {
            if ( l.kind == InitKind::Copy && doc.findMatrix( l.arg ) < 0 )
                error( l.line, 1, "matrix '" + m.name + "' copies from unknown matrix '" + l.arg + "'" );
            if ( l.kind == InitKind::Envelope && !l.arg.empty() && !doc.isEnvelopeMatrix( l.arg ) )
                error( l.line, 1, "matrix '" + m.name + "' initializes from unknown envelope slot '" + l.arg + "'" );
            if ( l.kind == InitKind::Random && !l.scale.empty() ) {
                const ParameterDecl* sp = doc.parameter( l.scale );
                if ( !sp )
                    error( l.line, 1, "matrix '" + m.name + "' scales its noise by unknown parameter '" + l.scale + "'" );
                else if ( sp->type.kind != ScalarKind::Numeric )
                    error( l.line, 1, "matrix '" + m.name + "' scales its noise by non-numeric parameter '" + l.scale + "'" );
            }
        }
    }

    std::vector<std::pair<std::string, int>> seen;
    for ( const MatrixDecl& m : doc.matrices ) {
        const std::string& name = m.fileName();
        bool dup = false;
        for ( const auto& [n, line] : seen )
            if ( n == name ) { dup = true; break; }
        if ( dup )
            error( m.line, 1, "file name '" + name + "' is declared by more than one matrix" );
        else
            seen.emplace_back( name, m.line );
    }
}

/**
 * @brief Checks `dt_default`'s type and every derived formula's identifiers.
 * Derived formulas are evaluated at setup and after every edit, so each
 * identifier must be a built-in scalar or a parameter declared earlier, and never
 * one of the per-step time built-ins (`t`, `dt`, `t_max`, `w`).
 */
void Parser::validateParameters() {
    const SystemDocument& doc = result_.document;
    for ( std::size_t pi = 0; pi < doc.params.size(); ++pi ) {
        const ParameterDecl& p = doc.params[pi];
        if ( p.name == "dt_default"
             && ( p.type.kind != ScalarKind::Numeric
                  || ( !p.type.numeric.empty() && ( p.type.primary() == DSL::VectorType::Complex64
                                                    || p.type.primary() == DSL::VectorType::Complex32 ) ) ) )
            error( p.line, 1, "'dt_default' is the reserved default-timestep parameter and must be real (float64)" );
        if ( !p.derived_formula ) continue;
        forEachFormulaIdentifier( *p.derived_formula, [&]( const ExprAst& id ) {
            if ( id.text == "t" || id.text == "dt" || id.text == "t_max" || id.text == "w" ) {
                error( p.line, 1, "derived parameter '" + p.name + "': '" + id.text
                                      + "' changes during a run; derived parameters are evaluated at setup and "
                                        "after edits, not per step" );
                return;
            }
            if ( isBuiltinScalar( id.text ) ) return;
            const int j = doc.findParameter( id.text );
            if ( j < 0 )
                error( p.line, 1, "derived parameter '" + p.name + "': unknown identifier '" + id.text
                                      + "' (neither a built-in scalar nor a declared parameter)" );
            else if ( (std::size_t)j >= pi )
                error( p.line, 1, "derived parameter '" + p.name + "': '" + id.text
                                      + "' is declared later (formulas evaluate in declaration order)" );
        } );
    }
}

/**
 * @brief Validates kernel and hook bodies: accessor legality and binding lists.
 * `in()` / `out()` are reserved for state matrices. A bare reference to an
 * auxiliary or input matrix becomes a read input unless an accessor already binds
 * it, so a state name surviving the accessor scan is a bare use and an error.
 */
void Parser::validateBodies() {
    SystemDocument& doc = result_.document;
    const auto check_bindings = [&]( const std::vector<BindingDecl>& bindings, const std::string& where ) {
        for ( const BindingDecl& b : bindings ) {
            const int mi = doc.findMatrix( b.name );
            if ( mi < 0 ) {
                error( b.line, 1, where + ": unknown matrix '" + b.name + "'" );
            } else if ( doc.matrices[(std::size_t)mi].role != MatrixRole::State ) {
                error( b.line, 1, where + ": '" + std::string( b.is_output ? "out" : "in" ) + "(" + b.name
                                      + ")' is only valid for a state matrix" );
            }
        }
    };
    const auto add_bare = [&]( std::vector<BindingDecl>& bindings, const std::vector<std::string>& ids ) {
        for ( const std::string& id : ids ) {
            if ( doc.findMatrix( id ) < 0 ) continue;
            bool present = false;
            for ( const BindingDecl& b : bindings )
                if ( b.name == id ) { present = true; break; }
            if ( present ) continue;
            BindingDecl b;
            b.name = id;
            b.is_output = false;
            bindings.push_back( std::move( b ) );
        }
    };

    for ( KernelBlock& k : doc.kernels ) {
        const std::string where = std::string( "kernel '" ) + kernelKindName( k.kind ) + "'";
        check_bindings( k.inputs, where );
        check_bindings( k.outputs, where );
        std::vector<std::string> ids;
        std::vector<BindingDecl> in, out;
        scanBody( k.body, k.line + 1, in, out, ids );
        if ( k.kind != KernelKind::Compute )
            for ( const std::string& id : ids )
                if ( DSL::isStencilFunction( id ) )
                    error( k.line, 1, where + ": built-in stencil '" + id +
                                          "' is only valid in the -- Kernel -- block" );
        for ( const std::string& id : ids ) {
            const int mi = doc.findMatrix( id );
            if ( mi >= 0 && doc.matrices[(std::size_t)mi].role == MatrixRole::State )
                error( k.line, 1, where + ": state matrix '" + id + "' must be accessed with in()/out()" );
        }
        add_bare( k.inputs, ids );
        std::unordered_set<std::string> seen;
        k.scalars.clear();
        k.identifiers.clear();
        std::unordered_set<std::string> seen_ids;
        for ( const std::string& id : ids ) {
            if ( seen_ids.insert( id ).second ) k.identifiers.push_back( id );
            if ( doc.findParameter( id ) >= 0 && seen.insert( id ).second ) k.scalars.push_back( id );
        }
    }
    if ( doc.summation ) {
        check_bindings( doc.summation->bindings, "summation hook" );
        std::vector<std::string> ids;
        std::vector<BindingDecl> in, out;
        scanBody( doc.summation->body, doc.summation->line + 1, in, out, ids );
        for ( const std::string& id : ids )
            if ( DSL::isStencilFunction( id ) )
                error( doc.summation->line, 1, "summation hook: built-in stencil '" + id +
                                                   "' is only valid in the -- Kernel -- block" );
        for ( const std::string& id : ids ) {
            const int mi = doc.findMatrix( id );
            if ( mi >= 0 && doc.matrices[(std::size_t)mi].role == MatrixRole::State )
                error( doc.summation->line, 1, "summation hook: state matrix '" + id + "' must be accessed with in()/out()" );
        }
        add_bare( doc.summation->bindings, ids );
    }
}

/**
 * @brief Synthesizes the 1-D `<name>_amp` / `<name>_amp_next` buffers of every
 *        `& envelope` matrix.
 */
void Parser::synthesizeEnvelopeAmplitudes() {
    SystemDocument& doc = result_.document;
    std::vector<MatrixDecl> synth;
    for ( const MatrixDecl& env : doc.matrices ) {
        if ( !env.envelope ) continue;
        for ( const char* suffix : { "_amp", "_amp_next" } ) {
            const std::string name = env.name + suffix;
            if ( matrix_line_.count( name ) ) {
                error( env.line, 1, "matrix '" + name + "' is synthesized from the '& envelope' declaration of '"
                                        + env.name + "' and must not be declared by hand" );
                continue;
            }
            MatrixDecl d;
            d.name = name;
            d.types = { DSL::VectorType::Complex64, DSL::VectorType::Complex32 };
            d.role = MatrixRole::Auxiliary;
            d.default_text = "0.0";
            d.line = env.line;
            synth.push_back( std::move( d ) );
            matrix_line_[name] = env.line;
        }
    }
    for ( MatrixDecl& d : synth ) doc.matrices.push_back( std::move( d ) );
}

/**
 * @brief Synthesizes the `<matrix>_fft` spectrum slot of every `& fft` matrix.
 * The child is a complex auxiliary grid buffer flagged `& output`, carrying the
 * owner's `only_when` gate and label; it is never hand-declared.
 */
void Parser::synthesizeFftSpectra() {
    SystemDocument& doc = result_.document;
    std::vector<MatrixDecl> synth;
    for ( const MatrixDecl& owner : doc.matrices ) {
        if ( !owner.fft ) continue;
        const std::string name = owner.name + "_fft";
        if ( matrix_line_.count( name ) ) {
            error( owner.line, 1, "matrix '" + name + "' is synthesized from the '& fft' declaration of '"
                                      + owner.name + "' and must not be declared by hand" );
            continue;
        }
        MatrixDecl d;
        d.name = name;
        d.types = { DSL::VectorType::Complex64, DSL::VectorType::Complex32 };
        d.role = MatrixRole::Auxiliary;
        d.output = true;
        d.fft_target = owner.name;
        d.only_when = owner.only_when;
        d.label = owner.label.empty() ? name : owner.label + " FFT";
        d.line = owner.line;
        synth.push_back( std::move( d ) );
        matrix_line_[name] = owner.line;
    }
    for ( MatrixDecl& d : synth ) doc.matrices.push_back( std::move( d ) );
}

/**
 * @brief Rebuilds the four name-to-index maps from the declaration lists.
 */
void Parser::buildIndexes() {
    SystemDocument& doc = result_.document;
    doc.param_index.clear();
    doc.matrix_index.clear();
    doc.guard_index.clear();
    doc.observable_index.clear();
    for ( std::size_t i = 0; i < doc.params.size(); ++i ) doc.param_index.emplace( doc.params[i].name, (int)i );
    for ( std::size_t i = 0; i < doc.matrices.size(); ++i ) doc.matrix_index.emplace( doc.matrices[i].name, (int)i );
    for ( std::size_t i = 0; i < doc.guards.size(); ++i ) doc.guard_index.emplace( doc.guards[i].name, (int)i );
    for ( std::size_t i = 0; i < doc.observables.size(); ++i )
        doc.observable_index.emplace( doc.observables[i].name, (int)i );
}

/**
 * @brief Scans every line, then synthesizes and validates the document.
 * A kernel or hook body is verbatim Slang up to the next section marker, so `#if`
 * and `//` inside it belong to the body and never reach the line scanner.
 * @return [SystemParseResult] TODO
 * @note A file with no `-- System --` name is named after its source: the
 *       embedded built-in name or the caller's file path.
 */
SystemParseResult Parser::run() {
    const std::vector<Line> lines = splitLines( text_ );
    raw_lines_.reserve( lines.size() );
    for ( const Line& l : lines ) raw_lines_.push_back( l.text );

    Section section = Section::None;
    for ( std::size_t li = 0; li < lines.size(); ++li ) {
        const Line& line = lines[li];
        const int line_no = (int)li + 1;
        const std::string t = trim( line.text );

        if ( t.empty() || t.rfind( "//", 0 ) == 0 ) {
            flushDeclaration();
            continue;
        }
        if ( t[0] == '#' ) {
            flushDeclaration();
            error( line_no, 1, "'#' is reserved for the kernel preprocessor; use '//' for comments" );
            continue;
        }

        std::string sec;
        if ( isSectionMarker( line.text, sec ) ) {
            flushDeclaration();
            KernelKind kind = KernelKind::Compute;
            bool is_kernel = false;
            if ( sec == "kernel" || sec == "kernel compute" ) { kind = KernelKind::Compute; is_kernel = true; }
            else if ( sec == "kernel ssfm linear" ) { kind = KernelKind::SsfmLinear; is_kernel = true; }
            else if ( sec == "kernel ssfm nonlinear" ) { kind = KernelKind::SsfmNonlinear; is_kernel = true; }
            else if ( sec == "kernel ssfm independent" ) { kind = KernelKind::SsfmIndependent; is_kernel = true; }

            if ( is_kernel || sec == "summation hook" ) {
                std::size_t next = li + 1;
                std::string dummy;
                while ( next < lines.size() && !isSectionMarker( lines[next].text, dummy ) ) ++next;
                std::size_t body_start = line.offset + line.raw_len + 1;
                if ( body_start > text_.size() ) body_start = text_.size();
                const std::size_t body_end = ( next < lines.size() ) ? lines[next].offset : text_.size();
                std::string body = text_.substr( body_start, body_end - body_start );
                if ( is_kernel ) addKernel( kind, body, line_no );
                else addSummation( body, line_no );
                li = ( next == 0 ) ? li : next - 1;
                section = Section::None;
                continue;
            }

            if ( sec == "system" ) section = Section::System;
            else if ( sec == "parameters" ) section = Section::Parameters;
            else if ( sec == "matrices" ) section = Section::Matrices;
            else if ( sec == "envelopes" ) {
                error( line_no, 1, "the '-- Envelopes --' section is retired: declare an envelope with '& envelope' on an input matrix" );
                section = Section::None;
            }
            else if ( sec == "guards" ) section = Section::Guards;
            else if ( sec == "observables" ) section = Section::Observables;
            else if ( sec == "units" ) section = Section::Units;
            else {
                error( line_no, 1, "unknown section '-- " + sec + " --'" );
                section = Section::None;
            }
            continue;
        }

        const std::string code = trim( stripTrailingComment( t ) );
        if ( code.empty() ) {
            flushDeclaration();
            continue;
        }
        if ( code[0] == '&' ) {
            continueDeclaration( code, line_no );
            continue;
        }
        flushDeclaration();

        if ( section == Section::None ) {
            error( line_no, 1, "declaration outside of a section" );
            continue;
        }

        switch ( section ) {
            case Section::System:      parseSystemLine( code, line_no ); break;
            case Section::Units:       parseUnitLine( code, line_no ); break;
            case Section::Guards:      parseGuard( code, line_no ); break;
            case Section::Parameters:
            case Section::Matrices:
            case Section::Observables: beginDeclaration( section, code, line_no ); break;
            case Section::None:        break;
        }
    }
    flushDeclaration();

    if ( result_.document.name.empty() && source_ != "<system>" ) result_.document.name = source_;

    synthesizeEnvelopeAmplitudes();
    synthesizeFftSpectra();
    buildIndexes();
    validate();
    return std::move( result_ );
}

}

SystemParseResult parseSystemSource( const std::string& text, const std::string& source_name ) {
    Parser parser( text, source_name );
    return parser.run();
}

std::string formatDiagnostic( const Diagnostic& d, const std::string& source_name ) {
    const std::string src = source_name.empty() ? std::string( "<system>" ) : source_name;
    std::ostringstream oss;
    oss << src << ":" << d.line << ":" << d.column << ": error: " << d.message;
    if ( !d.source_line.empty() ) oss << "\n    " << trim( d.source_line );
    return oss.str();
}

std::string formatDiagnostics( const std::vector<Diagnostic>& ds, const std::string& source_name ) {
    std::ostringstream oss;
    for ( std::size_t i = 0; i < ds.size(); ++i ) {
        if ( i ) oss << "\n";
        oss << formatDiagnostic( ds[i], source_name );
    }
    return oss.str();
}

}
