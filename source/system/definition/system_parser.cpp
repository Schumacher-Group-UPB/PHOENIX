// One parser for embedded built-in system files and external files:
// line-oriented sections -> `SystemDocument`, with a collected-diagnostic error
// report (file:line:column + source line) instead of throwing on the first
// problem. The hot loop never touches this module: the document is parsed once
// at startup and exposes precomputed name -> index lookups.

#include "system/definition/system_document.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace PHOENIX::System {

namespace {

std::string trim( const std::string& s ) {
    auto not_space = []( unsigned char c ) { return !std::isspace( c ); };
    std::size_t b = 0;
    while ( b < s.size() && std::isspace( static_cast<unsigned char>( s[b] ) ) ) ++b;
    std::size_t e = s.size();
    while ( e > b && std::isspace( static_cast<unsigned char>( s[e - 1] ) ) ) --e;
    return s.substr( b, e - b );
}

std::string toLower( std::string s ) {
    for ( char& c : s ) c = static_cast<char>( std::tolower( static_cast<unsigned char>( c ) ) );
    return s;
}

std::string toUpper( std::string s ) {
    for ( char& c : s ) c = static_cast<char>( std::toupper( static_cast<unsigned char>( c ) ) );
    return s;
}

bool iequals( const std::string& a, const std::string& b ) {
    if ( a.size() != b.size() ) return false;
    for ( std::size_t i = 0; i < a.size(); ++i )
        if ( std::tolower( static_cast<unsigned char>( a[i] ) ) != std::tolower( static_cast<unsigned char>( b[i] ) ) )
            return false;
    return true;
}

bool isIdentStart( char c ) {
    return std::isalpha( static_cast<unsigned char>( c ) ) || c == '_';
}
bool isIdentChar( char c ) {
    return std::isalnum( static_cast<unsigned char>( c ) ) || c == '_';
}
bool isIdentifier( const std::string& s ) {
    if ( s.empty() || !isIdentStart( s[0] ) ) return false;
    for ( char c : s )
        if ( !isIdentChar( c ) ) return false;
    return true;
}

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

std::vector<std::string> splitWhitespace( const std::string& s ) {
    std::vector<std::string> out;
    std::istringstream iss( s );
    std::string tok;
    while ( iss >> tok ) out.push_back( tok );
    return out;
}

// Quote-aware whitespace split: a double/single-quoted token is kept whole
// without its surrounding quotes, so `label "Debug: RK error"` survives.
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

// Collapse runs of whitespace to single spaces (section-name canonicalisation).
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

bool isReservedName( const std::string& s ) {
    return s == "arguments" || s == "i" || s == "row_stride" || s == "stage_stride"
        || s == "local_tid" || s == "group_id" || s == "tid" || s == "complex"
        || s == "Arguments" || s == "in" || s == "out" || s == "matrix"
        || s == "state" || s == "input" || s == "output" || s == "auxiliary";
}

struct Line {
    std::string text;
    std::size_t offset = 0;
    std::size_t raw_len = 0; // excludes the trailing '\n'
};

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

bool isCommentOrBlank( const std::string& line ) {
    const std::string t = trim( line );
    return t.empty() || t[0] == '#' || t.rfind( "//", 0 ) == 0;
}

// `-- Name --` -> "name" (lowercased, whitespace-collapsed). Returns false when
// the line is not a section marker.
bool isSectionMarker( const std::string& line, std::string& name_out ) {
    const std::string t = trim( line );
    if ( t.size() < 4 || t.rfind( "--", 0 ) != 0 || t.substr( t.size() - 2 ) != "--" ) return false;
    name_out = toLower( collapseWhitespace( trim( t.substr( 2, t.size() - 4 ) ) ) );
    return true;
}

struct Tok {
    enum class Kind { Ident, Number, Op, LParen, RParen, Comma, End };
    Kind kind = Kind::End;
    std::string text;
    int col = 0;
};

bool isComparisonOp( const std::string& s ) {
    return s == "==" || s == "!=" || s == "<" || s == "<=" || s == ">" || s == ">=";
}

// Tokenize an expression body. On an unknown character, sets `err` and returns
// false. `line` is used only to fill the token columns.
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
            // Two-character operators first.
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

// Recursive-descent reader. Two entry points share the token stream:
// `guard()` (boolean) and `formula()` (arithmetic).
struct ExprReader {
    const std::vector<Tok>& t;
    std::size_t pos = 0;
    int line = 0;
    std::string err;
    int err_col = 0;

    bool atEnd() const { return pos >= t.size() || t[pos].kind == Tok::Kind::End; }
    const Tok& cur() const { return t[pos < t.size() ? pos : t.size() - 1]; }

    void fail( const std::string& m ) {
        if ( err.empty() ) {
            err = m;
            err_col = cur().col;
        }
    }

    bool acceptIdent( const char* id ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, id ) ) { ++pos; return true; }
        return false;
    }
    bool acceptOp( const char* op ) {
        if ( !atEnd() && cur().kind == Tok::Kind::Op && cur().text == op ) { ++pos; return true; }
        return false;
    }
    bool accept( Tok::Kind k ) {
        if ( !atEnd() && cur().kind == k ) { ++pos; return true; }
        return false;
    }

    ExprAst make( ExprAst::Kind k, std::string text = {}, std::string op = {} ) {
        ExprAst e;
        e.kind = k;
        e.text = std::move( text );
        e.op = std::move( op );
        e.line = line;
        return e;
    }

    bool guard( ExprAst& out ) {
        if ( !parseOr( out ) ) return false;
        if ( !atEnd() ) { fail( "unexpected token '" + cur().text + "'" ); return false; }
        return true;
    }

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

        // `x not empty`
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
        // `x empty`
        if ( !atEnd() && cur().kind == Tok::Kind::Ident && iequals( cur().text, "empty" ) ) {
            ++pos;
            out = make( ExprAst::Kind::Empty, name );
            return true;
        }
        // `x <op> value`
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
        // bare presence test
        out = make( ExprAst::Kind::Present, name );
        return true;
    }

    bool formula( ExprAst& out ) {
        if ( !parseAdd( out ) ) return false;
        if ( !atEnd() ) { fail( "unexpected token '" + cur().text + "'" ); return false; }
        return true;
    }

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

// Walk a verbatim kernel/summation body, skipping comments and string/char
// literals. Records every `in(<name>)` / `out(<name>)` accessor and every other
// identifier (used to resolve which declared parameters the body references).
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

// Parse `[0, inf)` / `(0, 1]`; consumes the range from `s`.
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

std::string stripQuotes( std::string s ) {
    s = trim( s );
    if ( s.size() >= 2 && ( ( s.front() == '"' && s.back() == '"' ) || ( s.front() == '\'' && s.back() == '\'' ) ) )
        s = s.substr( 1, s.size() - 2 );
    return s;
}

// Leading value token (quoted string or a run up to whitespace / range / set).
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

enum class Section { None, System, Parameters, Matrices, Guards, Observables };

class Parser {
   public:
    Parser( std::string text, std::string source_name )
        : text_( std::move( text ) ), source_( std::move( source_name ) ) {
        if ( source_.empty() ) source_ = "<system>";
    }

    SystemParseResult run();

   private:
    void error( int line, int col, const std::string& message ) {
        Diagnostic d;
        d.line = line;
        d.column = col;
        d.message = message;
        if ( line >= 1 && (std::size_t)line <= raw_lines_.size() ) d.source_line = raw_lines_[(std::size_t)( line - 1 )];
        result_.diagnostics.push_back( std::move( d ) );
    }

    // Uniqueness is per declaration kind: a parameter, matrix and guard live in
    // separate namespaces. An `& envelope` matrix IS the slot, named after the
    // matrix, so there is no separate envelope-slot namespace.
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

    // Section line handlers
    void parseSystemLine( const Line& line, int line_no );
    void parseParameter( const Line& line, int line_no );
    void parseMatrix( const Line& line, int line_no );
    void parseGuard( const Line& line, int line_no );
    void parseObservable( const Line& line, int line_no );

    // Kernel / hook blocks
    void addKernel( KernelKind kind, const std::string& body, int line_no );
    void addSummation( const std::string& body, int line_no );

    // Helpers
    bool parseTypeList( const std::string& type_text, int line_no, TypeDecl& out );
    bool parseMatrixTypes( const std::string& type_text, int line_no, std::vector<DSL::VectorType>& out );
    bool parseRange( std::string& s, int line_no, Range& out );
    bool parseSet( std::string& s, int line_no, std::vector<std::string>& out );
    bool parseGuardExpr( const std::string& text, int line_no, ExprAst& out );
    bool parseFormulaExpr( const std::string& text, int line_no, ExprAst& out );

    void validate();
    void buildIndexes();
    // Synthesize `<name>_amp` / `<name>_amp_next` for every `& envelope` matrix.
    // Run before buildIndexes()/validate().
    void synthesizeEnvelopeAmplitudes();
    void synthesizeFftSpectra();
    bool symbolExists( const std::string& name ) const;
    void validateExprSymbols( const ExprAst& e, const std::string& where );

    std::string text_;
    std::string source_;
    SystemParseResult result_;
    std::vector<std::string> raw_lines_;
    // Per-kind namespaces (see declare()).
    std::map<std::string, int> param_line_;
    std::map<std::string, int> matrix_line_;
    std::map<std::string, int> guard_line_;
    std::map<std::string, int> observable_line_;
};

bool Parser::parseTypeList( const std::string& type_text, int line_no, TypeDecl& out ) {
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

bool Parser::parseMatrixTypes( const std::string& type_text, int line_no, std::vector<DSL::VectorType>& out ) {
    TypeDecl td;
    if ( !parseTypeList( type_text, line_no, td ) ) return false;
    if ( td.kind != ScalarKind::Numeric ) {
        error( line_no, 1, "matrix datatype must be numeric (got bool/string)" );
        return false;
    }
    out = std::move( td.numeric );
    return true;
}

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

// --- expressions -----------------------------------------------------------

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

void Parser::parseSystemLine( const Line& line, int line_no ) {
    const std::string t = trim( line.text );
    const std::size_t colon = t.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'key : value'" ); return; }
    const std::string key = toLower( trim( t.substr( 0, colon ) ) );
    const std::string value = stripQuotes( trim( t.substr( colon + 1 ) ) );
    SystemDocument& doc = result_.document;
    if ( key == "name" ) doc.name = value;
    else if ( key == "version" ) doc.version = value;
    else if ( key == "generator" ) doc.generator = value;
    else error( line_no, 1, "unknown system key '" + key + "' (expected name/version/generator)" );
}

void Parser::parseParameter( const Line& line, int line_no ) {
    const std::string t = trim( line.text );
    const std::size_t colon = t.find( ':' );
    if ( colon == std::string::npos ) {
        error( line_no, 1, "expected 'name : <type> = <default>'" );
        return;
    }
    const std::string name = trim( t.substr( 0, colon ) );
    std::string rhs = trim( t.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid parameter name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }

    ParameterDecl d;
    d.name = name;
    d.line = line_no;

    // Derived formula: `name : FORMULA(<expr>)`.
    if ( toUpper( rhs ).rfind( "FORMULA", 0 ) == 0 ) {
        std::string expr = trim( rhs.substr( 7 ) );
        if ( !expr.empty() && expr.front() == '(' ) {
            if ( expr.back() != ')' ) error( line_no, 1, "unbalanced parentheses in FORMULA(...)" );
            else expr = trim( expr.substr( 1, expr.size() - 2 ) );
        }
        if ( expr.empty() ) { error( line_no, 1, "FORMULA(...) needs an expression" ); return; }
        ExprAst ast;
        if ( !parseFormulaExpr( expr, line_no, ast ) ) return;
        d.derived_formula = std::move( ast );
        if ( !declare( param_line_, name, line_no, "parameter" ) ) return;
        result_.document.params.push_back( std::move( d ) );
        return;
    }

    const std::size_t eq = rhs.find( '=' );
    if ( eq == std::string::npos ) { error( line_no, 1, "expected '=' before the default value" ); return; }
    const std::string type_text = trim( rhs.substr( 0, eq ) );
    std::string rest = trim( rhs.substr( eq + 1 ) );
    if ( !parseTypeList( type_text, line_no, d.type ) ) return;

    std::string remaining;
    d.default_text = takeValueToken( rest, remaining );
    if ( d.default_text.empty() ) { error( line_no, 1, "missing default value for '" + name + "'" ); return; }
    remaining = trim( remaining );

    if ( !remaining.empty() && ( remaining[0] == '[' || remaining[0] == '(' ) ) {
        Range r;
        if ( !parseRange( remaining, line_no, r ) ) return;
        d.range = r;
    } else if ( !remaining.empty() && remaining[0] == '{' ) {
        if ( !parseSet( remaining, line_no, d.set ) ) return;
    }

    // Attribute tail, tokenized quote-aware so a `description "..."` may contain
    // spaces (splitWhitespace would tear it apart). A quoted token is kept whole
    // without its surrounding quotes.
    std::vector<std::string> attrs;
    {
        const std::string s = trim( remaining );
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
                attrs.push_back( std::move( v ) );
            } else {
                std::size_t j = i;
                while ( j < s.size() && !std::isspace( static_cast<unsigned char>( s[j] ) ) ) ++j;
                attrs.push_back( s.substr( i, j - i ) );
                i = j;
            }
        }
    }
    for ( std::size_t i = 0; i < attrs.size(); ++i ) {
        const std::string& a = attrs[i];
        if ( a == "unit" ) {
            if ( i + 1 >= attrs.size() ) { error( line_no, 1, "'unit' needs a value" ); return; }
            d.unit = attrs[++i];
        } else if ( a == "description" || a == "desc" ) {
            if ( i + 1 >= attrs.size() ) { error( line_no, 1, "'description' needs a value" ); return; }
            d.description = attrs[++i];
        } else if ( a == "example" || a == "examples" ) {
            if ( i + 1 >= attrs.size() ) { error( line_no, 1, "'example' needs a value" ); return; }
            d.examples.push_back( attrs[++i] );
        } else if ( a == "live" ) d.live = true;
        else if ( a == "restart" ) d.restart = true;
        else if ( a == "structural" ) d.structural = true;
        else { error( line_no, 1, "unknown parameter attribute '" + a + "'" ); return; }
    }

    if ( !declare( param_line_, name, line_no, "parameter" ) ) return;
    result_.document.params.push_back( std::move( d ) );
}

void Parser::parseMatrix( const Line& line, int line_no ) {
    const std::string t = trim( line.text );
    const std::size_t colon = t.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'name : <type> & matrix & ...'" ); return; }
    const std::string name = trim( t.substr( 0, colon ) );
    const std::string rhs = trim( t.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid matrix name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }

    MatrixDecl d;
    d.name = name;
    d.line = line_no;

    const std::vector<std::string> segments = splitChar( rhs, '&' );
    if ( segments.empty() ) { error( line_no, 1, "missing datatype for matrix '" + name + "'" ); return; }
    if ( !parseMatrixTypes( trim( segments[0] ), line_no, d.types ) ) return;

    bool has_matrix_marker = false;
    bool role_set = false;
    for ( std::size_t s = 1; s < segments.size(); ++s ) {
        const std::vector<std::string> toks = splitAttrs( trim( segments[s] ) );
        if ( toks.empty() ) { error( line_no, 1, "empty '&' attribute on matrix '" + name + "'" ); return; }
        const std::string& key = toks[0];

        if ( key == "matrix" ) {
            has_matrix_marker = true;
        } else if ( key == "envelope" ) {
            d.envelope = true;
        } else if ( key == "state" || key == "input" || key == "auxiliary" ) {
            if ( role_set ) { error( line_no, 1, "matrix '" + name + "' declares more than one role" ); return; }
            MatrixRole role = MatrixRole::Auxiliary;
            matrixRoleFromString( key, role );
            d.role = role;
            role_set = true;
        } else if ( key == "output" ) {
            d.output = true;
            if ( toks.size() == 2 ) {
                d.output_name = toks[1];
            } else if ( toks.size() > 2 ) {
                error( line_no, 1, "'output' takes at most one file name on matrix '" + name + "'" );
                return;
            }
        } else if ( key == "output_name" ) {
            if ( toks.size() != 2 ) { error( line_no, 1, "'output_name' needs exactly one file name" ); return; }
            d.output_name = toks[1];
        } else if ( key == "optional" ) {
            d.optional = true;
        } else if ( key == "regen" ) {
            d.regen = true;
        } else if ( key == "normalize" ) {
            d.normalize = true;
        } else if ( key == "default" ) {
            if ( toks.size() < 2 ) { error( line_no, 1, "'default' needs a value on matrix '" + name + "'" ); return; }
            std::string value = toks[1];
            for ( std::size_t k = 2; k < toks.size(); ++k ) value += " " + toks[k];
            d.default_text = value;
            InitLayer layer;
            layer.kind = InitKind::Default;
            layer.arg = value;
            layer.line = line_no;
            d.init.push_back( std::move( layer ) );
        } else if ( key == "fft" ) {
            // `& fft` (spectrum only) or `& fft mask <matrix>` (with a filter mask).
            d.fft = true;
            if ( toks.size() == 2 && toks[1] == "mask" ) {
                error( line_no, 1, "'& fft mask' needs a matrix name on '" + name + "'" );
                return;
            }
            if ( toks.size() >= 2 ) {
                if ( toks.size() != 3 || toks[1] != "mask" ) {
                    error( line_no, 1, "expected '& fft' or '& fft mask <matrix>' on matrix '" + name + "'" );
                    return;
                }
                d.fft_mask = toks[2];
            }
        } else if ( key == "error_exclude" ) {
            d.error_exclude = true;
        } else if ( key == "label" ) {
            if ( toks.size() != 2 ) { error( line_no, 1, "'label' needs exactly one value (quote it to include spaces)" ); return; }
            d.label = toks[1];
        } else if ( key == "only_when" ) {
            if ( toks.size() != 2 ) { error( line_no, 1, "'only_when' needs exactly one guard name" ); return; }
            d.only_when = toks[1];
        } else if ( key == "init" ) {
            if ( toks.size() < 2 ) { error( line_no, 1, "'init' needs a kind" ); return; }
            InitLayer layer;
            layer.line = line_no;
            const std::string& kind = toks[1];
            if ( kind == "envelope" ) {
                layer.kind = InitKind::Envelope;
                if ( toks.size() >= 3 ) layer.arg = toks[2];
            } else if ( kind == "file" ) {
                layer.kind = InitKind::File;
                for ( std::size_t k = 2; k < toks.size(); ++k ) layer.arg += ( k == 2 ? "" : " " ) + toks[k];
                if ( layer.arg.empty() ) { error( line_no, 1, "'init file' needs a path" ); return; }
            } else if ( kind == "empty" ) {
                layer.kind = InitKind::Empty;
            } else if ( kind == "random" ) {
                layer.kind = InitKind::Random;
                if ( toks.size() >= 3 ) layer.arg = toks[2];
            } else if ( kind == "copy" ) {
                layer.kind = InitKind::Copy;
                if ( toks.size() != 3 ) { error( line_no, 1, "'init copy' needs exactly one matrix name" ); return; }
                layer.arg = toks[2];
            } else {
                error( line_no, 1, "unknown init kind '" + kind + "'" );
                return;
            }
            d.init.push_back( std::move( layer ) );
        } else if ( key == "group" ) {
            if ( toks.size() != 2 ) { error( line_no, 1, "'group' needs exactly one tag" ); return; }
            d.group = toks[1];
        } else if ( key == "count" ) {
            if ( toks.size() != 2 ) { error( line_no, 1, "'count' needs exactly one integer" ); return; }
            char* end = nullptr;
            const long v = std::strtol( toks[1].c_str(), &end, 10 );
            if ( end == toks[1].c_str() || *end != '\0' || v < 1 ) {
                error( line_no, 1, "'count' must be a positive integer" );
                return;
            }
            d.group_count = (int)v;
        } else {
            error( line_no, 1, "unknown matrix attribute '" + key + "'" );
            return;
        }
    }

    if ( !has_matrix_marker ) {
        error( line_no, 1, "matrix '" + name + "' must be declared with '& matrix'" );
        return;
    }
    if ( !role_set ) d.role = d.output ? MatrixRole::Output : MatrixRole::Auxiliary;
    if ( d.only_when ) d.optional = true;

    if ( !declare( matrix_line_, name, line_no, "matrix" ) ) return;
    result_.document.matrices.push_back( std::move( d ) );
}

void Parser::parseGuard( const Line& line, int line_no ) {
    const std::string t = trim( line.text );
    const std::size_t colon = t.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'NAME : <boolean expression>'" ); return; }
    const std::string name = trim( t.substr( 0, colon ) );
    const std::string rhs = trim( t.substr( colon + 1 ) );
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

void Parser::parseObservable( const Line& line, int line_no ) {
    const std::string t = trim( line.text );
    const std::size_t colon = t.find( ':' );
    if ( colon == std::string::npos ) {
        error( line_no, 1, "expected 'NAME : <reducer> <expression> [unit <u>] [every <n>] [key <scalar|analysis>]'" );
        return;
    }
    const std::string name = trim( t.substr( 0, colon ) );
    const std::string rhs  = trim( t.substr( colon + 1 ) );
    if ( !isIdentifier( name ) ) { error( line_no, 1, "invalid observable name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( rhs.empty() ) { error( line_no, 1, "observable '" + name + "' has no definition" ); return; }

    const std::vector<std::string> toks = splitWhitespace( rhs );
    if ( toks.empty() ) { error( line_no, 1, "observable '" + name + "' has no reducer" ); return; }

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
        if ( tok == "unit" && k + 1 < toks.size() ) { o.unit = toks[++k]; continue; }
        if ( tok == "every" && k + 1 < toks.size() ) {
            o.every = std::atoi( toks[++k].c_str() );
            if ( o.every < 1 ) o.every = 1;
            continue;
        }
        if ( tok == "key" && k + 1 < toks.size() ) {
            o.key = toLower( toks[++k] );
            if ( o.key != "scalar" && o.key != "analysis" ) {
                error( line_no, 1, "observable '" + name + "': key must be 'scalar' or 'analysis'" );
                return;
            }
            continue;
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

    if ( !declare( observable_line_, name, line_no, "observable" ) ) return;
    result_.document.observables.push_back( std::move( o ) );
}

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
    block.body = body;
    std::vector<std::string> ids;
    scanBody( body, line_no + 1, block.inputs, block.outputs, ids );
    doc.kernels.push_back( std::move( block ) );
}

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

bool Parser::symbolExists( const std::string& name ) const {
    const SystemDocument& doc = result_.document;
    return doc.findParameter( name ) >= 0 || doc.findMatrix( name ) >= 0
        || doc.findGuard( name ) >= 0;
}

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

void Parser::validate() {
    SystemDocument& doc = result_.document;

    // Kernel set: a compute block is required; SSFM blocks are all-or-nothing.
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

    // Matrix cross-references.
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
        }
    }

    // Output names must be unique: they are on-disk file names, so two matrices
    // resolving to the same name would overwrite each other.
    {
        std::vector<std::pair<std::string, int>> seen; // name -> first line
        for ( const MatrixDecl& m : doc.matrices ) {
            const std::string name = m.output_name.empty() ? m.name : m.output_name;
            bool dup = false;
            for ( const auto& [n, line] : seen )
                if ( n == name ) { dup = true; break; }
            if ( dup )
                error( m.line, 1, "output name '" + name + "' is declared by more than one matrix" );
            else
                seen.emplace_back( name, m.line );
        }
    }

    // An envelope IS a matrix, so there is no separate target to validate.

    for ( const GuardDecl& g : doc.guards ) validateExprSymbols( g.expr, "guard '" + g.name + "'" );

    // Kernel accessors: in()/out() bind state matrices only, and the referenced
    // matrix must be declared. Also record the declared parameters the body
    // references (the emitter consumes this list).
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
    // Bare matrix references (auxiliary/input matrices such as `dW` or `n_plus`
    // are accessed by name, not through in()/out(), which are reserved for state
    // matrices). Record them as read inputs unless the matrix is already bound by
    // an accessor.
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
        // A state matrix is reachable only through in()/out(). A bare state
        // reference (the accessor scanner consumes its target, so a state name
        // surviving in `ids` is bare) is a document error.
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
        for ( const std::string& id : ids ) {
            const int mi = doc.findMatrix( id );
            if ( mi >= 0 && doc.matrices[(std::size_t)mi].role == MatrixRole::State )
                error( doc.summation->line, 1, "summation hook: state matrix '" + id + "' must be accessed with in()/out()" );
        }
        add_bare( doc.summation->bindings, ids );
    }
}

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

// Synthesize the child spectrum slot `<matrix>_fft` for every `& fft` matrix:
// a complex auxiliary full-grid buffer, `& output` by default, holding the
// owning matrix's k-space spectrum. Never hand-declared.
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

SystemParseResult Parser::run() {
    const std::vector<Line> lines = splitLines( text_ );
    raw_lines_.reserve( lines.size() );
    for ( const Line& l : lines ) raw_lines_.push_back( l.text );

    Section section = Section::None;
    for ( std::size_t li = 0; li < lines.size(); ++li ) {
        const Line& line = lines[li];
        const int line_no = (int)li + 1;
        if ( isCommentOrBlank( line.text ) ) continue;

        std::string sec;
        if ( isSectionMarker( line.text, sec ) ) {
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
            else {
                error( line_no, 1, "unknown section '-- " + sec + " --'" );
                section = Section::None;
            }
            continue;
        }

        if ( section == Section::None ) {
            error( line_no, 1, "declaration outside of a section" );
            continue;
        }

        switch ( section ) {
            case Section::System:     parseSystemLine( line, line_no ); break;
            case Section::Parameters: parseParameter( line, line_no ); break;
            case Section::Matrices:   parseMatrix( line, line_no ); break;
            case Section::Guards:     parseGuard( line, line_no ); break;
            case Section::Observables: parseObservable( line, line_no ); break;
            case Section::None:       break;
        }
    }

    // A file without a `-- System --` section is named after its source (the
    // embedded built-in name or the file path supplied by the caller).
    if ( result_.document.name.empty() && source_ != "<system>" ) result_.document.name = source_;

    synthesizeEnvelopeAmplitudes();
    synthesizeFftSpectra();
    buildIndexes();
    validate();
    return std::move( result_ );
}

} // namespace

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

} // namespace PHOENIX::System
