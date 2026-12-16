/**
 * @file observable_expr.cpp
 * @brief Lexer, recursive-descent parser and evaluator for observable expressions.
 */

#include "analysis/observable_expr.hpp"

#include <cctype>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHOENIX::Analysis {

namespace {

/**
 * @brief Complex scalar type used by the evaluator.
 */
using C = std::complex<double>;

/**
 * @brief One node of the parsed expression tree.
 */
struct Node {
    /**
     * @brief Node category.
     */
    enum class Kind { Num, Ident, Call, Unary, Binary } kind = Kind::Num; ///< Category of this node.
    double                       num = 0.0; ///< Literal value for Num nodes.
    std::string                  name; ///< Identifier or call target.
    char                         op = 0; ///< Unary or binary operator.
    std::vector<Node>            kids; ///< Operands (unary, binary) or call arguments.
};

/**
 * @brief One lexical token.
 */
struct Token {
    /**
     * @brief Token category.
     */
    enum class Kind { End, Num, Ident, Op } kind = Kind::End; ///< Category of this token.
    double      num = 0.0; ///< Value of a Num token.
    std::string text; ///< Spelling of an Ident token.
    char        op = 0; ///< Character of an Op token.
};

/**
 * @brief Splits an expression into numbers, identifiers and single-character operators.
 */
class Lexer {
   public:
    /**
     * @brief Creates a lexer over @p s.
     * @param[in] s [const std::string&] Input text; must outlive the lexer.
     */
    explicit Lexer( const std::string& s ) : s_( s ) {}

    /**
     * @brief Returns the next token, or an End token at the end of the input.
     * @return [Token] The next token; End once the input is exhausted.
     */
    Token next() {
        while ( i_ < s_.size() && std::isspace( (unsigned char)s_[i_] ) ) ++i_;
        Token t;
        if ( i_ >= s_.size() ) { t.kind = Token::Kind::End; return t; }
        const char c = s_[i_];
        if ( std::isdigit( (unsigned char)c ) || ( c == '.' && i_ + 1 < s_.size() && std::isdigit( (unsigned char)s_[i_ + 1] ) ) ) {
            std::size_t start = i_;
            while ( i_ < s_.size() && ( std::isdigit( (unsigned char)s_[i_] ) || s_[i_] == '.' ) ) ++i_;
            if ( i_ < s_.size() && ( s_[i_] == 'e' || s_[i_] == 'E' ) ) {
                ++i_;
                if ( i_ < s_.size() && ( s_[i_] == '+' || s_[i_] == '-' ) ) ++i_;
                while ( i_ < s_.size() && std::isdigit( (unsigned char)s_[i_] ) ) ++i_;
            }
            t.kind = Token::Kind::Num;
            t.num  = std::strtod( s_.substr( start, i_ - start ).c_str(), nullptr );
            return t;
        }
        if ( std::isalpha( (unsigned char)c ) || c == '_' ) {
            std::size_t start = i_;
            while ( i_ < s_.size() && ( std::isalnum( (unsigned char)s_[i_] ) || s_[i_] == '_' ) ) ++i_;
            t.kind = Token::Kind::Ident;
            t.text = s_.substr( start, i_ - start );
            return t;
        }
        t.kind = Token::Kind::Op;
        t.op   = c;
        ++i_;
        return t;
    }

   private:
    const std::string& s_; ///< Input text.
    std::size_t        i_ = 0; ///< Index of the next unread character.
};

/**
 * @brief Recursive-descent parser that builds a Node tree from the token stream.
 */
class ExprParser {
   public:
    /**
     * @brief Creates a parser over @p s and reads the first token.
     * @param[in] s [const std::string&] Expression text; must outlive the parser.
     */
    explicit ExprParser( const std::string& s ) : lex_( s ) { advance(); }

    /**
     * @brief Parses the whole input and rejects trailing tokens.
     * @throws std::runtime_error On a malformed expression (unexpected token, missing parenthesis).
     * @return [Node] Root of the parsed tree.
     */
    Node parse() {
        Node n = parseAdd();
        if ( tok_.kind != Token::Kind::End ) throw std::runtime_error( "unexpected token '" + tokText() + "'" );
        return n;
    }

   private:
    Lexer lex_; ///< Token source.
    Token tok_; ///< Current look-ahead token.

    /**
     * @brief Describes the current token for error messages.
     * @return [std::string] Identifier text, operator character, number or "<end>".
     */
    std::string tokText() const {
        if ( tok_.kind == Token::Kind::Ident ) return tok_.text;
        if ( tok_.kind == Token::Kind::Op ) return std::string( 1, tok_.op );
        if ( tok_.kind == Token::Kind::Num ) return std::to_string( tok_.num );
        return "<end>";
    }

    /**
     * @brief Replaces the look-ahead token with the next one.
     */
    void advance() { tok_ = lex_.next(); }
    /**
     * @brief Tests whether the look-ahead token is a given operator.
     * @param[in] c [char] Operator character to test.
     * @return [bool] True when the look-ahead is the operator @p c.
     */
    bool isOp( char c ) const { return tok_.kind == Token::Kind::Op && tok_.op == c; }

    /**
     * @brief Parses left-associative `+` and `-` over multiplicative terms.
     * @return [Node] Subtree for the sum.
     */
    Node parseAdd() {
        Node n = parseMul();
        while ( isOp( '+' ) || isOp( '-' ) ) {
            const char op = tok_.op;
            advance();
            Node r;
            r.kind = Node::Kind::Binary;
            r.op   = op;
            r.kids.push_back( std::move( n ) );
            r.kids.push_back( parseMul() );
            n = std::move( r );
        }
        return n;
    }

    /**
     * @brief Parses left-associative `*` and `/` over power terms.
     * @return [Node] Subtree for the product.
     */
    Node parseMul() {
        Node n = parseUnary();
        while ( isOp( '*' ) || isOp( '/' ) ) {
            const char op = tok_.op;
            advance();
            Node r;
            r.kind = Node::Kind::Binary;
            r.op   = op;
            r.kids.push_back( std::move( n ) );
            r.kids.push_back( parseUnary() );
            n = std::move( r );
        }
        return n;
    }

    /**
     * @brief Parses right-associative `^` over primaries, so `-a^b` is `-(a^b)` and `a^-b` is `a^(-b)`.
     * @return [Node] Subtree for the power.
     */
    Node parsePow() {
        Node base = parsePrimary();
        if ( isOp( '^' ) ) {
            advance();
            Node r;
            r.kind = Node::Kind::Binary;
            r.op   = '^';
            r.kids.push_back( std::move( base ) );
            r.kids.push_back( parseUnary() );
            return r;
        }
        return base;
    }

    /**
     * @brief Parses unary minus (binding looser than `^`); unary plus is dropped.
     * @return [Node] Subtree for the unary expression.
     */
    Node parseUnary() {
        if ( isOp( '-' ) ) {
            advance();
            Node r;
            r.kind = Node::Kind::Unary;
            r.op   = '-';
            r.kids.push_back( parseUnary() );
            return r;
        }
        if ( isOp( '+' ) ) { advance(); return parseUnary(); }
        return parsePow();
    }

    /**
     * @brief Argument count the phase and spatial-derivative functions require.
     * @param[in] name [const std::string&] Call name.
     * @return [std::size_t] 1 for `arg`, `ddx`, `ddy`, `lap`; 2 for `atan2`; 0 for any other name (not checked).
     */
    static std::size_t requiredArity( const std::string& name ) {
        if ( name == "arg" || name == "ddx" || name == "ddy" || name == "lap" ) return 1;
        if ( name == "atan2" ) return 2;
        return 0;
    }

    /**
     * @brief Parses a number, identifier, call with comma-separated arguments, or parenthesised expression.
     * @throws std::runtime_error On a missing closing parenthesis or an unexpected token.
     * @return [Node] Subtree for the primary expression.
     */
    Node parsePrimary() {
        if ( tok_.kind == Token::Kind::Num ) {
            Node n;
            n.kind = Node::Kind::Num;
            n.num  = tok_.num;
            advance();
            return n;
        }
        if ( tok_.kind == Token::Kind::Ident ) {
            const std::string name = tok_.text;
            advance();
            if ( isOp( '(' ) ) {
                advance();
                Node call;
                call.kind = Node::Kind::Call;
                call.name = name;
                if ( !isOp( ')' ) ) {
                    call.kids.push_back( parseAdd() );
                    while ( isOp( ',' ) ) {
                        advance();
                        call.kids.push_back( parseAdd() );
                    }
                }
                if ( !isOp( ')' ) ) throw std::runtime_error( "expected ')' after arguments to '" + name + "'" );
                advance();
                const std::size_t want = requiredArity( name );
                if ( want != 0 && call.kids.size() != want )
                    throw std::runtime_error( "'" + name + "' takes " + std::to_string( want ) + " argument(s)" );
                return call;
            }
            Node n;
            n.kind = Node::Kind::Ident;
            n.name = name;
            return n;
        }
        if ( isOp( '(' ) ) {
            advance();
            Node n = parseAdd();
            if ( !isOp( ')' ) ) throw std::runtime_error( "expected ')'" );
            advance();
            return n;
        }
        throw std::runtime_error( "unexpected token '" + tokText() + "'" );
    }
};

/**
 * @brief Column, row, physical coordinates and name resolution for one evaluation.
 */
struct EvalState {
    const ObservableContext& ctx; ///< Resolver for matrix and scalar names.
    int                      col, row; ///< Column and row of the evaluated element.
    double                   cx, cy; ///< Physical coordinates bound to coord_x and coord_y.
    const ObservableGrid*    grid; ///< Grid the derivative functions step over; null disables them.
};

C evalNode( const Node& n, const EvalState& st );

/**
 * @brief Resolves one neighbour along an axis.
 * @param[in] i [int] Index of the centre cell.
 * @param[in] d [int] Offset, -1 or +1.
 * @param[in] n [int] Number of cells along the axis.
 * @param[in] periodic [bool] True to wrap around, false to clamp at the edge.
 * @param[out] step [int&] Receives the coordinate offset in cells: @p d, or 0 for a clamped neighbour.
 * @return [int] Index of the neighbour cell.
 */
int neighbourIndex( int i, int d, int n, bool periodic, int& step ) {
    if ( periodic ) {
        step = d;
        const int j = ( i + d ) % n;
        return j < 0 ? j + n : j;
    }
    const int j = std::clamp( i + d, 0, n - 1 );
    step = j - i;
    return j;
}

/**
 * @brief Evaluates a derivative call (`ddx`, `ddy`, `lap`) by central differences of its argument.
 * @param[in] f [const std::string&] Derivative name.
 * @param[in] arg [const Node&] Argument expression, evaluated at the centre cell and its neighbours.
 * @param[in] st [const EvalState&] Centre cell, coordinates and grid.
 * @return [C] The derivative; zero without a grid or along an axis of fewer than two cells.
 */
C evalDerivative( const std::string& f, const Node& arg, const EvalState& st ) {
    const ObservableGrid* g = st.grid;
    if ( !g || g->n_c <= 0 || g->n_r <= 0 ) return C( 0.0, 0.0 );
    auto at = [&]( int col, int row, double cx, double cy ) {
        return evalNode( arg, EvalState{ st.ctx, col, row, cx, cy, g } );
    };
    const bool is_x = f == "ddx" || f == "lap";
    const bool is_y = f == "ddy" || f == "lap";
    const bool first = f != "lap";
    C result( 0.0, 0.0 );
    C centre( 0.0, 0.0 );
    bool have_centre = false;
    for ( int axis = 0; axis < 2; ++axis ) {
        if ( axis == 0 ? !is_x : !is_y ) continue;
        const int    n        = axis == 0 ? g->n_c : g->n_r;
        const int    i        = axis == 0 ? st.col : st.row;
        const bool   periodic = axis == 0 ? g->periodic_x : g->periodic_y;
        const double h        = axis == 0 ? g->dx : g->dy;
        int sp = 0, sm = 0;
        const int ip = neighbourIndex( i, +1, n, periodic, sp );
        const int im = neighbourIndex( i, -1, n, periodic, sm );
        const C fp = axis == 0 ? at( ip, st.row, st.cx + sp * h, st.cy ) : at( st.col, ip, st.cx, st.cy + sp * h );
        const C fm = axis == 0 ? at( im, st.row, st.cx + sm * h, st.cy ) : at( st.col, im, st.cx, st.cy + sm * h );
        if ( first ) {
            if ( sp == sm ) continue;
            result += ( fp - fm ) / ( ( sp - sm ) * h );
        } else {
            if ( !have_centre ) { centre = at( st.col, st.row, st.cx, st.cy ); have_centre = true; }
            result += ( fp + fm - 2.0 * centre ) / ( h * h );
        }
    }
    return result;
}

/**
 * @brief Evaluates one node, resolving identifiers against the context.
 * Unknown identifiers fall back to the scalar lookup, unknown calls and division
 * by zero both yield zero rather than throwing.
 * @param[in] n [const Node&] Node to evaluate.
 * @param[in] st [const EvalState&] Element position, coordinates, grid and resolver.
 * @return [C] Complex value of the node at the element; real-valued nodes have a zero imaginary part.
 */
C evalNode( const Node& n, const EvalState& st ) {
    switch ( n.kind ) {
        case Node::Kind::Num: return C( n.num, 0.0 );
        case Node::Kind::Ident: {
            if ( n.name == "coord_x" ) return C( st.cx, 0.0 );
            if ( n.name == "coord_y" ) return C( st.cy, 0.0 );
            if ( n.name == "pi" ) return C( 3.14159265358979323846, 0.0 );
            if ( n.name == "e" ) return C( 2.71828182845904523536, 0.0 );
            if ( st.ctx.isMatrix( n.name ) ) return st.ctx.matrixValue( n.name, st.col, st.row );
            return C( st.ctx.scalarValue( n.name ), 0.0 );
        }
        case Node::Kind::Unary: {
            const C a = evalNode( n.kids[0], st );
            return n.op == '-' ? -a : a;
        }
        case Node::Kind::Binary: {
            const C a = evalNode( n.kids[0], st );
            const C b = evalNode( n.kids[1], st );
            switch ( n.op ) {
                case '+': return a + b;
                case '-': return a - b;
                case '*': return a * b;
                case '/': return b == C( 0.0, 0.0 ) ? C( 0.0, 0.0 ) : a / b;
                case '^': return std::pow( a, b );
            }
            return C( 0.0, 0.0 );
        }
        case Node::Kind::Call: {
            const std::string& f = n.name;
            if ( f == "in" || f == "out" ) {
                if ( n.kids.size() == 1 && n.kids[0].kind == Node::Kind::Ident )
                    return st.ctx.matrixValue( n.kids[0].name, st.col, st.row );
                return C( 0.0, 0.0 );
            }
            if ( ( f == "ddx" || f == "ddy" || f == "lap" ) && n.kids.size() == 1 )
                return evalDerivative( f, n.kids[0], st );
            if ( n.kids.size() > 2 ) return C( 0.0, 0.0 );
            C a[2];
            const std::size_t argc = n.kids.size();
            for ( std::size_t k = 0; k < argc; ++k ) a[k] = evalNode( n.kids[k], st );
            if ( argc == 1 ) {
                const C x = a[0];
                if ( f == "cabs2" || f == "norm" || f == "abs2" || f == "abs_sq" ) return C( std::norm( x ), 0.0 );
                if ( f == "cabs" || f == "abs" || f == "magnitude" ) return C( std::abs( x ), 0.0 );
                if ( f == "real" || f == "re" || f == "reval" ) return C( x.real(), 0.0 );
                if ( f == "imag" || f == "im" || f == "imval" ) return C( x.imag(), 0.0 );
                if ( f == "arg" ) return C( std::arg( x ), 0.0 );
                if ( f == "conj" || f == "cmi_conjugate" ) return std::conj( x );
                if ( f == "sqrt" ) return std::sqrt( x );
                if ( f == "exp" ) return std::exp( x );
                if ( f == "sin" ) return std::sin( x );
                if ( f == "cos" ) return std::cos( x );
                if ( f == "tanh" ) return std::tanh( x );
                if ( f == "step" ) return C( x.real() >= 0.0 ? 1.0 : 0.0, 0.0 );
                if ( f == "sign" ) return C( x.real() > 0.0 ? 1.0 : ( x.real() < 0.0 ? -1.0 : 0.0 ), 0.0 );
                if ( f == "neg" ) return -x;
            }
            if ( argc == 2 ) {
                const C x = a[0], y = a[1];
                if ( f == "atan2" ) return C( std::atan2( x.real(), y.real() ), 0.0 );
                if ( f == "cmul" ) return x * y;
                if ( f == "cadd" ) return x + y;
                if ( f == "csub" ) return x - y;
                if ( f == "cdiv" ) return y == C( 0.0, 0.0 ) ? C( 0.0, 0.0 ) : x / y;
                if ( f == "cmul_scalar" ) return x * y.real();
                if ( f == "cadd_scalar" ) return x + y.real();
                if ( f == "min" ) return C( std::min( x.real(), y.real() ), 0.0 );
                if ( f == "max" ) return C( std::max( x.real(), y.real() ), 0.0 );
                if ( f == "pow" ) return std::pow( x, y );
            }
            return C( 0.0, 0.0 );
        }
    }
    return C( 0.0, 0.0 );
}

/**
 * @brief Collects the identifiers referenced by a tree, in encounter order.
 * @param[in] n [const Node&] Subtree to scan.
 * @param[in,out] out [std::vector<std::string>&] Receives each new identifier once, appended in encounter order.
 * @note Call names are function names, so only their arguments are collected.
 */
void collectIdentifiers( const Node& n, std::vector<std::string>& out ) {
    if ( n.kind == Node::Kind::Ident ) {
        for ( const std::string& s : out )
            if ( s == n.name ) return;
        out.push_back( n.name );
    }
    for ( const Node& k : n.kids ) collectIdentifiers( k, out );
}

}

/**
 * @brief Type-erased tree and identifier list behind an ObservableExpr.
 */
struct ObservableExpr::Impl {
    Node                     root; ///< Root of the parse tree.
    std::vector<std::string> identifiers; ///< Distinct identifiers referenced by the tree.
    bool                     valid = false; ///< True once parsing succeeded.
};

ObservableExpr::ObservableExpr() : impl_( std::make_unique<Impl>() ) {}
ObservableExpr::~ObservableExpr() = default;
ObservableExpr::ObservableExpr( ObservableExpr&& ) noexcept = default;
ObservableExpr& ObservableExpr::operator=( ObservableExpr&& ) noexcept = default; ///< Move-assigns, transferring the parse tree.

bool ObservableExpr::parse( const std::string& text, ObservableExpr& out, std::string& error ) {
    out = ObservableExpr();
    try {
        ExprParser p( text );
        out.impl_->root = p.parse();
        collectIdentifiers( out.impl_->root, out.impl_->identifiers );
        out.impl_->valid = true;
        return true;
    } catch ( const std::exception& e ) {
        error = e.what();
        out.impl_->valid = false;
        return false;
    }
}

bool ObservableExpr::valid() const { return impl_ && impl_->valid; }

const std::vector<std::string>& ObservableExpr::identifiers() const {
    return impl_->identifiers;
}

std::complex<double> ObservableExpr::eval( const ObservableContext& ctx, int col, int row,
                                          double coord_x, double coord_y, const ObservableGrid* grid ) const {
    if ( !valid() ) return std::complex<double>( 0.0, 0.0 );
    EvalState st{ ctx, col, row, coord_x, coord_y, grid };
    return evalNode( impl_->root, st );
}

}
