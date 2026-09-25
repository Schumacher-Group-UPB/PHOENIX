#include "analysis/observable_expr.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace PHOENIX::Analysis {

namespace {

using C = std::complex<double>;

struct Node {
    enum class Kind { Num, Ident, Call, Unary, Binary } kind = Kind::Num;
    double                       num = 0.0;
    std::string                  name; ///< Ident or Call
    char                         op = 0; ///< Unary / Binary
    std::vector<Node>            kids;
};

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------

struct Token {
    enum class Kind { End, Num, Ident, Op } kind = Kind::End;
    double      num = 0.0;
    std::string text;
    char        op = 0;
};

class Lexer {
   public:
    explicit Lexer( const std::string& s ) : s_( s ) {}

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
    const std::string& s_;
    std::size_t        i_ = 0;
};

// ---------------------------------------------------------------------------
// Recursive-descent parser
// ---------------------------------------------------------------------------

class ExprParser {
   public:
    explicit ExprParser( const std::string& s ) : lex_( s ) { advance(); }

    Node parse() {
        Node n = parseAdd();
        if ( tok_.kind != Token::Kind::End ) throw std::runtime_error( "unexpected token '" + tokText() + "'" );
        return n;
    }

   private:
    Lexer lex_;
    Token tok_;

    std::string tokText() const {
        if ( tok_.kind == Token::Kind::Ident ) return tok_.text;
        if ( tok_.kind == Token::Kind::Op ) return std::string( 1, tok_.op );
        if ( tok_.kind == Token::Kind::Num ) return std::to_string( tok_.num );
        return "<end>";
    }

    void advance() { tok_ = lex_.next(); }
    bool isOp( char c ) const { return tok_.kind == Token::Kind::Op && tok_.op == c; }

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

    Node parseMul() {
        Node n = parsePow();
        while ( isOp( '*' ) || isOp( '/' ) ) {
            const char op = tok_.op;
            advance();
            Node r;
            r.kind = Node::Kind::Binary;
            r.op   = op;
            r.kids.push_back( std::move( n ) );
            r.kids.push_back( parsePow() );
            n = std::move( r );
        }
        return n;
    }

    Node parsePow() {
        Node base = parseUnary();
        if ( isOp( '^' ) ) {
            advance();
            Node r;
            r.kind = Node::Kind::Binary;
            r.op   = '^';
            r.kids.push_back( std::move( base ) );
            r.kids.push_back( parsePow() ); // right-associative
            return r;
        }
        return base;
    }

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
        return parsePrimary();
    }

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

// ---------------------------------------------------------------------------
// Evaluation
// ---------------------------------------------------------------------------

struct EvalState {
    const ObservableContext& ctx;
    int                      col, row;
    double                   cx, cy;
};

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
            // in(<matrix>) / accessor: the argument is an identifier naming a matrix.
            if ( f == "in" || f == "out" ) {
                if ( n.kids.size() == 1 && n.kids[0].kind == Node::Kind::Ident )
                    return st.ctx.matrixValue( n.kids[0].name, st.col, st.row );
                return C( 0.0, 0.0 );
            }
            std::vector<C> a;
            a.reserve( n.kids.size() );
            for ( const Node& k : n.kids ) a.push_back( evalNode( k, st ) );
            if ( a.size() == 1 ) {
                const C x = a[0];
                if ( f == "cabs2" || f == "norm" || f == "abs2" || f == "abs_sq" ) return C( std::norm( x ), 0.0 );
                if ( f == "cabs" || f == "abs" || f == "magnitude" ) return C( std::abs( x ), 0.0 );
                if ( f == "real" || f == "re" || f == "reval" ) return C( x.real(), 0.0 );
                if ( f == "imag" || f == "im" || f == "imval" ) return C( x.imag(), 0.0 );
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
            if ( a.size() == 2 ) {
                const C x = a[0], y = a[1];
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

void collectIdentifiers( const Node& n, std::vector<std::string>& out ) {
    if ( n.kind == Node::Kind::Ident ) {
        for ( const std::string& s : out )
            if ( s == n.name ) return;
        out.push_back( n.name );
    }
    // Call names are functions, not identifiers; only their arguments matter.
    for ( const Node& k : n.kids ) collectIdentifiers( k, out );
}

} // namespace

// ---------------------------------------------------------------------------

struct ObservableExpr::Impl {
    Node                     root;
    std::vector<std::string> identifiers;
    bool                     valid = false;
};

ObservableExpr::ObservableExpr() : impl_( std::make_unique<Impl>() ) {}
ObservableExpr::~ObservableExpr() = default;
ObservableExpr::ObservableExpr( ObservableExpr&& ) noexcept = default;
ObservableExpr& ObservableExpr::operator=( ObservableExpr&& ) noexcept = default;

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
                                          double coord_x, double coord_y ) const {
    if ( !valid() ) return std::complex<double>( 0.0, 0.0 );
    EvalState st{ ctx, col, row, coord_x, coord_y };
    return evalNode( impl_->root, st );
}

} // namespace PHOENIX::Analysis
