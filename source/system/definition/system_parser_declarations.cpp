/**
 * @file system_parser_declarations.cpp
 * @brief Per-section declaration parsing: parameters, matrices, guards and observables, and the type, range and set sub-grammars.
 */

#include "system/definition/detail/parser_internal.hpp"

#include "analysis/vocabulary.hpp"
#include "dsl/stencil_emitter.hpp"
#include "misc/string_util.hpp"
#include "system/definition/builtin_scalars.hpp"

#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::System::detail {

bool Parser::parseTypeList( const std::string& type_text, int line_no, TypeDecl& out, bool matrix ) {
    out = TypeDecl{};
    const std::vector<std::string> toks = splitChar( type_text, '|' );
    bool has_bool = false, has_string = false;
    std::vector<DSL::VectorType> numeric;
    for ( const std::string& raw : toks ) {
        const std::string tok = Str::trim( raw );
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

bool Parser::parseRange( std::string& s, int line_no, Range& out ) {
    s = Str::trim( s );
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
    s = Str::trim( s );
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

bool Parser::parseGuardExpr( const std::string& text, int line_no, ExprAst& out ) {
    std::string err;
    int err_col = 0;
    if ( !parseGuardExpression( text, line_no, out, err, err_col ) ) {
        error( line_no, err_col, err );
        return false;
    }
    return true;
}

bool Parser::parseFormulaExpr( const std::string& text, int line_no, ExprAst& out ) {
    std::string err;
    int err_col = 0;
    if ( !parseFormulaExpression( text, line_no, out, err, err_col ) ) {
        error( line_no, err_col, err );
        return false;
    }
    return true;
}

void Parser::parseParameter( const Declaration& decl ) {
    const int line_no = decl.line;
    const std::size_t colon = decl.head.find( ':' );
    if ( colon == std::string::npos ) {
        error( line_no, 1, "expected 'name : <type> = <default>'" );
        return;
    }
    const std::string name = Str::trim( decl.head.substr( 0, colon ) );
    const std::string rhs = Str::trim( decl.head.substr( colon + 1 ) );
    if ( !Str::isIdentifier( name ) ) { error( line_no, 1, "invalid parameter name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( isBuiltinScalar( name ) ) {
        error( line_no, 1, "'" + name + "' is a built-in scalar (see builtin_scalars.hpp) and cannot be declared as a parameter" );
        return;
    }
    if ( Str::toUpper( rhs ).rfind( "FORMULA", 0 ) == 0 ) {
        error( line_no, 1, "give the derived parameter a type: '" + name + " : float64 | float32 = FORMULA(...)'" );
        return;
    }

    ParameterDecl d;
    d.name = name;
    d.line = line_no;

    const std::size_t eq = rhs.find( '=' );
    if ( eq == std::string::npos ) { error( line_no, 1, "expected '=' before the default value" ); return; }
    const std::string type_text = Str::trim( rhs.substr( 0, eq ) );
    const std::string value = Str::trim( rhs.substr( eq + 1 ) );
    if ( !parseTypeList( type_text, line_no, d.type, false ) ) return;
    const bool complex_typed = d.type.kind == ScalarKind::Numeric && !d.type.numeric.empty()
                            && ( d.type.primary() == DSL::VectorType::Complex64
                                 || d.type.primary() == DSL::VectorType::Complex32 );

    const auto reject_bare_tail = [&]( const std::string& tail ) {
        error( line_no, 1, "unexpected '" + tail + "' after the default value: parameter attributes are "
                           "'&'-separated, e.g. '= 0.15 & range [0, inf) & description \"...\"'" );
    };
    if ( Str::toUpper( value ).rfind( "FORMULA", 0 ) == 0 ) {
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
        const std::string expr = Str::trim( value.substr( open + 1, close - open - 1 ) );
        if ( expr.empty() ) { error( line_no, 1, "FORMULA(...) needs an expression" ); return; }
        const std::string tail = Str::trim( value.substr( close + 1 ) );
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
        remaining = Str::trim( remaining );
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
            if ( !Str::trim( s ).empty() ) {
                error( ln, 1, "unexpected '" + Str::trim( s ) + "' after the " + a.key + " of '" + name + "'" );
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

void Parser::parseMatrix( const Declaration& decl ) {
    const int line_no = decl.line;
    const std::size_t colon = decl.head.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'name : <type> [= <default>] & <role> ...'" ); return; }
    const std::string name = Str::trim( decl.head.substr( 0, colon ) );
    const std::string rhs = Str::trim( decl.head.substr( colon + 1 ) );
    if ( !Str::isIdentifier( name ) ) { error( line_no, 1, "invalid matrix name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }

    MatrixDecl d;
    d.name = name;
    d.line = line_no;

    const std::size_t eq = rhs.find( '=' );
    const std::string type_text = Str::trim( eq == std::string::npos ? rhs : rhs.substr( 0, eq ) );
    if ( type_text.empty() ) { error( line_no, 1, "missing datatype for matrix '" + name + "'" ); return; }
    TypeDecl td;
    if ( !parseTypeList( type_text, line_no, td, true ) ) return;
    d.types = std::move( td.numeric );
    if ( eq != std::string::npos ) {
        std::string remaining;
        d.default_text = takeValueToken( rhs.substr( eq + 1 ), remaining );
        if ( d.default_text.empty() ) { error( line_no, 1, "missing default value after '=' for matrix '" + name + "'" ); return; }
        remaining = Str::trim( remaining );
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

void Parser::parseGuard( const std::string& code, int line_no ) {
    const std::size_t colon = code.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'NAME : <boolean expression>'" ); return; }
    const std::string name = Str::trim( code.substr( 0, colon ) );
    const std::string rhs = Str::trim( code.substr( colon + 1 ) );
    if ( !Str::isIdentifier( name ) ) { error( line_no, 1, "invalid guard name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( rhs.empty() ) { error( line_no, 1, "guard '" + name + "' has no expression" ); return; }

    GuardDecl g;
    g.name = name;
    g.line = line_no;
    if ( !parseGuardExpr( rhs, line_no, g.expr ) ) return;

    if ( !declare( guard_line_, name, line_no, "guard" ) ) return;
    result_.document.guards.push_back( std::move( g ) );
}

void Parser::parseObservable( const Declaration& decl ) {
    const int line_no = decl.line;
    const std::size_t colon = decl.head.find( ':' );
    if ( colon == std::string::npos ) {
        error( line_no, 1, "expected 'NAME : <reducer> <expression> [& unit <u>] [& every <n>] [& key <scalar|analysis>]'" );
        return;
    }
    const std::string name = Str::trim( decl.head.substr( 0, colon ) );
    const std::string rhs  = Str::trim( decl.head.substr( colon + 1 ) );
    if ( !Str::isIdentifier( name ) ) { error( line_no, 1, "invalid observable name '" + name + "'" ); return; }
    if ( isReservedName( name ) ) { error( line_no, 1, "'" + name + "' is a reserved name" ); return; }
    if ( rhs.empty() ) { error( line_no, 1, "observable '" + name + "' has no definition" ); return; }

    const std::vector<std::string> toks = splitWhitespace( rhs );
    std::string reducer = Str::toLower( toks[0] );
    if ( reducer == "none" ) reducer = "field";
    bool reducer_ok = false;
    for ( const char* r : PHOENIX::Analysis::kObservableReducers )
        if ( reducer == r ) { reducer_ok = true; break; }
    if ( !reducer_ok ) {
        error( line_no, 1, "observable '" + name + "': unknown reducer '" + toks[0]
                               + "' (expected sum|mean|max|min|absmax|field)" );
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
            o.key = Str::toLower( a.args[0] );
            if ( o.key != PHOENIX::Analysis::kObservableKeys[0] && o.key != PHOENIX::Analysis::kObservableKeys[1] ) {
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

}
