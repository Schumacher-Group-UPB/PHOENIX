/**
 * @file system_parser.cpp
 * @brief Parses a `.system` source into a `SystemDocument` with collected diagnostics.
 *
 * Line-oriented sections become declarations, and every problem is reported as
 * file:line:column plus its source line rather than stopping at the first. The
 * document is parsed once at startup and exposes precomputed name-to-index
 * lookups, so the hot loop never touches this module. This file holds the line
 * scanner, declaration assembly, kernel blocks and the public entry points.
 */

#include "system/definition/detail/parser_internal.hpp"

#include "misc/string_util.hpp"

#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace PHOENIX::System {

namespace detail {

bool Parser::appendAttributes( Declaration& d, const std::vector<std::string>& segments, std::size_t first,
                               int line_no ) {
    for ( std::size_t k = first; k < segments.size(); ++k ) {
        const std::string seg = Str::trim( segments[k] );
        if ( seg.empty() ) { error( line_no, 1, "empty '&' attribute" ); return false; }
        Attribute a;
        a.line = line_no;
        std::size_t e = 0;
        while ( e < seg.size() && !std::isspace( static_cast<unsigned char>( seg[e] ) ) ) ++e;
        a.key = seg.substr( 0, e );
        a.rest = Str::trim( seg.substr( e ) );
        a.args = splitAttrs( a.rest );
        d.attrs.push_back( std::move( a ) );
    }
    return true;
}

void Parser::beginDeclaration( Section section, const std::string& code, int line_no ) {
    const std::vector<std::string> segments = splitTopLevel( code, '&' );
    Declaration d;
    d.section = section;
    d.head = Str::trim( segments[0] );
    d.line = line_no;
    d.poisoned = !appendAttributes( d, segments, 1, line_no );
    pending_ = std::move( d );
}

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

void Parser::parseSystemLine( const std::string& code, int line_no ) {
    const std::size_t colon = code.find( ':' );
    if ( colon == std::string::npos ) { error( line_no, 1, "expected 'key : value'" ); return; }
    const std::string key = Str::toLower( Str::trim( code.substr( 0, colon ) ) );
    const std::string value = stripQuotes( Str::trim( code.substr( colon + 1 ) ) );
    SystemDocument& doc = result_.document;
    if ( key == "name" ) doc.name = value;
    else if ( key == "version" ) doc.version = value;
    else if ( key == "generator" ) doc.generator = value;
    else if ( key == "title" ) doc.title = value;
    else if ( key == "description" ) doc.description = value;
    else if ( key == "stability_omega" ) {
        if ( doc.stability_omega_line != 0 ) {
            error( line_no, 1, "duplicate 'stability_omega' (first at line " + std::to_string( doc.stability_omega_line ) + ")" );
            return;
        }
        int paren = 0;
        for ( const char c : value ) {
            if ( c == '(' ) ++paren;
            else if ( c == ')' ) --paren;
            if ( paren < 0 ) break;
        }
        if ( value.empty() ) { error( line_no, 1, "'stability_omega' has no expression" ); return; }
        if ( paren != 0 ) { error( line_no, 1, "'stability_omega': unbalanced parentheses" ); return; }
        doc.stability_omega      = value;
        doc.stability_omega_line = line_no;
    }
    else error( line_no, 1, "unknown system key '" + key + "' (expected name/version/title/description/generator/stability_omega)" );
}

void Parser::parseUnitLine( const std::string& code, int line_no ) {
    const std::string line = Str::trim( code );
    if ( line.empty() ) { error( line_no, 1, "empty unit declaration" ); return; }
    const bool has_colon = line.find( ':' ) != std::string::npos;
    const bool has_eq    = line.find( '=' ) != std::string::npos;
    if ( !has_colon && !has_eq ) {
        error( line_no, 1, "expected '<dimension> : <unit>' or '<name> = <factor> <unit-expr>'" );
        return;
    }
    result_.document.unit_decls.push_back( line );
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
    if ( Str::trim( body ) == "auto" ) {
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

SystemParseResult Parser::run() {
    const std::vector<Line> lines = splitLines( text_ );
    raw_lines_.reserve( lines.size() );
    for ( const Line& l : lines ) raw_lines_.push_back( l.text );

    Section section = Section::None;
    for ( std::size_t li = 0; li < lines.size(); ++li ) {
        const Line& line = lines[li];
        const int line_no = (int)li + 1;
        const std::string t = Str::trim( line.text );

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

        const std::string code = Str::trim( stripTrailingComment( t ) );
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
    detail::Parser parser( text, source_name );
    return parser.run();
}

std::string formatDiagnostic( const Diagnostic& d, const std::string& source_name ) {
    const std::string src = source_name.empty() ? std::string( "<system>" ) : source_name;
    std::ostringstream oss;
    oss << src << ":" << d.line << ":" << d.column << ": error: " << d.message;
    if ( !d.source_line.empty() ) oss << "\n    " << Str::trim( d.source_line );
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
