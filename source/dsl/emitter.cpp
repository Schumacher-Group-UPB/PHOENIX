/**
 * @file emitter.cpp
 * @brief Resolves, substitutes and wraps a DSL body into a complete kernel.
 */

#include <algorithm>
#include <map>
#include <vector>
#include <cctype>
#include "dsl/emitter.hpp"

#include <stdexcept>
#include <utility>
#include <cstddef>

#include "dsl/parser.hpp"
#include "dsl/envelope_emitter.hpp"

namespace PHOENIX::DSL {

namespace {

/**
 * @brief Appends one human-readable binding line to @p out.
 * @param[in,out] out [std::string&] Receives the appended line.
 * @param[in] b [const Binding&] Binding to describe.
 */
void appendBindingLine( std::string& out, const Binding& b ) {
    out += "  ";
    out += b.name;
    out += "  ";
    for ( std::size_t k = 0; k < b.declared.size(); ++k ) {
        if ( k ) out += '|';
        out += vectorTypeName( b.declared[k] );
    }
    out += " -> ";
    out += vectorTypeName( b.selected );

    if ( b.is_matrix ) {
        if ( b.is_pointer_array )
            out += "  [matrix*, pointer array]";
        else
            out += b.readwrite ? "  [matrix, readwrite]" : "  [matrix, input]";
    } else if ( b.is_shared ) {
        out += "  [groupshared]";
    } else if ( !b.baked_value.empty() ) {
        out += "  [BAKED] ";
        out += slangElementType( b.selected );
        out += '(';
        out += b.baked_value;
        out += ')';
    } else {
        out += "  arguments.";
        out += vectorMemberName( b.selected );
        out += '[';
        out += std::to_string( b.index );
        out += ']';
    }
    out += '\n';
}

}

namespace {

/**
 * @brief True when @p hay contains @p needle as a whole identifier.
 * Whole-identifier matching is required, not pedantry: `pump_amp` is a prefix of
 * `pump_amp_next`, so a plain substring search would mark the shorter binding used
 * whenever the longer one appears.
 * @param[in] hay [const std::string&] Text to search.
 * @param[in] needle [const std::string&] Identifier to look for.
 * @return [bool] True when @p needle occurs delimited by non-identifier characters; false for an empty needle.
 */
bool containsToken( const std::string& hay, const std::string& needle ) {
    if ( needle.empty() ) return false;
    const auto ident = []( char c ) { return std::isalnum( (unsigned char)c ) || c == '_'; };
    for ( std::size_t at = hay.find( needle ); at != std::string::npos;
          at = hay.find( needle, at + 1 ) ) {
        const bool left = at > 0 && ident( hay[at - 1] );
        const bool right = at + needle.size() < hay.size() && ident( hay[at + needle.size()] );
        if ( !left && !right ) return true;
    }
    return false;
}

/**
 * @brief Rewrites @p body with its `#if` / `#elif` / `#else` / `#endif` blocks resolved.
 * This cannot be left to the downstream compiler: the flags are emitted as
 * `#define PHOENIX_USE_* 0|1`, so disabled text is still present in the emitted source
 * and only disappears inside slangc/NVRTC, while usage analysis has to know what the
 * kernel really touches. Only a bare symbol condition per branch is supported — no
 * expressions — which is all the bodies use and what makes the backend-specialised
 * `#if ... #elif ... #else` sections work.
 * @param[in] body [const std::string&] Kernel body possibly containing preprocessor blocks.
 * @param[in] flags [const std::map<std::string, std::string>&] Baked flag values; an unknown symbol reads as false.
 * @return [std::string] The body containing only the branches that survive.
 */
std::string resolveFlagBlocks( const std::string& body,
                               const std::map<std::string, std::string>& flags ) {
    std::string out;
    out.reserve( body.size() );

    struct Level {
        bool parent_active = true; ///< enclosing branch's state, so nesting stays disabled
        bool any_taken = true; ///< some branch at this level already matched
        bool active = true; ///< whether the current branch is emitting
    };
    std::vector<Level> stack{ Level{} };

    const auto flagOn = [&flags]( const std::string& sym ) {
        const auto it = flags.find( sym );
        return it != flags.end() && it->second != "0" && !it->second.empty();
    };
    const auto symbolOf = []( const std::string& directive ) {
        std::string sym = directive.substr( directive.find( ' ' ) + 1 );
        const std::size_t b = sym.find_first_not_of( " \t" );
        sym.erase( 0, b == std::string::npos ? sym.size() : b );
        const std::size_t e = sym.find_first_of( " \t\r" );
        if ( e != std::string::npos ) sym.erase( e );
        return sym;
    };

    std::size_t pos = 0;
    while ( pos <= body.size() ) {
        std::size_t eol = body.find( '\n', pos );
        const bool last = ( eol == std::string::npos );
        if ( last ) eol = body.size();
        const std::string line = body.substr( pos, eol - pos );

        std::string trimmed = line;
        const std::size_t first = trimmed.find_first_not_of( " \t" );
        trimmed.erase( 0, first == std::string::npos ? trimmed.size() : first );

        const bool is_if = trimmed.rfind( "#if ", 0 ) == 0;
        const bool is_elif = trimmed.rfind( "#elif ", 0 ) == 0;
        const bool is_else = trimmed.rfind( "#else", 0 ) == 0;
        const bool is_endif = trimmed.rfind( "#endif", 0 ) == 0;

        if ( is_if ) {
            const bool on = flagOn( symbolOf( trimmed ) );
            const bool parent = stack.back().active;
            stack.push_back( Level{ parent, on, parent && on } );
        } else if ( is_elif ) {
            if ( stack.size() > 1 ) {
                Level& lv = stack.back();
                const bool on = flagOn( symbolOf( trimmed ) );
                lv.active = lv.parent_active && !lv.any_taken && on;
                lv.any_taken = lv.any_taken || on;
            }
        } else if ( is_else ) {
            if ( stack.size() > 1 ) {
                Level& lv = stack.back();
                lv.active = lv.parent_active && !lv.any_taken;
                lv.any_taken = true;
            }
        } else if ( is_endif ) {
            if ( stack.size() > 1 ) stack.pop_back();
        } else if ( stack.back().active ) {
            out += line;
            out += '\n';
        }

        if ( last ) break;
        pos = eol + 1;
    }
    return out;
}

/**
 * @brief Marks every binding used when the live body still mentions its name.
 * @param[in] body [const std::string&] Kernel body after substitution.
 * @param[in] flags [const std::map<std::string, std::string>&] Baked flag values used to resolve `#if` blocks.
 * @param[in,out] b [ResolvedBindings&] Bindings whose `used` flag is set for scalars, matrices and shared tiles.
 */
void markUsedBindings( const std::string& body, const std::map<std::string, std::string>& flags,
                       ResolvedBindings& b ) {
    const std::string live = resolveFlagBlocks( body, flags );
    const auto mark = [&live]( std::vector<Binding>& v ) {
        for ( Binding& x : v ) x.used = containsToken( live, x.name );
    };
    mark( b.scalars );
    mark( b.matrices );
    mark( b.shared );
}

}

namespace {

/**
 * @brief Turns the time scalar of a stage body into the stage time.
 * Every standalone read of `t` becomes `(t + w * dt)`, where `t` is the uploaded step-start
 * time and `w` the stage abscissa, so a body and its inline envelopes sample the time the stage
 * represents. `dt` (and `w`, unless @p declares_w is false) is declared with `t`'s types when
 * the source does not already declare it.
 * @param[in,out] src [DslSource&] Source after envelope injection; untouched when it declares no `t`.
 * @param[in] declares_w [bool] False for the fused skeleton, whose body declares `w` per stage.
 */
void applyStageTime( DslSource& src, bool declares_w ) {
    const auto it = std::find_if( src.scalars.begin(), src.scalars.end(),
                                  []( const DeclaredScalar& s ) { return s.name == "t"; } );
    if ( it == src.scalars.end() ) return;
    const std::vector<VectorType> types = it->types;
    src.body = replaceIdentifier( src.body, "t", "(t + w * dt)" );
    const auto declare = [&]( const char* name ) {
        const auto has = [&]( const DeclaredScalar& s ) { return s.name == name; };
        if ( std::none_of( src.scalars.begin(), src.scalars.end(), has ) ) src.scalars.push_back( { name, types } );
    };
    declare( "dt" );
    if ( declares_w ) declare( "w" );
}

}

bool bodyMentions( const std::string& body, const std::map<std::string, std::string>& flags,
                   const std::string& token ) {
    return containsToken( resolveFlagBlocks( body, flags ), token );
}

DslKernel emitKernel( const DslSource& src, const EmitConfig& cfg, SkeletonBackend backend ) {
    if ( src.empty() )
        throw std::runtime_error( "emitKernel: empty DSL source" );
    if ( cfg.kernel_name.empty() )
        throw std::runtime_error( "emitKernel: EmitConfig.kernel_name is empty" );

    EmitConfig effective = cfg;
    DslSource  injected_src = src;
    if ( !effective.env_slots.empty() )
        effective.env_prelude = injectEnvelopeCompute( injected_src, effective );
    if ( effective.stage_time )
        applyStageTime( injected_src, effective.kind != SkeletonKind::Fused );

    ResolvedBindings b = resolveBindings( injected_src, effective );
    const std::string body = substituteBody( injected_src.body, b );
    std::map<std::string, std::string> flags = effective.flag_defines;
    for ( const auto& [name, value] : targetFlagDefines( effective.target ) ) flags[name] = value;
    markUsedBindings( body, flags, b );
    SkeletonOutput so = emitSkeleton( backend, effective.kernel_name, b, effective, body );

    DslKernel k;
    k.entry_name = effective.kernel_name;
    k.precision = effective.ceiling;
    k.source = std::move( so.source );
    k.params = std::move( so.params );
    k.used_vectors = b.used_vectors;
    k.bindings.reserve( b.scalars.size() + b.matrices.size() + b.shared.size() );
    for ( Binding& x : b.scalars ) k.bindings.push_back( std::move( x ) );
    for ( Binding& x : b.matrices ) k.bindings.push_back( std::move( x ) );
    for ( Binding& x : b.shared ) k.bindings.push_back( std::move( x ) );
    k.defines = std::move( so.defines );
    return k;
}

DslKernel emitKernel( const std::string& source_text, const std::string& name,
                      const EmitConfig& cfg, SkeletonBackend backend ) {
    return emitKernel( parseDslSource( source_text, name, &cfg.type_aliases ), cfg, backend );
}

std::string debugReport( const DslKernel& k ) {
    std::string out;
    out.reserve( k.source.size() + 1024 );

    out += "=== DSL kernel: ";
    out += k.entry_name;
    out += " ===\n";
    out += "generator: phoenix-dsl 0.1.0\n";
    out += "precision profile: ";
    out += precisionCeilingName( k.precision );
    out += "\n\n";

    out += "-- scalar bindings (name -> arguments.<vector>[index])\n";
    for ( const Binding& b : k.bindings )
        if ( !b.is_matrix ) appendBindingLine( out, b );

    out += "\n-- matrix bindings\n";
    for ( const Binding& b : k.bindings )
        if ( b.is_matrix ) appendBindingLine( out, b );

    out += "\n-- kernel params (launch order)\n";
    for ( const ParamSpec& p : k.params ) {
        out += "  ";
        out += p.name;
        out += " : ";
        out += p.slang_type;
        out += "\n";
    }

    out += "\n-- defines (bake set)\n";
    for ( const auto& [name, value] : k.defines ) {
        out += "  #define ";
        out += name;
        out += ' ';
        out += value;
        out += '\n';
    }

    out += "\n-- emitted source (pre-compile)\n";
    out += k.source;
    return out;
}

}
