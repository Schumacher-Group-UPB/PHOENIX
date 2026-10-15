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

} // namespace

namespace {

// True when `hay` contains `needle` as a whole identifier, not as part of a
// longer one. Required, not pedantry: `pump_amp` is a prefix of
// `pump_amp_next`, so a plain substring search would mark the shorter binding
// used whenever the longer one is.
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

// The body with its `#if <SYMBOL>` / `#elif <SYMBOL>` / `#else` / `#endif`
// blocks resolved against the baked flag values.
//
// This has to happen here rather than being left to the downstream compiler:
// the flags are emitted as `#define PHOENIX_USE_* 0|1`, so the disabled text is
// still PRESENT in the emitted source and only disappears inside slangc/NVRTC.
// Anything that wants to know what the kernel really touches has to resolve
// them itself.
//
// The grammar is deliberately only what the DSL bodies use: a bare symbol
// condition per branch, an optional #elif/#else, and #endif. No expressions. An
// unknown symbol counts as false, matching the C preprocessor. #elif is what
// makes the backend-specialized sections work: `#if PHOENIX_TARGET_CUDA ...
// #elif PHOENIX_TARGET_VULKAN ... #else ... #endif`.
std::string resolveFlagBlocks( const std::string& body,
                               const std::map<std::string, std::string>& flags ) {
    std::string out;
    out.reserve( body.size() );

    // One entry per open #if. `parent_active` is the enclosing branch's state
    // (so a nested block inside a disabled branch stays disabled); `any_taken`
    // records whether some branch at THIS level has already matched, which is
    // what makes #elif/#else mutually exclusive; `active` is whether the current
    // branch is emitting.
    struct Level {
        bool parent_active = true;
        bool any_taken = true;
        bool active = true;
    };
    std::vector<Level> stack{ Level{} }; // synthetic root, always active

    const auto flagOn = [&flags]( const std::string& sym ) {
        const auto it = flags.find( sym );
        return it != flags.end() && it->second != "0" && !it->second.empty();
    };
    const auto symbolOf = []( const std::string& directive ) {
        // directive starts with "#if " / "#elif " (with a trailing space).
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

// Marks each binding used/unused by whether the LIVE body still mentions it.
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

} // namespace

bool bodyMentions( const std::string& body, const std::map<std::string, std::string>& flags,
                   const std::string& token ) {
    return containsToken( resolveFlagBlocks( body, flags ), token );
}

DslKernel emitKernel( const DslSource& src, const EmitConfig& cfg, SkeletonBackend backend ) {
    if ( src.empty() )
        throw std::runtime_error( "emitKernel: empty DSL source" );
    if ( cfg.kernel_name.empty() )
        throw std::runtime_error( "emitKernel: EmitConfig.kernel_name is empty" );

    // Envelope injection: rewrite `<slot>[...]` reads into generated helper
    // calls and emit the helpers (single source of truth for the envelope math,
    // shared with the device fill kernel). Empty env_slots leaves everything
    // byte-identical to the cached path.
    EmitConfig effective = cfg;
    DslSource  injected_src = src;
    if ( !effective.env_slots.empty() )
        effective.env_prelude = injectEnvelopeCompute( injected_src, effective );

    ResolvedBindings b = resolveBindings( injected_src, effective );
    const std::string body = substituteBody( injected_src.body, b );
    // Usage analysis must see the same branch the compiler will: merge the
    // backend target defines (emitted by the skeleton) with the feature flags.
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

} // namespace PHOENIX::DSL
