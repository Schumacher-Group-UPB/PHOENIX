// The allocation gate intentionally maps the GP guard names onto the
// `use_*` booleans; unknown guards default to active so a
// not-yet-understood declaration still allocates rather than silently
// disappearing.

#include "system/definition/matrix_registry.hpp"

#include <algorithm>
#include <cctype>

#include "misc/commandline_io.hpp"

namespace PHOENIX::System {

namespace {

bool isComplexType( DSL::VectorType t ) {
    return t == DSL::VectorType::Complex32 || t == DSL::VectorType::Complex64;
}

bool endsWith( const std::string& s, const std::string& suffix ) {
    return s.size() >= suffix.size() && s.compare( s.size() - suffix.size(), suffix.size(), suffix ) == 0;
}

// A 1-D buffer rather than an N_c x N_r grid matrix: the parser-synthesized
// temporal-amplitude pair (`<slot>_amp` / `<slot>_amp_next`) is the only such
// declared matrix; it is excluded from the `all` output token. The noise field
// is a normal grid matrix.
bool isVectorBuffer( const std::string& name ) {
    return endsWith( name, "_amp" ) || endsWith( name, "_amp_next" );
}

// Group count for a declared matrix. An `& envelope` matrix takes its group
// count from the envelope registry's resolved envelope size (absent => 0 groups,
// so an unpopulated envelope allocates nothing) — the count is a runtime
// property, never declared. Any other matrix is single-group unless it opts in
// with `& count N`.
int resolveGroupCount( const MatrixDecl& d, const MatrixBuildOptions& opts ) {
    if ( d.envelope ) {
        const auto it = opts.envelope_groups.find( d.name );
        return it == opts.envelope_groups.end() ? 0 : std::max( 0, it->second );
    }
    return std::max( 1, d.group_count );
}

} // namespace

bool MatrixRegistry::evaluateGate( const MatrixSlot& slot, const MatrixBuildOptions& opts ) {
    if ( !slot.only_when ) return true;

    const std::string& g = *slot.only_when;

    // The evaluated guard map is the single source of truth. `evaluateGuards`
    // emits every declared guard, so a guard-gated slot is decided by its
    // boolean expression — never by a hardcoded guard name.
    if ( const auto it = opts.guards.find( g ); it != opts.guards.end() )
        return it->second != 0;

    // Guard declared but not evaluated by the caller (e.g. the registry unit
    // test): a declared matrix is treated as present rather than silently
    // dropped.
    return true;
}

void MatrixRegistry::build( const SystemDocument& doc, const MatrixBuildOptions& opts ) {
    slots_.clear();
    index_.clear();
    slots_.reserve( doc.matrices.size() );

    for ( const MatrixDecl& d : doc.matrices ) {
        MatrixSlot slot;
        slot.name = d.name;
        slot.role = d.role;
        slot.types = d.types;
        slot.group_count = resolveGroupCount( d, opts );
        slot.output = d.output;
        slot.output_name = d.fileName();
        slot.regen = d.regen;
        slot.normalize = d.normalize;
        slot.default_text = d.default_text;
        slot.fft = d.fft;
        slot.fft_mask = d.fft_mask;
        slot.fft_target = d.fft_target;
        slot.fft_scratch = d.fft_target.has_value();
        slot.error_exclude = d.error_exclude;
        slot.label = d.label;
        slot.only_when = d.only_when;
        slot.group = d.group;
        slot.init = d.init;
        slot.line = d.line;
        slot.grid = !isVectorBuffer( d.name );
        for ( const InitLayer& l : d.init )
            if ( l.kind == InitKind::Random ) slot.random = true;

        slot.complex_family = false;
        for ( DSL::VectorType t : d.types )
            if ( isComplexType( t ) ) {
                slot.complex_family = true;
                break;
            }

        slot.active = evaluateGate( slot, opts );
        index_[slot.name] = (int)slots_.size();
        slots_.push_back( std::move( slot ) );
    }

    // A matrix is an FFT mask when another matrix's `& fft mask` names it. Its
    // storage is the full-grid tagged mask buffer, not a subgrid grid matrix.
    for ( MatrixSlot& s : slots_ )
        for ( const MatrixSlot& o : slots_ )
            if ( o.fft_mask && *o.fft_mask == s.name ) { s.is_fft_mask = true; break; }

    // A slot named by a state's `& init envelope` / `& init copy` layer is an
    // initial-condition HOST source: it feeds the state's initial vector and is
    // not allocated as its own grid matrix (matching the historical behaviour
    // where `initial_state` had no device buffer).
    for ( const MatrixSlot& st : slots_ ) {
        if ( st.role != MatrixRole::State ) continue;
        for ( const InitLayer& l : st.init ) {
            if ( l.kind != InitKind::Envelope && l.kind != InitKind::Copy ) continue;
            if ( l.arg.empty() ) continue;
            const auto it = index_.find( l.arg );
            if ( it != index_.end() ) slots_[(std::size_t)it->second].init_source = true;
        }
    }

    // No envelope init layers are synthesized — an `& envelope` matrix is
    // populated by `--envelope` directly, and a state that wants it as an initial
    // condition declares `& init envelope <slot>` / `& init copy <slot>` itself.
}

std::vector<int> MatrixRegistry::stateComponents() const {
    std::vector<int> out;
    for ( std::size_t i = 0; i < slots_.size(); ++i )
        if ( slots_[i].role == MatrixRole::State ) out.push_back( (int)i );
    return out;
}

std::vector<int> MatrixRegistry::stateComponentsInGroup( const std::string& group ) const {
    std::vector<int> out;
    for ( std::size_t i = 0; i < slots_.size(); ++i )
        if ( slots_[i].role == MatrixRole::State && slots_[i].group && *slots_[i].group == group )
            out.push_back( (int)i );
    return out;
}

bool isOutputKeyword( const std::string& key ) {
    return key == "mat" || key == "scalar" || key == "all" || key == "max" || key == "initial"
        || key == "never";
}

bool isGlobPattern( const std::string& pattern ) {
    return pattern.find( '*' ) != std::string::npos || pattern.find( '?' ) != std::string::npos;
}

std::vector<OutputToken> parseOutputTokens( const std::vector<std::string>& keys ) {
    std::vector<std::string> raw;
    for ( const std::string& key : keys ) {
        std::string token;
        for ( const char c : key ) {
            if ( c == ',' || std::isspace( (unsigned char)c ) ) {
                if ( !token.empty() ) { raw.push_back( token ); token.clear(); }
            } else {
                token.push_back( c );
            }
        }
        if ( !token.empty() ) raw.push_back( token );
    }

    std::vector<OutputToken> out;
    bool exclude = false;
    for ( const std::string& t : raw ) {
        if ( t == "not" ) { exclude = true; continue; }
        OutputToken tok;
        tok.pattern = t;
        tok.exclude = exclude;
        exclude = false;
        out.push_back( std::move( tok ) );
    }
    return out;
}

bool outputPatternMatches( const MatrixSlot& slot, const std::string& pattern ) {
    const bool glob = isGlobPattern( pattern );
    // A glob without a leading wildcard also matches a whole `_`-delimited
    // segment of the name, so `fft*` reaches the synthesized `psi_fft` (and
    // `charge_fft`, ...) while `psi*` still means "starts with psi". The global
    // globMatch stays anchored because --help and the benchmark filters depend
    // on that; this is an output-selection rule only.
    const auto match = [&]( const std::string& name ) {
        if ( name.empty() ) return false;
        if ( !glob ) return pattern == name;
        if ( PHOENIX::CLIO::globMatch( pattern, name ) ) return true;
        if ( !pattern.empty() && pattern.front() != '*' && pattern.front() != '?' ) {
            for ( std::size_t p = name.find( '_' ); p != std::string::npos; p = name.find( '_', p + 1 ) )
                if ( PHOENIX::CLIO::globMatch( pattern, name.substr( p + 1 ) ) ) return true;
        }
        return false;
    };
    return match( slot.name ) || match( slot.output_name );
}

namespace {

// The keyword meaning differs between the runtime and startup passes, so the
// caller supplies the keyword match.
bool tokenMatches( const MatrixSlot& slot, const OutputToken& token, bool initial_pass ) {
    const std::string& p = token.pattern;
    if ( p == "all" ) return slot.grid;
    if ( p == "mat" ) return initial_pass ? slot.grid : slot.output;
    if ( p == "initial" ) return initial_pass ? slot.grid : false;
    if ( p == "scalar" || p == "max" ) return false;
    return outputPatternMatches( slot, p );
}

bool select( const MatrixSlot& slot, const std::vector<std::string>& keys, bool initial_pass ) {
    bool selected = false;
    for ( const OutputToken& token : parseOutputTokens( keys ) ) {
        // `never` is not a pattern: it deselects whatever came before it. It is
        // the stored form of `--output never` (and of a `<phase> never` list),
        // so a later include can still re-add a matrix.
        if ( token.pattern == "never" ) { selected = false; continue; }
        if ( tokenMatches( slot, token, initial_pass ) ) selected = !token.exclude;
    }
    return selected;
}

} // namespace

bool selectionSelects( const std::vector<std::string>& keys, std::initializer_list<const char*> aliases ) {
    bool selected = false;
    for ( const OutputToken& token : parseOutputTokens( keys ) ) {
        if ( token.pattern == "never" ) { selected = false; continue; }
        for ( const char* alias : aliases ) {
            if ( alias && token.pattern == alias ) { selected = !token.exclude; break; }
        }
    }
    return selected;
}

bool selectedForRuntimeOutput( const MatrixSlot& slot, const std::vector<std::string>& keys ) {
    return select( slot, keys, /*initial_pass=*/false );
}

bool selectedForInitialOutput( const MatrixSlot& slot, const std::vector<std::string>& keys ) {
    return select( slot, keys, /*initial_pass=*/true );
}

} // namespace PHOENIX::System
