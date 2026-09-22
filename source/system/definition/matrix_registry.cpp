// C1 subplan 04 — MatrixRegistry construction from a SystemDocument.
//
// Host-only and backend-neutral. See include/system/definition/matrix_registry.hpp
// for the model. The allocation gate here intentionally maps the legacy GP
// guard names onto the pre-existing `use_*` booleans (the subplan-05 seam);
// unknown guards default to active so a not-yet-understood declaration still
// allocates rather than silently disappearing.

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

// C1 subplan 18: a 1-D buffer rather than an N_c x N_r grid matrix. The
// temporal-amplitude pair (`<slot>_amp` / `<slot>_amp_next`, subplan 19) and the
// noise field `dW` are the only such declared matrices; they are excluded from
// the `all` token.
bool isVectorBuffer( const std::string& name ) {
    return endsWith( name, "_amp" ) || endsWith( name, "_amp_next" )
        || name == "dW" || name == "random_number";
}

bool hasEnvelopeLayer( const std::vector<InitLayer>& layers ) {
    for ( const InitLayer& l : layers )
        if ( l.kind == InitKind::Envelope ) return true;
    return false;
}

// Group count for a declared matrix. The built-in files do not declare
// `count <n>` yet, so the GP envelope matrices derive theirs from the runtime
// envelope sizes (subplan 08 owns making this fully declarative).
int resolveGroupCount( const MatrixDecl& d, const MatrixBuildOptions& opts ) {
    if ( d.group_count > 1 ) return d.group_count;
    const bool minus = d.name.size() >= 6 && d.name.compare( d.name.size() - 6, 6, "_minus" ) == 0;
    const bool plus = d.name.size() >= 5 && d.name.compare( d.name.size() - 5, 5, "_plus" ) == 0;
    const bool envelope_like = d.name.find( "pump" ) != std::string::npos
                            || d.name.find( "pulse" ) != std::string::npos
                            || d.name.find( "potential" ) != std::string::npos;
    if ( !envelope_like ) return 1;
    if ( minus && !plus ) return opts.groups_minus;
    return opts.groups_plus;
}

} // namespace

bool MatrixRegistry::evaluateGate( const MatrixSlot& slot, const MatrixBuildOptions& opts ) {
    if ( opts.dense ) return true; // -dense equivalent forces every declared matrix
    if ( !slot.only_when ) return true;

    const std::string& g = *slot.only_when;

    // C1 subplan 05: a real evaluated guard wins when present. `evaluateGuards`
    // always emits every declared guard, so a guard-gated slot is decided by the
    // boolean expression rather than by name matching.
    if ( const auto it = opts.guards.find( g ); it != opts.guards.end() )
        return it->second != 0;

    // Legacy boolean mapping (subplan-04 seam): keeps the registry unit test and
    // any caller that has not yet evaluated the guards working.
    if ( g == "PHOENIX_USE_TETM" )       return opts.use_twin_mode;
    if ( g == "PHOENIX_USE_RESERVOIR" )  return opts.use_reservoir;
    if ( g == "PHOENIX_USE_STOCHASTIC" ) return opts.use_stochastic;
    if ( g == "PHOENIX_USE_FFT" )        return opts.use_fft;
    if ( g == "PHOENIX_USE_FFT_MASK" )   return opts.use_fft;
    // Unknown guard with no evaluated value: a declared matrix is treated as
    // present rather than silently dropped.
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
        slot.output_name = d.output_name.empty() ? d.name : d.output_name;
        slot.optional = d.optional;
        slot.regen = d.regen;
        slot.normalize = d.normalize;
        slot.default_text = d.default_text;
        slot.fft_filter_by = d.fft_filter_by;
        slot.only_when = d.only_when;
        slot.group = d.group;
        slot.init = d.init;
        slot.line = d.line;
        slot.grid = !isVectorBuffer( d.name );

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

    // Synthesize the `envelope` init layers from the envelope section: every
    // envelope slot that targets a matrix contributes one layer to it, in
    // declaration order (D-C1-16 / D-C1-36). Matrix-declared layers keep their
    // order and win if they already contain an envelope layer.
    for ( std::size_t e = 0; e < doc.envelopes.size(); ++e ) {
        const EnvelopeSlotDecl& env = doc.envelopes[e];
        const int mi = find( env.target_matrix );
        if ( mi < 0 ) continue; // the 01 parser validates targets; defensive
        MatrixSlot& slot = slots_[(std::size_t)mi];
        slot.envelope_slots.push_back( (int)e );
        if ( !hasEnvelopeLayer( slot.init ) ) {
            InitLayer layer;
            layer.kind = InitKind::Envelope;
            layer.arg = env.name;
            layer.line = env.line;
            slot.init.push_back( std::move( layer ) );
        }
    }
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

// ---------------------------------------------------------------------------
// Declarative output selection (C1 subplan 12, extended by subplan 18).
// ---------------------------------------------------------------------------

bool isOutputKeyword( const std::string& key ) {
    return key == "mat" || key == "scalar" || key == "all" || key == "max" || key == "initial";
}

bool isGlobPattern( const std::string& pattern ) {
    return pattern.find( '*' ) != std::string::npos || pattern.find( '?' ) != std::string::npos;
}

std::vector<OutputToken> parseOutputTokens( const std::vector<std::string>& keys ) {
    // Flatten whitespace and/or comma separation, then resolve a `not` prefix.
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
    const auto match = [&]( const std::string& name ) {
        if ( name.empty() ) return false;
        return glob ? PHOENIX::CLIO::globMatch( pattern, name ) : pattern == name;
    };
    return match( slot.name ) || match( slot.output_name );
}

namespace {

// Does `token` add/remove `slot`? The keyword meaning differs between the
// runtime and startup passes, so the caller supplies the keyword match.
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
    for ( const OutputToken& token : parseOutputTokens( keys ) )
        if ( tokenMatches( slot, token, initial_pass ) ) selected = !token.exclude;
    return selected;
}

} // namespace

bool selectedForRuntimeOutput( const MatrixSlot& slot, const std::vector<std::string>& keys ) {
    return select( slot, keys, /*initial_pass=*/false );
}

bool selectedForInitialOutput( const MatrixSlot& slot, const std::vector<std::string>& keys ) {
    return select( slot, keys, /*initial_pass=*/true );
}

} // namespace PHOENIX::System
