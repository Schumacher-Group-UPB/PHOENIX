/**
 * @file matrix_registry.cpp
 * @brief Builds the matrix slots and answers declarative output selection.
 */

#include "system/definition/matrix_registry.hpp"

#include <algorithm>
#include <cctype>

#include "misc/commandline_io.hpp"
#include "misc/string_util.hpp"

namespace PHOENIX::System {

namespace {

/**
 * @brief True for either complex element family.
 * @param[in] t [DSL::VectorType] Element type to classify.
 * @return [bool] True for Complex32 and Complex64.
 */
bool isComplexType( DSL::VectorType t ) {
    return t == DSL::VectorType::Complex32 || t == DSL::VectorType::Complex64;
}

/**
 * @brief True for the synthesized 1-D temporal-amplitude buffers.
 * Only the parser-synthesized `<slot>_amp` / `<slot>_amp_next` pair is 1-D; the
 * `& regen` noise field is a normal grid matrix and must not be excluded.
 * @param[in] name [const std::string&] Matrix name.
 * @return [bool] True when @p name ends in `_amp` or `_amp_next`.
 */
bool isVectorBuffer( const std::string& name ) {
    return Str::endsWith( name, "_amp" ) || Str::endsWith( name, "_amp_next" );
}

/**
 * @brief Group count for one declared matrix.
 * An `& envelope` matrix takes its count from the envelope registry, and an
 * absent entry means 0 groups so an unpopulated envelope allocates nothing. Any
 * other matrix is single-group unless it opts in with `& count N`.
 * @param[in] d [const MatrixDecl&] Matrix declaration; its `envelope` flag and `& count` value select the rule.
 * @param[in] opts [const MatrixBuildOptions&] Supplies the per-envelope group counts.
 * @return [int] Number of groups to allocate; 0 for an envelope matrix with no registered entry.
 */
int resolveGroupCount( const MatrixDecl& d, const MatrixBuildOptions& opts ) {
    if ( d.envelope ) {
        const auto it = opts.envelope_groups.find( d.name );
        return it == opts.envelope_groups.end() ? 0 : std::max( 0, it->second );
    }
    return std::max( 1, d.group_count );
}

}

bool MatrixRegistry::evaluateGate( const MatrixSlot& slot, const MatrixBuildOptions& opts ) {
    if ( !slot.only_when ) return true;

    const std::string& g = *slot.only_when;

    if ( const auto it = opts.guards.find( g ); it != opts.guards.end() )
        return it->second != 0;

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

    for ( MatrixSlot& s : slots_ )
        for ( const MatrixSlot& o : slots_ )
            if ( o.fft_mask && *o.fft_mask == s.name ) { s.is_fft_mask = true; break; }

    for ( const MatrixSlot& st : slots_ ) {
        if ( st.role != MatrixRole::State ) continue;
        for ( const InitLayer& l : st.init ) {
            if ( l.kind != InitKind::Envelope && l.kind != InitKind::Copy ) continue;
            if ( l.arg.empty() ) continue;
            const auto it = index_.find( l.arg );
            if ( it != index_.end() ) slots_[(std::size_t)it->second].init_source = true;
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

/**
 * @brief Evaluates one token against a slot for the given pass.
 * A keyword's meaning differs between the runtime and startup passes, so the
 * pass is a parameter rather than a per-call variant of this predicate.
 * @param[in] slot [const MatrixSlot&] Matrix slot whose output flags are tested.
 * @param[in] token [const OutputToken&] Parsed output selector token.
 * @param[in] initial_pass [bool] True for the startup pass, false for the runtime pass.
 * @return [bool] True when the token's pattern applies to @p slot in this pass.
 */
bool tokenMatches( const MatrixSlot& slot, const OutputToken& token, bool initial_pass ) {
    const std::string& p = token.pattern;
    if ( p == "all" ) return slot.grid;
    if ( p == "mat" ) return initial_pass ? slot.grid : slot.output;
    if ( p == "initial" ) return initial_pass ? slot.grid : false;
    if ( p == "scalar" || p == "max" ) return false;
    return outputPatternMatches( slot, p );
}

/**
 * @brief Applies the token list left to right; the last matching token wins.
 * @param[in] slot [const MatrixSlot&] Matrix slot being tested.
 * @param[in] keys [const std::vector<std::string>&] Selector keywords, parsed into tokens.
 * @param[in] initial_pass [bool] True for the startup pass, false for the runtime pass.
 * @return [bool] True when the last token matching @p slot is not an exclusion; false when none matches or a `never` token comes last.
 */
bool select( const MatrixSlot& slot, const std::vector<std::string>& keys, bool initial_pass ) {
    bool selected = false;
    for ( const OutputToken& token : parseOutputTokens( keys ) ) {
        if ( token.pattern == "never" ) { selected = false; continue; }
        if ( tokenMatches( slot, token, initial_pass ) ) selected = !token.exclude;
    }
    return selected;
}

}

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
    return select( slot, keys, false );
}

bool selectedForInitialOutput( const MatrixSlot& slot, const std::vector<std::string>& keys ) {
    return select( slot, keys, true );
}

}
