/**
 * @file envelope.cpp
 * @brief Envelope term construction, move bookkeeping and compute-mode resolution.
 * Layer assignment lives in `envelope_layers.cpp`, command-line parsing in `envelope_parse.cpp`,
 * host evaluation in `envelope_evaluate.cpp` and the textual forms in `envelope_print.cpp`.
 */

#include <map>
#include <stdexcept>
#include <string>
#include "core/types.hpp"
#include "misc/print.hpp"
#include "system/envelope.hpp"
#include "system/envelope_expression.hpp"

/**
 * @brief Looks a keyword up in @p eval, or throws naming the keyword and the valid ones.
 * @tparam eval_enum Enumeration the keyword maps to.
 * @param[in] name [const std::string&] Keyword to resolve.
 * @param[in] kind [const char*] What the keyword selects, for the message (`type`, `behaviour`, `temporal`).
 * @param[in] eval [const std::map<std::string, eval_enum>&] Keyword table.
 * @throws std::runtime_error When @p name is not a key of @p eval.
 * @return [eval_enum] The value @p name maps to.
 */
template <class eval_enum> eval_enum _lookup_enum_keyword( const std::string& name, const char* kind, const std::map<std::string, eval_enum>& eval ) {
    const auto it = eval.find( name );
    if ( it != eval.end() ) return it->second;
    std::string valid;
    for ( const auto& entry : eval )
        valid += ( valid.empty() ? "" : ", " ) + entry.first;
    throw std::runtime_error( "Unknown envelope " + std::string( kind ) + " '" + name + "' (valid: " + valid + ")." );
}

/**
 * @brief ORs the enum values of the @p split_at separated names in @p input.
 * @tparam eval_enum Enumeration with a bitwise `|`.
 * @param[in] input [const std::string&] Names joined by @p split_at, for example `gauss+local`.
 * @param[in] split_at [std::string] Separator between the names.
 * @param[in] kind [const char*] What the names select, for the error message.
 * @param[in] eval [const std::map<std::string, eval_enum>&] Keyword table.
 * @throws std::runtime_error When a name is not in @p eval.
 * @return [eval_enum] The combined value.
 */
template <class eval_enum> eval_enum _cast_string_list_to_enum( const std::string& input, std::string split_at, const char* kind, const std::map<std::string, eval_enum>& eval ) {
    eval_enum ret = static_cast<eval_enum>( 0 );
    std::string::size_type pos = 0;
    std::string::size_type prev = 0;
    while ( ( pos = input.find( split_at, prev ) ) != std::string::npos ) {
        const auto substr = input.substr( prev, pos - prev );
        ret = ret | _lookup_enum_keyword( substr, kind, eval );
        prev = pos + 1;
    }
    const auto substr = input.substr( prev, pos - prev );
    ret = ret | _lookup_enum_keyword( substr, kind, eval );
    return ret;
}

void PHOENIX::Envelope::addSpacial( PHOENIX::Type::real amp, PHOENIX::Type::real width_x, PHOENIX::Type::real width_y, PHOENIX::Type::real x, PHOENIX::Type::real y, PHOENIX::Type::real exponent, const std::string& s_type, const std::string& s_behavior, const std::string& s_m, PHOENIX::Type::real k0_x, PHOENIX::Type::real k0_y, AdsMode p_ads_mode, PHOENIX::Type::real p_ads_value ) {
    this->amp.push_back( amp );
    this->width_x.push_back( width_x );
    this->width_y.push_back( width_y );
    this->x.push_back( x );
    this->y.push_back( y );
    this->exponent.push_back( exponent );
    this->k0_x.push_back( k0_x );
    this->k0_y.push_back( k0_y );
    this->s_type.push_back( s_type );
    auto type = _cast_string_list_to_enum<EnvType>( s_type, "+", "type", TypeFromString );
    this->type.push_back( type );
    this->s_behavior.push_back( s_behavior );
    auto behavior = _cast_string_list_to_enum<Behavior>( s_behavior, "+", "behaviour", BehaviorFromString );
    this->behavior.push_back( behavior );
    if ( s_m == "None" or s_m == "none" )
        this->m.emplace_back( 0 );
    else
        this->m.emplace_back( std::stoi( s_m ) );
    this->load_path.push_back( "" );
    this->expr.emplace_back();
    this->ads_mode.push_back( p_ads_mode );
    this->ads_value.push_back( p_ads_value );
    this->move_kind.push_back( Move::None );
    this->move_p1.push_back( 0.0 );
    this->move_p2.push_back( 0.0 );
    this->move_p3.push_back( 0.0 );
    this->move_p4.push_back( 0.0 );
    this->move_points.emplace_back();
    this->move_custom_path.emplace_back();
    this->group_identifier.push_back( this->layer_count_ );
    this->layer_count_++;
}

void PHOENIX::Envelope::addSpacial( const std::string& path, PHOENIX::Type::real amp, const std::string& s_behaviour ) {
    this->amp.push_back( amp );
    width_x.push_back( 0 );
    width_y.push_back( 0 );
    x.push_back( 0 );
    y.push_back( 0 );
    exponent.push_back( 0 );
    k0_x.push_back( 0 );
    k0_y.push_back( 0 );
    s_type.push_back( "" );
    type.push_back( EnvType::Gauss );
    this->s_behavior.push_back( s_behaviour );
    auto behavior = _cast_string_list_to_enum<Behavior>( s_behaviour, "+", "behaviour", BehaviorFromString );
    this->behavior.push_back( behavior );
    m.emplace_back( 0 );
    load_path.push_back( path );
    this->expr.emplace_back();
    this->ads_mode.push_back( AdsMode::None );
    this->ads_value.push_back( 0.0 );
    this->move_kind.push_back( Move::None );
    this->move_p1.push_back( 0.0 );
    this->move_p2.push_back( 0.0 );
    this->move_p3.push_back( 0.0 );
    this->move_p4.push_back( 0.0 );
    this->move_points.emplace_back();
    this->move_custom_path.emplace_back();
    this->group_identifier.push_back( this->layer_count_ );
    this->layer_count_++;
}

void PHOENIX::Envelope::addSpacialExpression( const std::string& text, PHOENIX::Type::real amp, const std::string& s_behaviour ) {
    const auto first = text.find_first_not_of( " \t\r\n" );
    const auto last = text.find_last_not_of( " \t\r\n" );
    const std::string trimmed = first == std::string::npos ? std::string() : text.substr( first, last - first + 1 );
    if ( trimmed.empty() )
        throw std::runtime_error( "Envelope formula is empty." );
    EnvelopeExpression compiled;
    std::string error;
    if ( !EnvelopeExpression::compile( trimmed, compiled, error ) )
        throw std::runtime_error( "Envelope formula '" + trimmed + "': " + error + "." );
    addSpacial( std::string(), amp, s_behaviour );
    expr.back() = trimmed;
}

void PHOENIX::Envelope::addTemporal( PHOENIX::Type::real t0, PHOENIX::Type::real sigma, PHOENIX::Type::real freq, const std::string& s_temp ) {
    this->t0.push_back( t0 );
    this->sigma.push_back( sigma );
    this->freq.push_back( freq );
    this->s_temp.push_back( s_temp );
    auto temp = _cast_string_list_to_enum<Temporal>( s_temp, "+", "temporal", TemporalFromString );
    temporal.push_back( temp );
    load_path_temporal.push_back( "" );

    const int term = (int)amp.size() - 1;
    this->temporal_term.push_back( term >= 0 ? term : 0 );
    this->temporal_layer.push_back( term >= 0 && term < (int)group_identifier.size() ? group_identifier[(size_t)term] : 0 );
}

void PHOENIX::Envelope::addTemporal( const std::string& path ) {
    t0.push_back( 0 );
    sigma.push_back( 0 );
    freq.push_back( 0 );
    s_temp.push_back( "loaded" );
    temporal.push_back( Temporal::Loaded );
    load_path_temporal.push_back( path );

    const int term = (int)amp.size() - 1;
    this->temporal_term.push_back( term >= 0 ? term : 0 );
    this->temporal_layer.push_back( term >= 0 && term < (int)group_identifier.size() ? group_identifier[(size_t)term] : 0 );
}

int PHOENIX::Envelope::size() const {
    return amp.size();
}

int PHOENIX::Envelope::groupSize() const {
    return layer_count_;
}

int PHOENIX::Envelope::sizeOfGroup( int g ) const {
    int count = 0;
    for ( int i = 0; i < group_identifier.size(); i++ ) {
        if ( group_identifier[i] == g )
            count++;
    }
    return count;
}

int PHOENIX::Envelope::moveArity( Move kind ) {
    return envelopeMoveArity( kind );
}

void PHOENIX::Envelope::addMove( Move kind, PHOENIX::Type::real p1, PHOENIX::Type::real p2,
                                 PHOENIX::Type::real p3, PHOENIX::Type::real p4,
                                 std::vector<PHOENIX::Type::real> points, const std::string& path ) {
    if ( amp.empty() ) return;
    const std::size_t i = amp.size() - 1;
    if ( i >= move_kind.size() ) return;
    move_kind[i] = kind;
    move_p1[i] = p1;
    move_p2[i] = p2;
    move_p3[i] = p3;
    move_p4[i] = p4;
    if ( i < move_points.size() ) move_points[i] = std::move( points );
    if ( i < move_custom_path.size() ) move_custom_path[i] = path;
}

bool PHOENIX::Envelope::hasMove() const {
    for ( const Move m : move_kind )
        if ( m != Move::None ) return true;
    return false;
}

bool PHOENIX::Envelope::hasExpression() const {
    for ( const std::string& e : expr )
        if ( !e.empty() ) return true;
    return false;
}

bool PHOENIX::Envelope::chainNeedsHost() const {
    if ( !isTemporalChain() ) return false;
    if ( hasExpression() ) return true;
    for ( const std::string& p : load_path )
        if ( !p.empty() ) return true;
    for ( const Temporal k : temporal )
        if ( !( k & Temporal::Constant ) && ( k & Temporal::Loaded ) ) return true;
    return false;
}

PHOENIX::Envelope::ComputeMode PHOENIX::Envelope::resolvedComputeMode() const {
    if ( isTemporalChain() ) return chainNeedsHost() ? ComputeMode::Cached : ComputeMode::Device;
    if ( hasMove() ) return ComputeMode::Device;
    if ( compute_mode == ComputeMode::Device ) return ComputeMode::Device;
    return ComputeMode::Cached;
}

void PHOENIX::Envelope::normalizeComputeMode( const std::string& slot, bool warn ) {
    const std::string label = slot.empty() ? std::string( "<envelope>" ) : ( "'" + slot + "'" );
    if ( chainNeedsHost() ) {
        if ( compute_mode != ComputeMode::Device ) return;
        compute_mode = ComputeMode::Cached;
        if ( warn )
            PHOENIX::print::warn( "Envelope " + label + ": an operator chain with time-dependent factors and a "
                                  "file-loaded or formula component cannot be computed on the device, so 'compute device' is "
                                  "overridden to 'cached' (re-evaluated on the host every step)." );
        return;
    }
    if ( compute_mode != ComputeMode::Cached ) return;
    if ( isTemporalChain() ) {
        compute_mode = ComputeMode::Device;
        if ( warn )
            PHOENIX::print::warn( "Envelope " + label + ": an operator chain whose time dependence does not factor "
                                  "out cannot be cached, so 'compute cached' is overridden to 'device' (inline). "
                                  "Remove 'compute cached' (or use 'compute auto') to silence this warning." );
        return;
    }
    if ( !hasMove() ) return;
    compute_mode = ComputeMode::Device;
    if ( !warn )
        return;
    PHOENIX::print::warn( "Envelope " + label + ": 'compute cached' and a moving envelope are INCOMPATIBLE settings. "
                          "A moving envelope cannot be cached, so move wins over the compute type: using 'device' "
                          "(inline). Remove 'compute cached' (or use 'compute auto') to silence this warning." );
}
