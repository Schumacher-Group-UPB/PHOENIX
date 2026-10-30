#include <iostream>
#include <sstream>
#include <limits>
#include <algorithm>
#include <cstdlib>
#include <unordered_map>
#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "misc/escape_sequences.hpp"
#include "system/envelope.hpp"
#include "system/filehandler.hpp"

// Parse a custom-move spec string ("t1,x1,y1,t2,x2,y2,...") into flat triples.
// Values may be separated by commas and/or whitespace.
static std::vector<PHOENIX::Type::real> parseMovePoints( const std::string& spec ) {
    std::vector<PHOENIX::Type::real> out;
    std::string cur;
    auto flush = [&]() {
        if ( cur.empty() ) return;
        out.push_back( (PHOENIX::Type::real)std::strtod( cur.c_str(), nullptr ) );
        cur.clear();
    };
    for ( char ch : spec ) {
        if ( ch == ',' || ch == ' ' || ch == '\t' || ch == ';' )
            flush();
        else
            cur.push_back( ch );
    }
    flush();
    return out;
}

template <class eval_enum>
eval_enum _cast_string_list_to_enum( const std::string& input, std::string split_at, std::map<std::string, eval_enum> eval ) {    eval_enum ret = static_cast<eval_enum>( 0 );
    std::string::size_type pos = 0;
    std::string::size_type prev = 0;
    while ( ( pos = input.find( split_at, prev ) ) != std::string::npos ) {
        const auto substr = input.substr( prev, pos - prev );
        const eval_enum eval_result = eval.at( substr );
        ret = ret | eval_result;
        prev = pos + 1;
    }
    const auto substr = input.substr( prev, pos - prev );
    const eval_enum eval_result = eval.at( substr );
    ret = ret | eval_result;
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
    // `noDivide` was removed when peak amplitude became the default. Do not let
    // it fall through to the enum map's out_of_range: give the migration text.
    if ( s_type.find( "noDivide" ) != std::string::npos )
        throw std::runtime_error( "Envelope: the 'noDivide' type flag was removed. Peak amplitude is now the default; "
                                  "pass 'normalize' in `type` to divide by sqrt(2*pi*wx*wy) if you need the old "
                                  "divided behaviour." );
    this->s_type.push_back( s_type );
    auto type = _cast_string_list_to_enum<EnvType>( s_type, "+", TypeFromString );
    this->type.push_back( type );
    this->s_behavior.push_back( s_behavior );
    auto behavior = _cast_string_list_to_enum<Behavior>( s_behavior, "+", BehaviorFromString );
    this->behavior.push_back( behavior );
    if ( s_m == "None" or s_m == "none" )
        this->m.emplace_back( 0 );
    else
        this->m.emplace_back( std::stoi( s_m ) );
    // Add dummy to path
    this->load_path.push_back( "" );
    this->ads_mode.push_back( p_ads_mode );
    this->ads_value.push_back( p_ads_value );
    // Static by default; `addMove` fills the movement for this term.
    this->move_kind.push_back( Move::None );
    this->move_p1.push_back( 0.0 );
    this->move_p2.push_back( 0.0 );
    this->move_p3.push_back( 0.0 );
    this->move_p4.push_back( 0.0 );
    this->move_points.emplace_back();
    this->move_custom_path.emplace_back();
    // Every addSpacial opens a new term/layer. finalizeLayers() may later
    // collapse it with an identical spatial profile.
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
    auto behavior = _cast_string_list_to_enum<Behavior>( s_behaviour, "+", BehaviorFromString );
    this->behavior.push_back( behavior );
    m.emplace_back( 0 );
    load_path.push_back( path );
    this->ads_mode.push_back( AdsMode::None );
    this->ads_value.push_back( 0.0 );
    this->move_kind.push_back( Move::None );
    this->move_p1.push_back( 0.0 );
    this->move_p2.push_back( 0.0 );
    this->move_p3.push_back( 0.0 );
    this->move_p4.push_back( 0.0 );
    this->move_points.emplace_back();
    this->move_custom_path.emplace_back();
    // A file-loaded spatial component opens a new term/layer.
    this->group_identifier.push_back( this->layer_count_ );
    this->layer_count_++;
}

void PHOENIX::Envelope::addTemporal( PHOENIX::Type::real t0, PHOENIX::Type::real sigma, PHOENIX::Type::real freq, const std::string& s_temp ) {
    // Temporal components are not de-duplicated by signature; each is attached to
    // the term opened by the preceding addSpacial. Several temporal components
    // may share a layer and are summed in updateTemporal().
    this->t0.push_back( t0 );
    this->sigma.push_back( sigma );
    this->freq.push_back( freq );
    this->s_temp.push_back( s_temp );
    auto temp = _cast_string_list_to_enum<Temporal>( s_temp, "+", TemporalFromString );
    temporal.push_back( temp );
    // Add Dummy to path
    load_path_temporal.push_back( "" );

    const int term = (int)amp.size() - 1;
    this->temporal_term.push_back( term >= 0 ? term : 0 );
    this->temporal_layer.push_back( term >= 0 && term < (int)group_identifier.size() ? group_identifier[(size_t)term] : 0 );
}

void PHOENIX::Envelope::addTemporal( const std::string& path ) {
    // Loaded temporal component, attached to the preceding term.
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

// The number of layers == the number of spatial buffers. Each layer carries a
// (possibly summed) temporal amplitude, so the kernel reads one `NAME_amp[g]`
// per layer.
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
    // Movement attaches to the most recent spatial term, like `addTemporal`.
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

PHOENIX::Envelope::ComputeMode PHOENIX::Envelope::resolvedComputeMode() const {
    // A chain needs the running value of the slot, including per-term temporal
    // factors, so it is materialized on the host and always read as a matrix.
    if ( chain_ ) return ComputeMode::Cached;
    // Motion dominates the compute type: a moving envelope cannot be cached, so
    // even an explicit `Cached` resolves to `Device` (an incompatible setting
    // combination, see normalizeComputeMode()).
    if ( hasMove() ) return ComputeMode::Device;
    if ( compute_mode == ComputeMode::Device ) return ComputeMode::Device;
    // Auto (and an explicit Cached) on a static envelope.
    return ComputeMode::Cached;
}

void PHOENIX::Envelope::normalizeComputeMode( const std::string& slot, bool warn ) {
    // A chain is always host-evaluated. Rewrite an explicit `device` so the GUI
    // and the solver agree; warn once because the user asked for something the
    // operator chain cannot do inline (per-term temporal factors).
    if ( chain_ ) {
        if ( compute_mode == ComputeMode::Device ) {
            compute_mode = ComputeMode::Cached;
            if ( warn ) {
                const std::string label = slot.empty() ? std::string( "<envelope>" ) : ( "'" + slot + "'" );
                PHOENIX::print::warn( "Envelope " + label + ": an operator chain is evaluated as one ordered "
                                      "expression on the host, so 'compute device' is overridden to 'cached'." );
            }
        }
        return;
    }
    // Explicit `compute cached` + motion is an incompatible setting combination.
    // The raw field is rewritten here so every consumer (emitter, solver, GUI)
    // sees `device`; calling this again is a no-op, so the warning is printed
    // once per offending slot. The GUI preview rebuilds call it with warn=false.
    if ( compute_mode != ComputeMode::Cached || !hasMove() )
        return;
    compute_mode = ComputeMode::Device;
    if ( !warn )
        return;
    const std::string label = slot.empty() ? std::string( "<envelope>" ) : ( "'" + slot + "'" );
    PHOENIX::print::warn( "Envelope " + label + ": 'compute cached' and a moving envelope are INCOMPATIBLE settings. "
                          "A moving envelope cannot be cached, so move wins over the compute type: using 'device' "
                          "(inline). Remove 'compute cached' (or use 'compute auto') to silence this warning." );
}

// Minimal-buffer merge; see the header for the rule.
void PHOENIX::Envelope::finalizeLayers( const std::string& name, bool log ) {
    const int n_terms = (int)amp.size();
    const std::string label = name.empty() ? std::string( "<envelope>" ) : ( "'" + name + "'" );

    if ( n_terms == 0 ) {
        chain_ = false;
        layer_count_ = 0;
        group_identifier.clear();
        temporal_layer.assign( temporal.size(), 0 );
        temporal_envelope.assign( 0, PHOENIX::Type::complex( 1.0, 0.0 ) );
        return;
    }

    // Temporal components attached to each term (the `add` they followed).
    std::vector<std::vector<int>> term_temporals( (size_t)n_terms );
    for ( int j = 0; j < (int)temporal.size(); j++ ) {
        int t = ( j < (int)temporal_term.size() ) ? temporal_term[(size_t)j] : 0;
        if ( t < 0 || t >= n_terms ) t = n_terms - 1;
        term_temporals[(size_t)t].push_back( j );
    }

    const int prec = std::numeric_limits<PHOENIX::Type::real>::max_digits10;
    auto spatial_sig = [&]( int i ) {
        std::ostringstream o;
        o << std::setprecision( prec ) << amp[i] << '|' << width_x[i] << '|' << width_y[i] << '|' << x[i] << '|' << y[i]
          << '|' << exponent[i] << '|' << k0_x[i] << '|' << k0_y[i] << '|' << m[i] << '|' << s_type[i] << '|'
          << s_behavior[i] << '|' << load_path[i] << '|' << (int)ads_mode[i] << '|' << ads_value[i]
          << '|' << (int)move_kind[i] << '|' << move_p1[i] << '|' << move_p2[i] << '|' << move_p3[i] << '|' << move_p4[i];
        if ( i < (int)move_points.size() ) {
            o << "|mp";
            for ( const auto v : move_points[i] ) o << ',' << v;
        }
        if ( i < (int)move_custom_path.size() ) o << "|mfp" << move_custom_path[i];
        return o.str();
    };
    auto temporal_sig = [&]( int j ) {
        std::ostringstream o;
        o << std::setprecision( prec ) << s_temp[j] << '|' << t0[j] << '|' << sigma[j] << '|' << freq[j] << '|'
          << load_path_temporal[j];
        return o.str();
    };
    // The motion of a term. Pass 2 must NOT merge layers whose motion differs:
    // a merged buffer is written ONCE and then translated by a single move, so a
    // static and a moving layer (or two layers moving differently) can never
    // share one buffer.
    auto move_sig = [&]( int i ) {
        std::ostringstream o;
        o << std::setprecision( prec ) << (int)move_kind[i] << ',' << move_p1[i] << ',' << move_p2[i] << ','
          << move_p3[i] << ',' << move_p4[i];
        if ( i < (int)move_points.size() ) {
            o << "|";
            for ( const auto pv : move_points[i] ) o << pv << ',';
        }
        return o.str();
    };
    auto is_pure_add = [&]( int i ) { return behavior[i] == Behavior::Add; };

    // Any non-add operator forces one ordered chain. The per-layer model sums
    // layers in the kernel, which is only valid for `add`; a chain must see the
    // running value (see Behavior). `finalizeLayers` collapses it below.
    chain_ = false;
    for ( int i = 0; i < n_terms; i++ )
        if ( !is_pure_add( i ) ) {
            chain_ = true;
            break;
        }

    struct Layer {
        std::vector<int> terms;      // kept spatial/term indices (spatial summed)
        std::vector<int> temporals;  // temporal component indices (temporals summed)
        std::vector<int> origin;     // every original term that fed this layer (logging)
        bool is_add = false;
        int  order = 0;
    };

    std::vector<Layer> layers;

    // Pass 1 (additive): terms sharing an identical spatial profile collapse into
    // one layer — the spatial profile is written once, the temporal lists are
    // concatenated.
    std::unordered_map<std::string, int> sig_to_layer;
    std::vector<int> rep( (size_t)n_terms );
    for ( int i = 0; i < n_terms; i++ ) {
        rep[(size_t)i] = i;
        if ( !is_pure_add( i ) ) continue;
        const std::string sig = spatial_sig( i );
        auto it = sig_to_layer.find( sig );
        int li;
        if ( it == sig_to_layer.end() ) {
            Layer L;
            L.is_add = true;
            L.order = i;
            L.terms.push_back( i );
            li = (int)layers.size();
            sig_to_layer.emplace( sig, li );
            layers.push_back( std::move( L ) );
        } else {
            li = it->second;
            rep[(size_t)i] = layers[(size_t)li].terms.front();
        }
        auto& L = layers[(size_t)li];
        L.temporals.insert( L.temporals.end(), term_temporals[(size_t)i].begin(), term_temporals[(size_t)i].end() );
        L.origin.push_back( i );
    }

    // Non-additive terms never merge: each keeps its own layer.
    for ( int i = 0; i < n_terms; i++ ) {
        if ( is_pure_add( i ) ) continue;
        Layer L;
        L.is_add = false;
        L.order = i;
        L.terms.push_back( i );
        L.temporals = term_temporals[(size_t)i];
        L.origin.push_back( i );
        layers.push_back( std::move( L ) );
    }

    // Pass 2: additive layers sharing an identical temporal multiset merge —
    // their spatial profiles are summed into one buffer, the temporals kept once.
    std::vector<Layer> merged;
    std::unordered_map<std::string, int> key_to_layer;
    for ( auto& L : layers ) {
        if ( !L.is_add ) {
            merged.push_back( std::move( L ) );
            continue;
        }
        std::vector<std::string> keys;
        keys.reserve( L.temporals.size() );
        for ( int j : L.temporals ) keys.push_back( temporal_sig( j ) );
        std::sort( keys.begin(), keys.end() );
        std::string key;
        for ( const auto& k : keys ) {
            key += k;
            key.push_back( '\x1f' );
        }
        // Motion: layers that move differently (or one moving, one static) must
        // not collapse into one buffer.
        for ( int t : L.terms ) {
            key += move_sig( t );
            key.push_back( '\x1f' );
        }
        auto it = key_to_layer.find( key );
        if ( it == key_to_layer.end() ) {
            key_to_layer.emplace( key, (int)merged.size() );
            merged.push_back( std::move( L ) );
        } else {
            Layer& M = merged[(size_t)it->second];
            if ( log ) {
                std::string temps;
                for ( int j : L.temporals ) temps += ( temps.empty() ? "" : "+" ) + s_temp[(size_t)j];
                PHOENIX::print::debug( "Envelope " + label + ": merging a layer sharing temporal ["
                                      + ( temps.empty() ? std::string( "none" ) : temps ) + "] (spatial profiles summed)" );
            }
            M.terms.insert( M.terms.end(), L.terms.begin(), L.terms.end() );
            M.origin.insert( M.origin.end(), L.origin.begin(), L.origin.end() );
            M.order = std::min( M.order, L.order );
        }
    }
    layers = std::move( merged );
    std::sort( layers.begin(), layers.end(), []( const Layer& a, const Layer& b ) { return a.order < b.order; } );

    // Operator chain: one layer, original term order, nothing merged. The layer
    // body applies every term's operator in sequence, so `A multiply B` really
    // is A*B instead of two layers the kernel would add.
    if ( chain_ ) {
        Layer all;
        all.is_add = false;
        all.order = 0;
        for ( int i = 0; i < n_terms; i++ ) {
            rep[(std::size_t)i] = i;
            all.terms.push_back( i );
            all.temporals.insert( all.temporals.end(), term_temporals[(std::size_t)i].begin(),
                                  term_temporals[(std::size_t)i].end() );
            all.origin.push_back( i );
        }
        layers.clear();
        layers.push_back( std::move( all ) );
        if ( log )
            PHOENIX::print::info( "Envelope " + label + ": operator chain, evaluated in order (one buffer)" );
    }

    // Final layer index for every kept term; old-term -> new-term remap.
    std::vector<int> old_to_new( (size_t)n_terms, -1 );
    std::vector<int> term_layer( (size_t)n_terms, -1 );
    int next = 0;
    for ( int g = 0; g < (int)layers.size(); g++ )
        for ( int t : layers[(size_t)g].terms ) {
            old_to_new[(size_t)t] = next++;
            term_layer[(size_t)t] = g;
        }
    // Dropped terms (pass-1 collapse) map onto their layer's kept term.
    for ( int i = 0; i < n_terms; i++ )
        if ( old_to_new[(size_t)i] < 0 ) old_to_new[(size_t)i] = old_to_new[(size_t)rep[(size_t)i]];

    // Rebuild the spatial vectors, keeping one entry per layer term.
    std::vector<int> kept;
    for ( const auto& L : layers )
        for ( int t : L.terms ) kept.push_back( t );

    std::vector<PHOENIX::Type::real> n_amp, n_wx, n_wy, n_x, n_y, n_exp, n_k0x, n_k0y;
    std::vector<int> n_m, n_gid;
    std::vector<std::string> n_stype, n_sbeh, n_lpath;
    std::vector<AdsMode> n_ads_mode;
    std::vector<PHOENIX::Type::real> n_ads_value;
    std::vector<Move> n_move_kind;
    std::vector<PHOENIX::Type::real> n_move_p1, n_move_p2, n_move_p3, n_move_p4;
    std::vector<std::vector<PHOENIX::Type::real>> n_move_points;
    std::vector<std::string> n_move_custom_path;
    for ( int t : kept ) {
        n_amp.push_back( amp[t] );
        n_wx.push_back( width_x[t] );
        n_wy.push_back( width_y[t] );
        n_x.push_back( x[t] );
        n_y.push_back( y[t] );
        n_exp.push_back( exponent[t] );
        n_k0x.push_back( k0_x[t] );
        n_k0y.push_back( k0_y[t] );
        n_m.push_back( m[t] );
        n_stype.push_back( s_type[t] );
        n_sbeh.push_back( s_behavior[t] );
        n_lpath.push_back( load_path[t] );
        n_ads_mode.push_back( ads_mode[t] );
        n_ads_value.push_back( ads_value[t] );
        n_move_kind.push_back( move_kind[t] );
        n_move_p1.push_back( move_p1[t] );
        n_move_p2.push_back( move_p2[t] );
        n_move_p3.push_back( move_p3[t] );
        n_move_p4.push_back( move_p4[t] );
        n_move_points.push_back( t < (int)move_points.size() ? move_points[t] : std::vector<PHOENIX::Type::real>{} );
        n_move_custom_path.push_back( t < (int)move_custom_path.size() ? move_custom_path[t] : std::string() );
        n_gid.push_back( term_layer[(size_t)t] );
    }
    amp.swap( n_amp );
    width_x.swap( n_wx );
    width_y.swap( n_wy );
    x.swap( n_x );
    y.swap( n_y );
    exponent.swap( n_exp );
    k0_x.swap( n_k0x );
    k0_y.swap( n_k0y );
    m.swap( n_m );
    s_type.swap( n_stype );
    s_behavior.swap( n_sbeh );
    load_path.swap( n_lpath );
    ads_mode.swap( n_ads_mode );
    ads_value.swap( n_ads_value );
    move_kind.swap( n_move_kind );
    move_p1.swap( n_move_p1 );
    move_p2.swap( n_move_p2 );
    move_p3.swap( n_move_p3 );
    move_p4.swap( n_move_p4 );
    move_points.swap( n_move_points );
    move_custom_path.swap( n_move_custom_path );
    group_identifier.swap( n_gid );
    // `type` and `behavior` bitmasks follow the same keep order.
    {
        std::vector<EnvType> nt;
        std::vector<Behavior> nb;
        for ( int t : kept ) {
            nt.push_back( type[t] );
            nb.push_back( behavior[t] );
        }
        type.swap( nt );
        behavior.swap( nb );
    }
    cache.clear();

    // Temporal arrays keep every component; only the layer map changes.
    temporal_layer.assign( temporal.size(), 0 );
    for ( int j = 0; j < (int)temporal.size(); j++ ) {
        int t = ( j < (int)temporal_term.size() ) ? temporal_term[(size_t)j] : 0;
        if ( t < 0 || t >= n_terms ) t = n_terms - 1;
        const int new_term = old_to_new[(size_t)t];
        temporal_term[(size_t)j] = new_term;
        temporal_layer[(size_t)j] = term_layer[(size_t)new_term];
    }

    layer_count_ = (int)layers.size();
    temporal_envelope.assign( (std::size_t)layer_count_, PHOENIX::Type::complex( 1.0, 0.0 ) );

    // Transparency log: what collapsed into what and how many buffers were used.
    if ( log ) {
        const std::size_t n_before = (std::size_t)n_terms;
        PHOENIX::print::info( "Envelope " + label + ": " + std::to_string( n_before ) + " term(s) -> "
                              + std::to_string( layer_count_ ) + " spatial buffer(s)" );
        for ( int g = 0; g < (int)layers.size(); g++ ) {
            const Layer& L = layers[(size_t)g];
            std::string temps;
            for ( int j : L.temporals ) temps += ( temps.empty() ? "" : "+" ) + s_temp[(size_t)j];
            std::string origins;
            for ( std::size_t k = 0; k < L.origin.size(); k++ )
                origins += ( k == 0 ? "" : "," ) + std::to_string( L.origin[k] );
            PHOENIX::print::info( "  buffer " + std::to_string( g ) + ": " + std::to_string( L.terms.size() )
                                  + " spatial profile(s), " + std::to_string( L.temporals.size() ) + " temporal component(s) ["
                                  + ( temps.empty() ? std::string( "none" ) : temps ) + "]" );
            if ( L.origin.size() > L.terms.size() || L.terms.size() > 1 )
                PHOENIX::print::info( "    <- terms {" + origins + "} collapsed into this buffer" );
        }
    }

    // Motion dominates the compute type. Normalise here as well: this is the one
    // point every rebuild passes through (CLI parse, runstring/snapshot rebuild,
    // GUI preview/apply), including `rebuildEnvelope()` which does not go
    // through SystemParameters::validateInputs(). Idempotent, so the validate
    // choke point never re-warns.
    normalizeComputeMode( name, log );
}

PHOENIX::Envelope PHOENIX::Envelope::fromCommandlineArguments( int argc, char** argv, const std::string& key, const bool time ) {
    return fromCommandlineArguments( argc, argv, std::vector<std::string>{ key }, time );
}

const PHOENIX::Units::UnitSystem* PHOENIX::Envelope::s_units_ = nullptr;

void PHOENIX::Envelope::setUnitSystem( const PHOENIX::Units::UnitSystem* units ) { s_units_ = units; }

PHOENIX::Type::real PHOENIX::Envelope::readQuantity( char** argv, int argc, const std::string& name,
                                                     int& index, const char* unitExpr ) {
    const std::string text = PHOENIX::CLIO::getNextStringInput( argv, argc, name, index );
    if ( !s_units_ ) return (PHOENIX::Type::real)std::strtod( text.c_str(), nullptr );
    std::string     err;
    auto            expected = s_units_->parse( unitExpr, err );
    if ( !expected ) return (PHOENIX::Type::real)std::strtod( text.c_str(), nullptr );
    double                 out = 0.0;
    PHOENIX::Units::Conversion conv;
    if ( !PHOENIX::Units::parseQuantity( *s_units_, text, *expected, out, err, &conv ) ) {
        PHOENIX::print::error( "Envelope " + name + ": " + err );
        return (PHOENIX::Type::real)std::strtod( text.c_str(), nullptr );
    }
    if ( conv.applied )
        PHOENIX::print::info( "Unit conversion: " + name + " = " + conv.input + "  ->  "
                                  + PHOENIX::Units::formatNumber( out ) + " " + expected->toString(),
                              PHOENIX::print::Style::Secondary );
    return (PHOENIX::Type::real)out;
}

PHOENIX::Envelope PHOENIX::Envelope::fromCommandlineArguments( int argc, char** argv, const std::vector<std::string>& all_keys, const bool time ) {
    int index = 0;
    PHOENIX::Envelope ret;
    const auto& key = all_keys.front();

    // One temporal component. `iexp` is the default when the user gives only
    // t0/sigma/freq; the positional form still names the kind explicitly.
    struct TemporalSpec {
        std::string type = "iexp";
        PHOENIX::Type::real t0 = 0, sigma = 0, freq = 0;
        std::string load_path;
    };

    // Parse one `time ...` clause. index points just after the `time` token.
    // Accepted forms:
    //   time <kind> <t0> <sigma> <freq>          (legacy positional)
    //   time <kind> t0 <t> sigma <t> freq <f>    (mixed)
    //   time t0 <t> sigma <t> freq <f>           (default kind iexp)
    //   time type <kind> t0 <t> sigma <t> freq <f>
    //   time load <file>
    auto parse_temporal_clause = [&]( TemporalSpec& ts ) {
        auto peek = [&]() -> std::string {
            return ( index < argc && argv[index] ) ? std::string( argv[index] ) : std::string();
        };
        auto next = [&]() -> std::string {
            return PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_time", index );
        };

        const std::string first = peek();
        if ( first == "load" ) {
            ++index;
            ts.load_path = next();
            return;
        }

        // Optional leading kind. Keywords (t0/sigma/freq/type) are never kinds.
        if ( !first.empty() && first[0] != '-' && TemporalFromString.count( first ) ) {
            ts.type = first;
            ++index;
        }

        bool saw_keyword = false;
        while ( index < argc && argv[index] && argv[index][0] != '-' ) {
            const std::string kw = argv[index];
            if ( kw == "t0" ) {
                ++index;
                ts.t0 = readQuantity( argv, argc, key + "_t0", index, "ps" );
                saw_keyword = true;
            } else if ( kw == "sigma" ) {
                ++index;
                ts.sigma = readQuantity( argv, argc, key + "_sigma", index, "ps" );
                saw_keyword = true;
            } else if ( kw == "freq" ) {
                ++index;
                ts.freq = readQuantity( argv, argc, key + "_freq", index, "1/ps" );
                saw_keyword = true;
            } else if ( kw == "type" ) {
                ++index;
                ts.type = next();
                saw_keyword = true;
            } else {
                break;
            }
        }

        // No keyword form: read the positional triplet t0 sigma freq. This is
        // also what `time` with a leading numeric token (default kind) does.
        if ( !saw_keyword && index < argc && argv[index] && argv[index][0] != '-' ) {
            ts.t0 = readQuantity( argv, argc, key + "_t0", index, "ps" );
            ts.sigma = readQuantity( argv, argc, key + "_sigma", index, "ps" );
            ts.freq = readQuantity( argv, argc, key + "_freq", index, "1/ps" );
        }

        if ( !TemporalFromString.count( ts.type ) && ts.type != "constant" )
            throw std::runtime_error( "Envelope " + key + ": unknown temporal kind '" + ts.type
                                      + "' (expected iexp, cos, gauss or constant)." );
        if ( ts.type != "constant" && ts.sigma <= 0 )
            throw std::runtime_error( "Envelope " + key + ": time " + ts.type
                                      + " needs `sigma <width>` > 0 (or use `time constant`)." );
    };

    while ( ( index = PHOENIX::CLIO::findInArgv( all_keys, argc, argv, index, "--" ) ) != -1 ) {
        PHOENIX::print::debug( "Parsing envelope '" + key + "'", PHOENIX::print::Style::Secondary );
        // If first argument is "load", save the next argument as the path to the file to load!
        if ( PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_load", ++index ) == "load" ) {
            auto path = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_path", index );
            PHOENIX::print::debug( "Queuing envelope '" + key + "' to be loaded from file: '" + path + "'", PHOENIX::print::Style::Secondary );
            PHOENIX::Type::real amp = PHOENIX::CLIO::getNextInput( argv, argc, key + "_amp", index );
            auto sbehavior = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_behaviour", index );
            // `pol` is gone. Address the component with its slot name.
            if ( index < argc && argv[index] ) {
                const std::string tok = argv[index];
                if ( tok == "plus" || tok == "minus" || tok == "both" || tok == "pol" ) {
                    throw std::runtime_error( "Envelope " + key + ": the 'pol' keyword was removed. "
                                              "The slot name selects the component (e.g. initial_state_plus)." );
                }
            }
            ret.addSpacial( path, amp, sbehavior );
        } else {
            index--;
            PHOENIX::Type::real amp = PHOENIX::CLIO::getNextInput( argv, argc, key + "_amp", index );
            auto sbehavior = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_behaviour", index );

            // Peek at next token to detect named-parameter syntax
            auto syntax_peek = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_syntax_peek", index );
            const bool named_mode = ( syntax_peek == "width" || syntax_peek == "pos" || syntax_peek == "pol" ||
                                      syntax_peek == "exponent" || syntax_peek == "charge" || syntax_peek == "type" ||
                                      syntax_peek == "momenta" || syntax_peek == "time" || syntax_peek == "ads" ||
                                      syntax_peek == "move" || syntax_peek == "compute" || syntax_peek == "cache_after" );

            PHOENIX::Type::real width_x, width_y, pos_x, pos_y, exponent, k0_x_val, k0_y_val;
            std::string sm, stype;
            AdsMode leg_ads_mode = AdsMode::None;
            PHOENIX::Type::real leg_ads_value = 0.0;

            if ( named_mode ) {
                width_x = 0; width_y = 0;
                pos_x = 0; pos_y = 0;
                exponent = 1.0;
                sm = "none";
                stype = "gauss";
                k0_x_val = 0.0; k0_y_val = 0.0;

                // A spatial `add` may be followed by zero or more `time` clauses;
                // all attach to this term/layer.
                std::vector<TemporalSpec> temporals;
                AdsMode t_ads_mode = AdsMode::None;
                PHOENIX::Type::real t_ads_value = 0.0;
                Move pending_move = Move::None;
                PHOENIX::Type::real pending_move_p[4] = { 0.0, 0.0, 0.0, 0.0 };
                std::vector<PHOENIX::Type::real> pending_move_points;
                std::string pending_move_path;

                auto process_keyword = [&]( const std::string& kw ) -> bool {
                    if ( kw == "width" ) {
                        width_x = readQuantity( argv, argc, key + "_width_x", index, "mum" );
                        width_y = readQuantity( argv, argc, key + "_width_y", index, "mum" );
                    } else if ( kw == "pos" ) {
                        pos_x = readQuantity( argv, argc, key + "_X", index, "mum" );
                        pos_y = readQuantity( argv, argc, key + "_Y", index, "mum" );
                    } else if ( kw == "pol" ) {
                        throw std::runtime_error( "Envelope " + key + ": the 'pol' keyword was removed. "
                                                  "The slot name selects the component (e.g. initial_state_plus)." );
                    } else if ( kw == "exponent" ) {
                        exponent = PHOENIX::CLIO::getNextInput( argv, argc, key + "_exponent", index );
                    } else if ( kw == "charge" ) {
                        sm = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_m", index );
                    } else if ( kw == "type" ) {
                        stype = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_type", index );
                    } else if ( kw == "momenta" ) {
                        k0_x_val = readQuantity( argv, argc, key + "_k0_x", index, "1/mum" );
                        k0_y_val = readQuantity( argv, argc, key + "_k0_y", index, "1/mum" );
                    } else if ( kw == "time" ) {
                        TemporalSpec ts;
                        parse_temporal_clause( ts );
                        if ( !ts.load_path.empty() )
                            PHOENIX::print::debug( "Queuing temporal envelope '" + key + "' to be loaded from file: '" + ts.load_path + "'", PHOENIX::print::Style::Secondary );
                        temporals.push_back( std::move( ts ) );
                    } else if ( kw == "ads" ) {
                        auto ads_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_ads", index );
                        if ( ads_str.size() >= 2 && ads_str.substr( ads_str.size() - 2 ) == "ps" )
                            ads_str.erase( ads_str.size() - 2 );
                        if ( AdsModeFromString.count( ads_str ) ) {
                            t_ads_mode = AdsModeFromString.at( ads_str );
                        } else {
                            t_ads_mode = AdsMode::Value;
                            t_ads_value = std::stod( ads_str );
                        }
                    } else if ( kw == "move" ) {
                        const std::string kind_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_move_kind", index );
                        auto move_it = MoveFromString.find( kind_str );
                        if ( move_it == MoveFromString.end() ) {
                            PHOENIX::print::error( "Envelope " + key + ": unknown move kind '" + kind_str +
                                                   "' (none|linear|orbit|oscillate|rotate)" );
                        } else {
                            pending_move = move_it->second;
                            // Per-kind parameter units, by position.
                            const char* units[4] = { "", "", "", "" };
                            switch ( pending_move ) {
                                case Move::Linear:    units[0] = "mum/ps"; units[1] = "mum/ps"; break;
                                case Move::Orbit:     units[0] = "mum";    units[1] = "1/ps";   break;
                                case Move::Oscillate: units[0] = "mum";    units[1] = "mum";    units[2] = "1/ps"; break;
                                case Move::Rotate:    units[0] = "1/ps";   break;
                                case Move::None:      break;
                            }
                            const int arity = envelopeMoveArity( pending_move );
                            for ( int a = 0; a < arity; ++a )
                                pending_move_p[a] = readQuantity( argv, argc, key + "_move_p" + std::to_string( a ), index, units[a] );
                            if ( pending_move == Move::Custom ) {
                                const std::string spec = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_move_custom", index );
                                if ( spec == "load" ) {
                                    pending_move_path = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_move_custom_path", index );
                                } else {
                                    pending_move_points = parseMovePoints( spec );
                                    if ( pending_move_points.empty() || pending_move_points.size() % 3 != 0 )
                                        PHOENIX::print::error( "Envelope " + key
                                            + ": custom move needs a comma-separated list of t,x,y triples" );
                                }
                            }
                        }
                    } else if ( kw == "compute" ) {
                        const std::string mode_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_compute", index );
                        auto mode_it = ComputeModeFromString.find( mode_str );
                        if ( mode_it == ComputeModeFromString.end() )
                            PHOENIX::print::error( "Envelope " + key + ": unknown compute mode '" + mode_str +
                                                   "' (auto|cached|device)" );
                        else
                            ret.compute_mode = mode_it->second;
                    } else if ( kw == "cache_after" ) {
                        const std::string n = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_cache_after", index );
                        ret.cache_after_steps = std::max( 0, std::atoi( n.c_str() ) );
                    } else {
                        return false; // Unknown token; end of named params
                    }
                    return true;
                };

                process_keyword( syntax_peek );
                while ( true ) {
                    auto kw = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_kw", index );
                    if ( !process_keyword( kw ) ) {
                        index--; // Put back the non-keyword token
                        break;
                    }
                }

                ret.addSpacial( amp, width_x, width_y, pos_x, pos_y, exponent, stype, sbehavior, sm, k0_x_val, k0_y_val, t_ads_mode, t_ads_value );
                if ( pending_move != Move::None ) {
                    ret.addMove( pending_move, pending_move_p[0], pending_move_p[1], pending_move_p[2], pending_move_p[3],
                                 std::move( pending_move_points ), pending_move_path );
                    pending_move_points.clear();
                    pending_move_path.clear();
                }
                PHOENIX::print::debug( "Added spatial component to envelope '" + key + "'", PHOENIX::print::Style::Secondary );

                if ( temporals.empty() ) {
                    ret.addTemporal( 0, 0, 0, "constant" );
                } else {
                    for ( const TemporalSpec& ts : temporals ) {
                        if ( !ts.load_path.empty() ) {
                            ret.addTemporal( ts.load_path );
                        } else {
                            ret.addTemporal( ts.t0, ts.sigma, ts.freq, ts.type );
                            PHOENIX::print::debug( "Added temporal component '" + ts.type + "' to envelope '" + key + "'", PHOENIX::print::Style::Secondary );
                        }
                    }
                }
                continue; // Temporal already handled; skip the outer temporal block

            } else {
                // Positional mode; put back the peeked token and parse in order
                index--;
                width_x = readQuantity( argv, argc, key + "_width_x", index, "mum" );
                width_y = readQuantity( argv, argc, key + "_width_y", index, "mum" );
                pos_x = readQuantity( argv, argc, key + "_X", index, "mum" );
                pos_y = readQuantity( argv, argc, key + "_Y", index, "mum" );
                // The legacy positional grammar used to carry a `pol` token here.
                // Reject it explicitly instead of silently reading it as the
                // exponent (which would produce a nonsensical envelope).
                if ( index < argc && argv[index] ) {
                    const std::string tok = argv[index];
                    if ( tok == "plus" || tok == "minus" || tok == "both" )
                        throw std::runtime_error( "Envelope " + key + ": the 'pol' keyword was removed from the "
                                                  "positional grammar. Use the slot name to select the component." );
                }
                exponent = PHOENIX::CLIO::getNextInput( argv, argc, key + "_exponent", index );
                sm = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_m", index );
                stype = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_type", index );

                k0_x_val = 0.0; k0_y_val = 0.0;
                auto momenta_peek = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_momenta_peek", index );
                if ( momenta_peek == "momenta" ) {
                    k0_x_val = readQuantity( argv, argc, key + "_k0_x", index, "1/mum" );
                    k0_y_val = readQuantity( argv, argc, key + "_k0_y", index, "1/mum" );
                } else {
                    index--;
                }
                auto ads_peek = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_ads_peek", index );
                if ( ads_peek == "ads" ) {
                    auto ads_str = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_ads", index );
                    if ( ads_str.size() >= 2 && ads_str.substr( ads_str.size() - 2 ) == "ps" )
                        ads_str.erase( ads_str.size() - 2 );
                    if ( AdsModeFromString.count( ads_str ) ) {
                        leg_ads_mode = AdsModeFromString.at( ads_str );
                    } else {
                        leg_ads_mode = AdsMode::Value;
                        leg_ads_value = std::stod( ads_str );
                    }
                } else {
                    index--;
                }
            }

            ret.addSpacial( amp, width_x, width_y, pos_x, pos_y, exponent, stype, sbehavior, sm, k0_x_val, k0_y_val, leg_ads_mode, leg_ads_value );
        }

        PHOENIX::print::debug( "Added spatial component to envelope '" + key + "'", PHOENIX::print::Style::Secondary );

        // If the next argument is "time", read one or more temporal components
        // (several `time` clauses attach to the same `add`).
        bool temporal_seen = false;
        while ( true ) {
            auto next = PHOENIX::CLIO::getNextStringInput( argv, argc, key + "_next", index );
            if ( not time or next != "time" ) {
                index--;
                break;
            }
            temporal_seen = true;
            TemporalSpec ts;
            parse_temporal_clause( ts );
            if ( !ts.load_path.empty() ) {
                PHOENIX::print::debug( "Queuing temporal envelope '" + key + "' to be loaded from file: '" + ts.load_path + "'", PHOENIX::print::Style::Secondary );
                ret.addTemporal( ts.load_path );
            } else {
                ret.addTemporal( ts.t0, ts.sigma, ts.freq, ts.type );
                PHOENIX::print::debug( "Added temporal component '" + ts.type + "' to envelope '" + key + "'", PHOENIX::print::Style::Secondary );
            }
        }
        if ( !temporal_seen )
            ret.addTemporal( 0, 0, 0, "constant" );
    }

    // Compute the minimal buffer set and log the collapses.
    ret.finalizeLayers( key );

    return ret;
}

// Host-side startup helper: compute as complex, copy out the real part.
void PHOENIX::Envelope::calculate( PHOENIX::Type::real* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask, bool clear, PHOENIX::Type::real t ) {
    std::unique_ptr<PHOENIX::Type::complex[]> tmp_buffer = std::make_unique<PHOENIX::Type::complex[]>( dim.N_c * dim.N_r );
    calculate( tmp_buffer.get(), group, dim, default_value_if_no_mask, clear, t );
#pragma omp parallel for
    for ( int i = 0; i < dim.N_c * dim.N_r; i++ ) {
        buffer[i] = Math::real( tmp_buffer[i] );
    }
}

void PHOENIX::Envelope::calculate( PHOENIX::Type::complex* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask, bool clear, PHOENIX::Type::real t ) {
    // The first term written into a ZEROED buffer seeds the accumulator with a
    // copy of its own contribution instead of combining with zero, so
    // multiply/adaptive/complex have a defined left operand. For a per-layer
    // call (group >= 0) that is the layer's first term; for an AllGroups call it
    // is the slot's first term — later layers then combine against what the
    // earlier layers accumulated and must NOT re-seed. Precomputed outside the
    // pixel loop; term order and polarization do not vary per pixel.
    std::vector<char> seeds_buffer( amp.size(), 0 );
    for ( int c = 0; c < (int)amp.size(); c++ ) {
        if ( group >= 0 && ( c >= (int)group_identifier.size() || group_identifier[c] != group ) )
            continue;
        seeds_buffer[(std::size_t)c] = 1;
        break;
    }
#pragma omp parallel for schedule( static )
    for ( int row = 0; row < dim.N_r; row++ ) {
        for ( int col = 0; col < dim.N_c; col++ ) {
            int i = row * dim.N_c + col;
            if ( clear )
                buffer[i] = PHOENIX::Type::complex( 0.0, 0.0 );
            bool has_been_set = false;
            for ( int c = 0; c < (int)amp.size(); c++ ) {
                if ( group >= 0 and group_identifier[c] != group )
                    continue;

                auto cx = -dim.L_x / 2.0 + dim.dx * col;
                auto cy = -dim.L_y / 2.0 + dim.dy * row;
                // If type contains "local", use local coordinates instead
                if ( type[c] & PHOENIX::Envelope::EnvType::Local ) {
                    cx = -1.0 + 2.0 * col / ( dim.N_c - 1 );
                    cy = -1.0 + 2.0 * row / ( dim.N_r - 1 );
                }
                has_been_set = true;

                // Movement: offset the centre and (for `rotate`) rotate the
                // relative field. Static terms reduce to rx = cx - x, ry = cy - y.
                const Move mk = c < (int)move_kind.size() ? move_kind[c] : Move::None;
                PHOENIX::Type::real mox = 0.0, moy = 0.0, mang = 0.0;
                if ( mk == Move::Custom ) {
                    if ( c < (int)move_points.size() ) evaluateCustomMove( move_points[c], t, mox, moy );
                } else {
                    const EnvelopeMoveState mv = evaluateEnvelopeMove(
                        mk,
                        c < (int)move_p1.size() ? move_p1[c] : 0.0,
                        c < (int)move_p2.size() ? move_p2[c] : 0.0,
                        c < (int)move_p3.size() ? move_p3[c] : 0.0,
                        c < (int)move_p4.size() ? move_p4[c] : 0.0, t );
                    mox = mv.offset_x;
                    moy = mv.offset_y;
                    mang = mv.angle;
                }
                PHOENIX::Type::real rx = cx - x[c] - mox;
                PHOENIX::Type::real ry = cy - y[c] - moy;
                if ( mang != 0.0 ) {
                    const PHOENIX::Type::real ca = std::cos( mang );
                    const PHOENIX::Type::real sa = std::sin( mang );
                    const PHOENIX::Type::real nx = rx * ca - ry * sa;
                    const PHOENIX::Type::real ny = rx * sa + ry * ca;
                    rx = nx;
                    ry = ny;
                }

                PHOENIX::Type::complex amplitude( amp[c], 0.0 );
                PHOENIX::Type::real    base_shape = 1.0; // the radial profile before charge/momentum
                PHOENIX::Type::complex charge( 1.0, 0 );

                // If the matrix was loaded, use cached value
                if ( cache[c] != nullptr ) {
                    amplitude = cache[c][i] * amp[c];
                } else {
                    const PHOENIX::Type::real r2 = ( rx / width_x[c] ) * ( rx / width_x[c] )
                                                 + ( ry / width_y[c] ) * ( ry / width_y[c] );
                    const PHOENIX::Type::real r = std::sqrt( r2 );
                    const PHOENIX::Type::real p = exponent[c];
                    const auto                T = type[c];

                    if ( T & PHOENIX::Envelope::EnvType::Sech ) {
                        base_shape = std::pow( 1.0 / std::cosh( r ), p );
                    } else if ( T & PHOENIX::Envelope::EnvType::Lorentz ) {
                        base_shape = std::pow( 1.0 / ( 1.0 + r2 ), p );
                    } else if ( T & PHOENIX::Envelope::EnvType::Disk ) {
                        base_shape = ( r <= 1.0 ) ? 1.0 : 0.0;
                    } else if ( T & PHOENIX::Envelope::EnvType::Parabola ) {
                        base_shape = std::pow( std::max( PHOENIX::Type::real( 0.0 ), 1.0 - r2 ), p );
                    } else if ( T & PHOENIX::Envelope::EnvType::Sinc ) {
                        const PHOENIX::Type::real s = ( r < 1e-12 ) ? 1.0 : std::sin( 3.1415 * r ) / ( 3.1415 * r );
                        base_shape = std::pow( std::abs( s ), p );
                    } else if ( T & PHOENIX::Envelope::EnvType::Exp ) {
                        base_shape = std::pow( std::exp( -r ), p );
                    } else if ( T & PHOENIX::Envelope::EnvType::Lattice ) {
                        base_shape = std::cos( 2.0 * 3.1415 * rx / width_x[c] )
                                   * std::cos( 2.0 * 3.1415 * ry / width_y[c] );
                    } else if ( T & PHOENIX::Envelope::EnvType::Cross ) {
                        base_shape = std::pow( std::exp( -( std::abs( rx / width_x[c] ) + std::abs( ry / width_y[c] ) ) ), p );
                    } else {
                        const PHOENIX::Type::real exp_factor = 0.5 * r2;
                        if ( T & PHOENIX::Envelope::EnvType::OuterExponent )
                            base_shape = std::pow( std::exp( -exp_factor ), p );
                        else
                            base_shape = std::exp( -std::pow( exp_factor, p ) );
                    }
                    // `ring` multiplies by r^2. On the default Gaussian this
                    // keeps the historical r^2/2 factor exactly.
                    if ( T & PHOENIX::Envelope::EnvType::Ring )
                        base_shape *= ( T & PHOENIX::Envelope::EnvType::Gauss ) ? 0.5 * r2 : r2;

                    // Charge is e^(i*m*phi) where phi is the angle or r = [x,y]
                    charge = Math::exp( PHOENIX::Type::complex( 0.0, m[c] * std::atan2( rx, ry ) ) );

                    // Peak amplitude is the default. `normalize` opts into the
                    // historical area-style division by sqrt(2*pi*wx*wy).
                    if ( T & PHOENIX::Envelope::EnvType::Normalize )
                        amplitude = amplitude / Math::sqrt<PHOENIX::Type::real>( 2 * 3.1415 * width_x[c] * width_y[c] );
                }

                // Momentum phase: exp(i*(k0_x*(x-x0) + k0_y*(y-y0)))
                PHOENIX::Type::complex momentum_phase = Math::exp( PHOENIX::Type::complex( 0.0, k0_x[c] * rx + k0_y[c] * ry ) );

                // If the behaviour is adaptive, the amplitude is set to the
                // current value of the buffer instead. The term that seeds a
                // zeroed buffer has no left operand yet, so it seeds (below)
                // rather than scaling by the empty buffer.
                const bool seeds_layer = seeds_buffer[(std::size_t)c] != 0;
                if ( ( behavior[c] & PHOENIX::Envelope::Behavior::Adaptive ) && !( seeds_layer && clear ) )
                    amplitude = amp[c] * buffer[i];
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Complex )
                    amplitude = PHOENIX::Type::complex( 0.0, Math::real( amplitude ) );

                PHOENIX::Type::complex contribution = amplitude * base_shape * charge * momentum_phase;

                // An operator chain folds each term's temporal factor into the
                // term itself, so `replace` really replaces with `B(t)` and
                // `multiply` really multiplies by `B(t)`.
                if ( chain_ ) {
                    PHOENIX::Type::complex temporal_factor( 1.0, 0.0 );
                    for ( int j = 0; j < (int)temporal.size(); j++ ) {
                        const int attached = ( j < (int)temporal_term.size() ) ? temporal_term[(std::size_t)j] : 0;
                        if ( attached == c )
                            temporal_factor *= temporalComponentValue( j, t );
                    }
                    contribution *= temporal_factor;
                }

                // Value modifiers act on the whole term (phase included).
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Conjugate )
                    contribution = Math::conjugate( contribution );
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Real )
                    contribution = PHOENIX::Type::complex( Math::real( contribution ), 0.0 );
                if ( behavior[c] & PHOENIX::Envelope::Behavior::Imag )
                    contribution = PHOENIX::Type::complex( 0.0, Math::imag( contribution ) );

                // First term of the layer: a copy of its contribution, never a
                // combination with the zero-initialised buffer. On a stacking
                // (clear == false) pass the previous slot's value IS the left
                // operand, so the term combines normally below instead.
                // Combine operators have a documented precedence (see Behavior).
                if ( seeds_layer && clear )
                    buffer[i] = contribution;
                else if ( behavior[c] & PHOENIX::Envelope::Behavior::Replace )
                    buffer[i] = contribution;
                else if ( behavior[c] & PHOENIX::Envelope::Behavior::Divide ) {
                    if ( Math::abs2( contribution ) > 1e-30 )
                        buffer[i] = buffer[i] / contribution;
                } else if ( behavior[c] & PHOENIX::Envelope::Behavior::Multiply )
                    buffer[i] = buffer[i] * contribution;
                else if ( behavior[c] & PHOENIX::Envelope::Behavior::Subtract )
                    buffer[i] = buffer[i] - contribution;
                else if ( behavior[c] & PHOENIX::Envelope::Behavior::Add )
                    buffer[i] = buffer[i] + contribution;
                else if ( behavior[c] & PHOENIX::Envelope::Behavior::Max ) {
                    if ( Math::abs2( contribution ) > Math::abs2( buffer[i] ) )
                        buffer[i] = contribution;
                } else if ( behavior[c] & PHOENIX::Envelope::Behavior::Min ) {
                    if ( Math::abs2( contribution ) < Math::abs2( buffer[i] ) )
                        buffer[i] = contribution;
                } else if ( behavior[c] & PHOENIX::Envelope::Behavior::Average )
                    buffer[i] = ( buffer[i] + contribution ) * PHOENIX::Type::complex( 0.5, 0.0 );
                else
                    buffer[i] = buffer[i] + contribution;
            }
            // If no mask has been applied, set the value to the default value.
            // This ensures the mask is always initialized. On an accumulating
            // (stacking) pass the previous slot's contribution is kept instead.
            if ( not has_been_set && clear )
                buffer[i] = PHOENIX::Type::complex( default_value_if_no_mask, 0 );
        }
    }
    cache.clear();
}

std::string PHOENIX::Envelope::toString() const {
    auto os = std::ostringstream();
    auto gs = groupSize();
    std::string b = "";
    if ( gs > 1 ) {
        os << " Spatial Buffers (layers): " << gs << std::endl;
        b = "  ";
    }
    for ( int g = 0; g < gs; g++ ) {
        if ( gs > 1 ) {
            os << "  Buffer " << g << " - contains " << sizeOfGroup( g );
            os << ( sizeOfGroup( g ) == 1 ? " Spatial Envelope." : " Spatial Envelopes." ) << std::endl;
        }
        // List every temporal component summed into this layer.
        for ( int j = 0; j < (int)temporal.size(); j++ ) {
            if ( ( j < (int)temporal_layer.size() ? temporal_layer[(size_t)j] : 0 ) != g )
                continue;
            if ( temporal[j] & PHOENIX::Envelope::Temporal::Constant )
                os << b << "  Constant Temporal Envelope" << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::Loaded )
                os << b << "  Loaded Temporal Envelope from '" << load_path_temporal[j] << "'" << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::IExp )
                os << b << "  Temporal Envelope: IExp with t0 = " << t0[j] << ", sigma = " << sigma[j] << ", freq = " << freq[j] << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::Cos )
                os << b << "  Temporal Envelope: Cos with t0 = " << t0[j] << ", sigma = " << sigma[j] << ", freq = " << freq[j] << std::endl;
            else if ( temporal[j] & PHOENIX::Envelope::Temporal::Gauss )
                os << b << "  Temporal Envelope: Gauss with t0 = " << t0[j] << ", sigma = " << sigma[j] << ", power = " << freq[j] << std::endl;
        }
        for ( int i = 0; i < size(); i++ ) {
            if ( group_identifier[i] != g )
                continue;
            const std::string unit = type[i] & PHOENIX::Envelope::EnvType::Local ? "%" : "mum";
            if ( load_path[i] == "" ) {
                os << b << "  Spatial Envelope " << i << ":" << std::endl
                   << "    " << b << "Generated from Parameters:" << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Amplitude: ", std::to_string( amp[i] ), "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Width X: ", std::to_string( width_x[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Width Y: ", std::to_string( width_y[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "At X: ", std::to_string( x[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "At Y: ", std::to_string( y[i] ), unit, 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Momentum k0_x: ", std::to_string( k0_x[i] ), "1/mum", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Momentum k0_y: ", std::to_string( k0_y[i] ), "1/mum", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Gauss Exponent: ", std::to_string( exponent[i] ), "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Type: ", s_type[i], "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl
                   << "    " << b << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Behavior: ", s_behavior[i], "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl;
                if ( i < (int)move_kind.size() && move_kind[i] != Move::None ) {
                    static const char* kMoveNames[] = { "none", "linear", "orbit", "oscillate", "rotate", "custom" };
                    os << b << "    " << EscapeSequence::GRAY
                       << PHOENIX::print::unifyLength( "Move: ", kMoveNames[(int)move_kind[i]], "", 25, 25, 25, " " )
                       << EscapeSequence::RESET << std::endl;
                }
                if ( resolvedComputeMode() == ComputeMode::Device )
                    os << b << "    " << EscapeSequence::GRAY << PHOENIX::print::unifyLength( "Compute: ", "device (inline)", "", 25, 25, 25, " " ) << EscapeSequence::RESET << std::endl;
            } else {
                os << b << "  Envelope " << i << ":" << std::endl << b << EscapeSequence::GRAY << "     Loaded from: " << load_path[i] << EscapeSequence::RESET << std::endl << b << EscapeSequence::GRAY << "     Scaling Amp: " << amp[i] << EscapeSequence::RESET << std::endl << b << EscapeSequence::GRAY << "     Behavior: " << s_behavior[i] << EscapeSequence::RESET << std::endl;
            }
        }
    }
    return os.str();
}

PHOENIX::Type::complex PHOENIX::Envelope::temporalComponentValue( int j, PHOENIX::Type::real t ) const {
    PHOENIX::Type::complex value( 1.0, 0.0 ); // constant default
    if ( j < 0 || j >= (int)temporal.size() ) return value;
    if ( temporal[j] & PHOENIX::Envelope::Temporal::Constant ) {
        value = PHOENIX::Type::complex( 1.0, 0.0 );
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::Loaded ) {
        // Interpolate between the cached points (indexed by temporal component).
        // prepareCache() guarantees at least the three `t real imag` columns.
        if ( j < (int)temporal_time_points.size() && temporal_time_points[(std::size_t)j].size() >= 3 ) {
            const auto& pts = temporal_time_points[(std::size_t)j];
            if ( !pts[0].empty() ) {
                if ( t > pts[0].back() ) {
                    value = PHOENIX::Type::complex( pts[1].back(), pts[2].back() );
                } else {
                    auto it = std::lower_bound( pts[0].begin(), pts[0].end(), t );
                    size_t index = std::min<size_t>( std::max<size_t>( 1, std::distance( pts[0].begin(), it ) ), pts[0].size() - 1 );
                    const auto t1 = pts[0][index - 1];
                    const auto t2 = pts[0][index];
                    const auto v1 = PHOENIX::Type::complex( pts[1][index - 1], pts[2][index - 1] );
                    const auto v2 = PHOENIX::Type::complex( pts[1][index], pts[2][index] );
                    value = v1 + ( v2 - v1 ) * ( t - t1 ) / ( t2 - t1 );
                }
            }
        }
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::IExp ) {
        value = gaussian_complex_oscillator( t, t0[j], sigma[j], freq[j] );
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::Cos ) {
        value = gaussian_oscillator( t, t0[j], sigma[j], freq[j] );
    } else if ( temporal[j] & PHOENIX::Envelope::Temporal::Gauss ) {
        value = gaussian_envelope( t, t0[j], sigma[j], freq[j] );
    }
    return value;
}

void PHOENIX::Envelope::updateTemporal( const PHOENIX::Type::real t ) {
    // A chain folds each temporal factor into its term inside calculate(), so
    // the kernel must see a unit weight for the single buffer.
    if ( chain_ ) {
        temporal_envelope.assign( (std::size_t)std::max( 1, layer_count_ ), PHOENIX::Type::complex( 1.0, 0.0 ) );
        return;
    }
    // One entry per layer. Each layer sums the temporal components assigned to
    // it; a constant component contributes 1.0.
    if ( (int)temporal_envelope.size() != layer_count_ )
        temporal_envelope.assign( (std::size_t)layer_count_, PHOENIX::Type::complex( 0.0, 0.0 ) );
    else
        for ( auto& v : temporal_envelope ) v = PHOENIX::Type::complex( 0.0, 0.0 );

    for ( int j = 0; j < (int)temporal.size(); j++ ) {
        const int g = ( j < (int)temporal_layer.size() ) ? temporal_layer[(std::size_t)j] : 0;
        if ( g < 0 || g >= layer_count_ )
            continue;
        temporal_envelope[(std::size_t)g] += temporalComponentValue( j, t );
    }
}

std::string PHOENIX::Envelope::toRunstring( const std::string& key, bool envelope_grammar ) const {
    if ( size() == 0 )
        return "";

    std::ostringstream ss;
    constexpr int prec = std::numeric_limits<PHOENIX::Type::real>::max_digits10;
    ss << std::setprecision( prec );

    // `--envelope <slot>` vs the internal `--<slot>` spelling.
    const std::string flag = envelope_grammar ? "--envelope " + key : "--" + key;
    // The slot-level `compute` keyword is emitted once, on the first parametric
    // term (a file-loaded term cannot carry it).
    bool compute_emitted = false;

    for ( int i = 0; i < size(); i++ ) {
        if ( load_path[i] != "" ) {
            // File-loaded spatial component (quote the path in the external
            // `--envelope` grammar, which is re-tokenized quote-aware).
            ss << flag << " load " << ( envelope_grammar ? PHOENIX::CLIO::quoteArg( load_path[i] ) : load_path[i] )
               << " " << amp[i] << " " << s_behavior[i];
        } else {
            // Parametric spatial component — named-parameter syntax
            ss << flag << " " << amp[i] << " " << s_behavior[i];
            ss << " width " << width_x[i] << " " << width_y[i];
            ss << " pos " << x[i] << " " << y[i];
            if ( exponent[i] != 1.0 )
                ss << " exponent " << exponent[i];
            if ( m[i] != 0 )
                ss << " charge " << m[i];
            ss << " type " << s_type[i];
            if ( k0_x[i] != 0.0 || k0_y[i] != 0.0 )
                ss << " momenta " << k0_x[i] << " " << k0_y[i];
            if ( i < (int)ads_mode.size() ) {
                if ( ads_mode[i] == AdsMode::Auto )
                    ss << " ads auto";
                else if ( ads_mode[i] == AdsMode::Value )
                    ss << " ads " << ads_value[i];
            }
            // Movement (per term). The kind name is the CLI keyword.
            if ( i < (int)move_kind.size() && move_kind[i] != Move::None ) {
                static const char* kMoveNames[] = { "none", "linear", "orbit", "oscillate", "rotate", "custom" };
                ss << " move " << kMoveNames[(int)move_kind[i]];
                if ( move_kind[i] == Move::Custom ) {
                    const bool from_file = i < (int)move_custom_path.size() && !move_custom_path[i].empty();
                    if ( from_file ) {
                        ss << " load " << ( envelope_grammar ? PHOENIX::CLIO::quoteArg( move_custom_path[i] ) : move_custom_path[i] );
                    } else if ( i < (int)move_points.size() ) {
                        // `t1,x1,y1,t2,x2,y2,...` as one quoted token.
                        std::ostringstream pts;
                        for ( std::size_t k = 0; k < move_points[i].size(); ++k ) {
                            if ( k ) pts << ",";
                            pts << move_points[i][k];
                        }
                        ss << " " << ( envelope_grammar ? PHOENIX::CLIO::quoteArg( pts.str() ) : pts.str() );
                    }
                } else {
                    const int arity = envelopeMoveArity( move_kind[i] );
                    const Type::real pv[4] = { move_p1[i], move_p2[i], move_p3[i], move_p4[i] };
                    for ( int a = 0; a < arity; ++a )
                        ss << " " << pv[a];
                }
            }
            // Slot-level compute keywords (once per slot, on the first parametric term).
            if ( !compute_emitted ) {
                if ( compute_mode != ComputeMode::Auto )
                    ss << " compute " << ( compute_mode == ComputeMode::Device ? "device" : "cached" );
                if ( cache_after_steps != 10 )
                    ss << " cache_after " << cache_after_steps;
                compute_emitted = true;
            }
        }

        // Every temporal component attached to this term (the per-layer `time`
        // list). Constants are emitted explicitly so a term carrying both a
        // constant and a shaped component round-trips.
        for ( int j = 0; j < (int)temporal.size(); j++ ) {
            if ( ( j < (int)temporal_term.size() ? temporal_term[(std::size_t)j] : 0 ) != i )
                continue;
            if ( temporal[j] & PHOENIX::Envelope::Temporal::Loaded )
                ss << " time load " << ( envelope_grammar ? PHOENIX::CLIO::quoteArg( load_path_temporal[j] ) : load_path_temporal[j] );
            else
                ss << " time " << s_temp[j] << " t0 " << t0[j] << " sigma " << sigma[j] << " freq " << freq[j];
        }

        ss << "\n";
    }
    return ss.str();
}