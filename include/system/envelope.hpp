#pragma once

#include <vector>
#include <string>
#include <map>
#include <memory>
#include <bit>

#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"

namespace PHOENIX {

// TODO: Because the envelope calculation is now fully cpu sided, use a vector of structs instead of a struct of vectors to store the envelope parameters
class Envelope {
   public:
    /**
     * @brief User-provided default constructor.
     *
     * This MUST be user-provided (empty body), NOT defaulted with = default.
     *
     * In C++20 mode (used by nvcc), a class with only a user-declared = default
     * constructor remains an aggregate.  When Envelope objects are embedded as
     * members of SystemParameters, MSVC's Release-mode optimiser may then treat
     * them as a POD and bulk-initialise the whole SystemParameters object via
     * memset, corrupting the internal state of std::vector, std::string,
     * std::map and std::unique_ptr members.
     *
     * A user-provided constructor body (even empty) makes the class non-
     * aggregate, which forces the compiler to call the proper per-member
     * constructors and prevents the POD shortcut.
     *
     * GCC and Clang do not exhibit this bug.
     */
    Envelope() {}

    // Move-only: owns unique_ptr cache members, so copying is impossible.
    // Deleted explicitly to make the intent clear (not just implicitly).
    Envelope( const Envelope& ) = delete;
    Envelope& operator=( const Envelope& ) = delete;
    Envelope( Envelope&& ) noexcept = default;
    Envelope& operator=( Envelope&& ) noexcept = default;
    ~Envelope() = default;

    // Parameters to Construct the Envelope from
    std::vector<PHOENIX::Type::real> amp, width_x, width_y, x, y, exponent, k0_x, k0_y;
    std::vector<int> m;
    std::vector<PHOENIX::Type::real> freq, sigma, t0;
    std::vector<std::string> s_type, s_pol, s_behavior, s_temp;
    // Or path to load the matrix from
    std::vector<std::string> load_path, load_path_temporal;
    // Either way, all of these vectors should have the same length

    // C1 subplan 20 — per-layer temporal components (D-C1-50).
    //
    // A `layer` is one spatial buffer: `groupSize()` layers == `groupSize()`
    // buffers, and the kernel reads `NAME_amp[g] * NAME[i + g*stage_stride]`.
    //
    //   * `group_identifier[i]` — the layer spatial component i is summed into
    //     (same length as amp/width/…). Several spatial components may share a
    //     layer (different spatial profiles that collapse because they share a
    //     temporal profile).
    //   * `temporal_layer[j]` — the layer temporal component j is summed into
    //     (same length as t0/sigma/freq/…). Several temporal components may share
    //     a layer; `updateTemporal(g)` sums them all.
    //   * `temporal_term[j]` — the spatial term (index into amp/…) that temporal
    //     component j was attached to, i.e. the `add` it followed. Used by
    //     `finalizeLayers()` to compute the minimal buffer set and by
    //     `toRunstring()` to round-trip the per-term `time` lists.
    std::vector<int> group_identifier;
    std::vector<int> temporal_layer;
    std::vector<int> temporal_term;
    // Helper to load cache matrices from paths
    std::vector<std::unique_ptr<PHOENIX::Type::complex[]>> cache;
    // Temporal Envelope — one entry per layer, recalculated every timestep.
    PHOENIX::Type::host_vector<PHOENIX::Type::complex> temporal_envelope;
    // Points for interpolation (one entry per temporal component)
    std::vector<std::vector<std::vector<Type::real>>> temporal_time_points;

    enum class EnvType : Type::uint32 {
        Gauss = 1,              // Gaussian Envelope
        OuterExponent = 1 << 1, // Exponent is applied to the total envelope and not just the function argument
        Ring = 1 << 2,          // Ring shape is enabled
        NoDivide = 1 << 3,      // The Amplitude is NOT devided by sqrt(2*pi)*w
        Local = 1 << 4          // The grid is treated from -1 to 1 instead of from -xmax to xmax
    };
    std::vector<EnvType> type;

    enum class Polarization : Type::uint32 {
        Plus = 1,
        Minus = 1 << 1,
        Both = 3 // Set to three explicitly such that Plus,Minus = Both
    };
    std::vector<Polarization> pol;

    enum class Behavior : Type::uint32 {
        Add = 1,
        Multiply = 1 << 1,
        Replace = 1 << 2,
        Adaptive = 1 << 3,
        Complex = 1 << 4,
    };
    std::vector<Behavior> behavior;

    enum class Temporal : Type::uint32 {
        IExp = 1,
        Cos = 1 << 1,
        Gauss = 1 << 2,
        Constant = 1 << 3,
        Loaded = 1 << 4,
    };
    std::vector<Temporal> temporal;

    enum class AdsMode : Type::uint32 { None = 0, Auto = 1, Value = 2 };
    static inline std::map<std::string, AdsMode> AdsModeFromString = {
        { "no", AdsMode::None }, { "none", AdsMode::None }, { "auto", AdsMode::Auto },
    };
    std::vector<AdsMode>    ads_mode;   // per spatial component
    std::vector<Type::real> ads_value;  // per spatial component; used when mode == Value

    static inline std::map<std::string, Behavior> BehaviorFromString = {
        { "add", Behavior::Add }, { "multiply", Behavior::Multiply }, { "replace", Behavior::Replace }, { "adaptive", Behavior::Adaptive }, { "complex", Behavior::Complex },
    };
    static inline std::map<std::string, Polarization> PolarizationFromString = {
        { "plus", Polarization::Plus },
        { "minus", Polarization::Minus },
        { "both", Polarization::Both },
    };
    static inline std::map<std::string, EnvType> TypeFromString = {
        { "gauss", EnvType::Gauss }, { "outerExponent", EnvType::OuterExponent }, { "ring", EnvType::Ring }, { "noDivide", EnvType::NoDivide }, { "local", EnvType::Local },
    };
    static inline std::map<std::string, Temporal> TemporalFromString = {
        { "gauss", Temporal::Gauss }, { "iexp", Temporal::IExp }, { "osc", Temporal::IExp }, { "cos", Temporal::Cos }, { "constant", Temporal::Constant },
    };

    static inline int AllGroups = -1;

    void addSpacial( PHOENIX::Type::real amp, PHOENIX::Type::real width_x, PHOENIX::Type::real width_y, PHOENIX::Type::real x, PHOENIX::Type::real y, PHOENIX::Type::real exponent, const std::string& s_type, const std::string& s_pol, const std::string& s_behavior, const std::string& s_m, PHOENIX::Type::real k0_x = 0.0, PHOENIX::Type::real k0_y = 0.0, AdsMode p_ads_mode = AdsMode::None, PHOENIX::Type::real p_ads_value = 0.0 );
    void addSpacial( const std::string& path, PHOENIX::Type::real amp, const std::string& s_behaviour, const std::string& s_pol );
    void addTemporal( PHOENIX::Type::real t0, PHOENIX::Type::real sigma, PHOENIX::Type::real freq, const std::string& s_temp );
    void addTemporal( const std::string& path );
    int size() const;
    int groupSize() const;
    int sizeOfGroup( int g ) const;

    // C1 subplan 20 — compute the minimal layer (buffer) assignment from the
    // added terms and log every collapse (D-C1-50):
    //
    //   1. additive terms sharing an identical spatial profile collapse into one
    //      layer (spatial written once, temporal lists concatenated);
    //   2. additive layers sharing an identical temporal multiset merge (spatial
    //      profiles summed, temporals kept once).
    //
    // Non-additive (`multiply`/`replace`/…) terms never merge — each keeps its
    // own layer. Call once after the last addSpacial/addTemporal. `name` is the
    // envelope slot for the transparency log (may be empty); `log` suppresses it
    // for high-frequency GUI preview rebuilds.
    void finalizeLayers( const std::string& name = std::string(), bool log = true );

    struct Dimensions {
        Type::uint32 N_c, N_r;
        PHOENIX::Type::real L_x, L_y, dx, dy;
        Dimensions( Type::uint32 N_c, Type::uint32 N_r, PHOENIX::Type::real L_x, PHOENIX::Type::real L_y, PHOENIX::Type::real dx, PHOENIX::Type::real dy ) : N_c( N_c ), N_r( N_r ), L_x( L_x ), L_y( L_y ), dx( dx ), dy( dy ) {
        }
    };

    // `clear` controls multi-slot stacking (C1 subplan 08): the first slot that
    // writes a matrix clears it and applies `default_value_if_no_mask` when no
    // component matches; subsequent slots accumulate onto the existing contents
    // and never write the default. A single evaluate keeps clear = true.
    void calculate( PHOENIX::Type::real* buffer, const int group, Polarization polarization, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true );
    void calculate( PHOENIX::Type::complex* buffer, const int group, Polarization polarization, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true );

    // Evaluates all the current temporal envelopes and stores them in the temporal_envelope vector
    void updateTemporal( const PHOENIX::Type::real t );

    // We use template functions here to avoid circular dependencies. TODO: use forward declaration and move this to envelope.cpp
    template <class FH>
    void prepareCache( FH& filehandler, const Dimensions& dim ) {
        // Load Temporal Components
        temporal_time_points = std::vector<std::vector<std::vector<PHOENIX::Type::real>>>( load_path_temporal.size() );
        for ( int c = 0; c < load_path_temporal.size(); c++ ) {
            if ( load_path_temporal[c] == "" ) {
                continue;
            }
            temporal_time_points[c] = filehandler.loadListFromFile( load_path_temporal[c], "temporal" );
            if ( temporal_time_points[c].size() != 3 ) {
                PHOENIX::print::warn( "Error: Temporal envelope must have 3 columns: time, real, imag. PHOENIX_ will most likely crash!", PHOENIX::print::Style::ColorText );
            }
        }
        // Load Spatial Components
        if ( cache.size() > 0 )
            return;
        for ( int c = 0; c < load_path.size(); c++ ) {
            cache.push_back( nullptr );
            if ( load_path[c] == "" )
                continue;
            cache.back() = std::make_unique<PHOENIX::Type::complex[]>( dim.N_c * dim.N_r );
            filehandler.loadMatrixFromFile( load_path[c], cache.back().get() );
        }
    }
    template <class FH, typename T>
    void calculate( FH& filehandler, T* buffer, const int group, Polarization polarization, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true ) {
        prepareCache( filehandler, dim );
        calculate( buffer, group, polarization, dim, default_value_if_no_mask, clear );
    }

    bool readInTemporal( const std::string& key ) {
        return TemporalFromString.find( key ) != TemporalFromString.end();
    }

    static Envelope fromCommandlineArguments( int argc, char** argv, const std::string& key, const bool time );
    static Envelope fromCommandlineArguments( int argc, char** argv, const std::vector<std::string>& all_keys, const bool time );

    std::string toString() const;
    // Serialize back to the CLI grammar. `envelope_grammar` selects the
    // namespaced spelling `--envelope <slot> ...` (D-C1-11) instead of the
    // internal `--<slot> ...` form; the latter is only used where a runstring is
    // fed straight back into Envelope::fromCommandlineArguments (reset/snapshot).
    std::string toRunstring( const std::string& key, bool envelope_grammar = false ) const;

   private:
    // C1 subplan 20: number of layers (buffers). Maintained by addSpacial (one
    // new layer per term until finalizeLayers() merges) and by finalizeLayers.
    int layer_count_ = 0;
};

// Overload the bitwise OR (|) operator
template <typename T>
typename std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::Polarization>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), T>::type operator|( T lhs, T rhs ) {
    using underlying_type = typename std::underlying_type<T>::type;
    return static_cast<T>( static_cast<underlying_type>( lhs ) | static_cast<underlying_type>( rhs ) );
}

// Overload the bitwise AND (&) operator. Return a boolean, because we dont need the '&' operator for enums
template <typename T>
typename std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::Polarization>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), bool>::type operator&( T lhs, T rhs ) {
    using underlying_type = typename std::underlying_type<T>::type;
    return std::has_single_bit<underlying_type>( static_cast<underlying_type>( lhs ) & static_cast<underlying_type>( rhs ) );
}

static inline Type::complex gaussian_complex_oscillator( Type::real t, Type::real t0, Type::real sigma, Type::real freq ) {
    return Math::exp( -Type::complex( ( t - t0 ) * ( t - t0 ) / ( Type::real( 2.0 ) * sigma * sigma ), freq * ( t - t0 ) ) );
}
static inline Type::real gaussian_oscillator( Type::real t, Type::real t0, Type::real sigma, Type::real freq ) {
    const auto p = ( t - t0 ) / sigma;
    return std::exp( -0.5 * p * p ) * ( 1.0 + std::cos( freq * ( t - t0 ) ) ) / 2.0;
}
static inline Type::real gaussian_envelope( Type::real t, Type::real t0, Type::real sigma, Type::real power ) {
    const auto p = ( t - t0 ) / sigma;
    return std::exp( -0.5 * std::pow( p * p, power ) );
}
// ...

} // namespace PHOENIX