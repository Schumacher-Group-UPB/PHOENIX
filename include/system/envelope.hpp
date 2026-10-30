#pragma once

/**
 * @file envelope.hpp
 * @brief Spatial and temporal envelope profiles.
 */

#include <vector>
#include <string>
#include <map>
#include <memory>
#include <bit>
#include <stdexcept>

#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/units.hpp"

namespace PHOENIX {

/**
 * @brief A stack of spatial and temporal envelope components.
 *
 * Components are accumulated in declaration order. Each spatial component
 * belongs to a *layer* (one spatial buffer), and each temporal component is
 * summed into a layer's temporal profile; `finalizeLayers()` computes the
 * minimal layer assignment. The class is move-only because it owns the
 * `unique_ptr` cache members.
 */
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

    /** @brief Move-only: owns unique_ptr cache members, so copying is deleted. */
    Envelope( const Envelope& ) = delete;
    Envelope& operator=( const Envelope& ) = delete;
    /** @brief Move constructor. */
    Envelope( Envelope&& ) noexcept = default;
    /** @brief Move assignment. */
    Envelope& operator=( Envelope&& ) noexcept = default;
    /** @brief Destructor. */
    ~Envelope() = default;

    std::vector<PHOENIX::Type::real> amp, width_x, width_y, x, y, exponent, k0_x, k0_y; ///< Per-spatial-component parameters.
    std::vector<int> m;                                   ///< Per-spatial-component topological charge.
    std::vector<PHOENIX::Type::real> freq, sigma, t0;     ///< Per-temporal-component parameters.
    std::vector<std::string> s_type, s_behavior, s_temp; ///< Raw keyword strings per component.
    std::vector<std::string> load_path, load_path_temporal; ///< Paths to load the spatial/temporal matrix from.
    // Either way, all of these vectors should have the same length.

    /**
     * @brief Per-layer temporal components.
     *
     * A `layer` is one spatial buffer: `groupSize()` layers == `groupSize()`
     * buffers, and the kernel reads `NAME_amp[g] * NAME[i + g*stage_stride]`.
     *
     *   * `group_identifier[i]` — the layer spatial component i is summed into
     *     (same length as amp/width/…). Several spatial components may share a
     *     layer (different spatial profiles that collapse because they share a
     *     temporal profile).
     *   * `temporal_layer[j]` — the layer temporal component j is summed into
     *     (same length as t0/sigma/freq/…). Several temporal components may share
     *     a layer; `updateTemporal(g)` sums them all.
     *   * `temporal_term[j]` — the spatial term (index into amp/…) that temporal
     *     component j was attached to, i.e. the `add` it followed. Used by
     *     `finalizeLayers()` to compute the minimal buffer set and by
     *     `toRunstring()` to round-trip the per-term `time` lists.
     */
    std::vector<int> group_identifier;
    std::vector<int> temporal_layer;
    std::vector<int> temporal_term;
    std::vector<std::unique_ptr<PHOENIX::Type::complex[]>> cache; ///< Cache matrices loaded from paths.
    PHOENIX::Type::host_vector<PHOENIX::Type::complex> temporal_envelope; ///< Temporal Envelope — one entry per layer, recalculated every timestep.
    std::vector<std::vector<std::vector<Type::real>>> temporal_time_points; ///< Points for interpolation (one entry per temporal component).

    /**
     * @brief Spatial shape flags, combinable with `|`.
     *
     * `Gauss` is the default radial profile. The other shape bits are mutually
     * exclusive (the first matching one in the order below wins); `Ring`,
     * `OuterExponent`, `Normalize` and `Local` are modifiers that may accompany a
     * shape. Every shape is built from the same relative coordinates, so
     * `width`, `pos`, `exponent` and `momenta` keep their usual meaning.
     *
     *   gauss    exp(-r^exponent), r = sqrt((x/wx)^2 + (y/wy)^2)
     *   sech     sech(r)^exponent
     *   lorentz  1 / (1 + r^2)^exponent
     *   disk     1 inside r <= 1, 0 outside (hard edge)
     *   parabola max(0, 1 - r^2)^exponent
     *   sinc     (sin(pi r)/(pi r))^exponent
     *   exp      exp(-r)^exponent
     *   lattice  cos(2*pi*x/wx) * cos(2*pi*y/wy) (a periodic lattice)
     *   cross    exp(-(|x/wx| + |y/wy|))^exponent
     *
     * The default amplitude is the PEAK amplitude (`amp` at the profile
     * centre). `normalize` divides it by sqrt(2*pi*wx*wy), the historical
     * area-style normalisation. `noDivide` is gone: peak amplitude is now the
     * default and `normalize` is the opt-in opposite.
     *
     * The removed `pol` keyword has no replacement: the slot name selects the
     * component (e.g. `initial_state_plus`).
     */
    enum class EnvType : Type::uint32 {
        Gauss = 1,              ///< Gaussian envelope (default).
        OuterExponent = 1 << 1, ///< Exponent applies to the total envelope, not just the function argument.
        Ring = 1 << 2,          ///< Multiply the Gaussian by r^2 (a ring/donut).
        Normalize = 1 << 3,     ///< Divide the peak by sqrt(2*pi*wx*wy) (old `noDivide`-off behaviour).
        Local = 1 << 4,         ///< Grid is treated as -1..1 instead of -xmax..xmax.
        Sech = 1 << 5,          ///< Hyperbolic-secant profile (bright soliton shape).
        Lorentz = 1 << 6,       ///< Lorentzian/Cauchy profile.
        Disk = 1 << 7,          ///< Hard-edged disk.
        Parabola = 1 << 8,      ///< Parabolic (inverted) profile.
        Sinc = 1 << 9,          ///< Sinc profile (diffraction pattern).
        Exp = 1 << 10,          ///< Pure radial exponential.
        Lattice = 1 << 11,      ///< Periodic cosine lattice along x and y.
        Cross = 1 << 12         ///< Cross-shaped exponential profile.
    };
    std::vector<EnvType> type; ///< Spatial shape flags per component.

    /**
     * Combination behaviour of a spatial term.
     *
     * Terms of one layer are combined in declaration order. The first term
     * combined into an empty accumulator seeds it with a copy of its own
     * contribution (it never reads the not-yet-seeded buffer), so every
     * behaviour has a defined left operand:
     *
     *   * `add`       -> `v += c` (the first term seeds: `v = c`);
     *   * `subtract`  -> `v -= c`;
     *   * `multiply`  -> `v *= c`;
     *   * `divide`    -> `v /= c` (a near-zero divisor leaves `v` unchanged);
     *   * `replace`   -> `v = c` (reset the accumulator);
     *   * `max`/`min` -> keep the operand with the larger/smaller magnitude;
     *   * `average`   -> `v = (v + c)/2` (a 50/50 blend);
     *   * `adaptive`  -> `c` is scaled by the current value before combining;
     *   * `complex`   -> `c` becomes `i*Re(c)` before combining;
     *   * `conjugate` -> `c` becomes `conj(c)` before combining;
     *   * `real`/`imag` -> `c` becomes its real/imaginary part before combining.
     *
     * Modifiers (`adaptive`, `complex`, `conjugate`, `real`, `imag`) are applied
     * to the term first; exactly one combine operator is then used, with the
     * precedence replace > divide > multiply > subtract > add > max > min >
     * average. A term with no combine bit combines as `add`.
     *
     * When ANY term in a slot uses a non-`add` operator the whole slot is
     * evaluated as one ordered chain (see `isChain()`), so a later operator sees
     * the result of every earlier term. Without that, the kernel's per-layer sum
     * would silently turn `multiply`/`replace` into `add`.
     */
    enum class Behavior : Type::uint32 {
        Add = 1,
        Multiply = 1 << 1,
        Replace = 1 << 2,
        Adaptive = 1 << 3,
        Complex = 1 << 4,
        Subtract = 1 << 5,
        Divide = 1 << 6,
        Max = 1 << 7,
        Min = 1 << 8,
        Average = 1 << 9,
        Conjugate = 1 << 10,
        Real = 1 << 11,
        Imag = 1 << 12,
    };
    std::vector<Behavior> behavior; ///< Combination behaviour per component.

    /** @brief Temporal profile kind of a temporal component. */
    enum class Temporal : Type::uint32 {
        IExp = 1,
        Cos = 1 << 1,
        Gauss = 1 << 2,
        Constant = 1 << 3,
        Loaded = 1 << 4,
    };
    std::vector<Temporal> temporal; ///< Temporal profile kind per temporal component.

    /** @brief Adaptive-envelope mode for a spatial component. */
    enum class AdsMode : Type::uint32 { None = 0, Auto = 1, Value = 2 };
    static inline std::map<std::string, AdsMode> AdsModeFromString = { ///< Keyword -> AdsMode.
        { "no", AdsMode::None }, { "none", AdsMode::None }, { "auto", AdsMode::Auto },
    };
    std::vector<AdsMode>    ads_mode;   ///< Adaptive mode per spatial component.
    std::vector<Type::real> ads_value;  ///< Value per spatial component; used when mode == Value.

    /**
     * @brief Spatial movement kind applied to a term over time.
     *
     * The move offsets the term's centre and (for `Rotate`) rotates the
     * relative coordinate field around it. `linear` / `orbit` / `oscillate`
     * translate; `rotate` spins the profile in place. Each kind has a fixed
     * parameter arity (see `moveArity`), so the CLI grammar is unambiguous.
     */
    enum class Move : Type::uint32 {
        None = 0,      ///< no movement (static).
        Linear = 1,    ///< p1=vx, p2=vy (mum/ps).
        Orbit = 2,     ///< p1=radius (mum), p2=omega (1/ps).
        Oscillate = 3, ///< p1=ax, p2=ay (mum), p3=omega (1/ps).
        Rotate = 4,    ///< p1=omega (1/ps).
        Custom = 5,    ///< piecewise-linear (t,x,y) point list.
    };
    static inline std::map<std::string, Move> MoveFromString = { ///< Keyword -> Move.
        { "none", Move::None }, { "linear", Move::Linear }, { "orbit", Move::Orbit },
        { "oscillate", Move::Oscillate }, { "rotate", Move::Rotate }, { "custom", Move::Custom },
    };
    std::vector<Move>       move_kind;                    ///< Per-term movement kind.
    std::vector<Type::real> move_p1, move_p2, move_p3, move_p4; ///< Per-term movement parameters.
    /**
     * @brief Per-term `custom` move points, flat triples `t,x,y` (piecewise-linear).
     * Empty for every non-custom term. Populated from the CLI string or, when
     * `move_custom_path` is set, from a 3-column file in prepareCache().
     */
    std::vector<std::vector<Type::real>> move_points;
    std::vector<std::string> move_custom_path; ///< Per-term custom-move file (empty = inline).

    /**
     * @brief How the slot's spatial envelope is materialized on the device.
     *
     * `Auto` (the default) resolves to `Device` when any term moves over time
     * (a moving envelope cannot be cached) and to `Cached` otherwise. `Device`
     * inlines the envelope computation into the physics kernel every step;
     * `Cached` fills the device matrix once (host or device fill kernel) and the
     * physics kernel loads it.
     *
     * Motion dominates the compute type: `Cached` on an envelope that moves is
     * an INCOMPATIBLE setting combination and resolves to `Device` (see
     * `resolvedComputeMode()` and `normalizeComputeMode()`).
     */
    enum class ComputeMode : Type::uint32 { Auto = 0, Cached = 1, Device = 2 };
    static inline std::map<std::string, ComputeMode> ComputeModeFromString = { ///< Keyword -> ComputeMode.
        { "auto", ComputeMode::Auto }, { "cached", ComputeMode::Cached }, { "device", ComputeMode::Device },
    };
    ComputeMode compute_mode = ComputeMode::Auto; ///< Slot-level compute strategy.
    /**
     * @brief Adaptive-caching threshold (Auto slots only).
     *
     * After this many consecutive steps in which every moving layer's spatial
     * profile is unchanged, those layers are filled once and switched to cached
     * reads. 0 disables the adaptive caching. Default 10.
     */
    int cache_after_steps = 10;

    static inline std::map<std::string, Behavior> BehaviorFromString = { ///< Keyword -> Behavior.
        { "add", Behavior::Add }, { "multiply", Behavior::Multiply }, { "replace", Behavior::Replace },
        { "adaptive", Behavior::Adaptive }, { "complex", Behavior::Complex },
        { "subtract", Behavior::Subtract }, { "sub", Behavior::Subtract },
        { "divide", Behavior::Divide },
        { "max", Behavior::Max }, { "min", Behavior::Min },
        { "average", Behavior::Average }, { "avg", Behavior::Average },
        { "conjugate", Behavior::Conjugate }, { "conj", Behavior::Conjugate },
        { "real", Behavior::Real }, { "imag", Behavior::Imag },
    };
    static inline std::map<std::string, EnvType> TypeFromString = { ///< Keyword -> EnvType.
        { "gauss", EnvType::Gauss }, { "outerExponent", EnvType::OuterExponent }, { "ring", EnvType::Ring },
        { "normalize", EnvType::Normalize }, { "local", EnvType::Local },
        { "sech", EnvType::Sech }, { "lorentz", EnvType::Lorentz }, { "lorentzian", EnvType::Lorentz },
        { "disk", EnvType::Disk }, { "parabola", EnvType::Parabola }, { "sinc", EnvType::Sinc },
        { "exp", EnvType::Exp }, { "lattice", EnvType::Lattice }, { "cross", EnvType::Cross },
    };
    static inline std::map<std::string, Temporal> TemporalFromString = { ///< Keyword -> Temporal.
        { "gauss", Temporal::Gauss }, { "iexp", Temporal::IExp }, { "osc", Temporal::IExp }, { "cos", Temporal::Cos }, { "constant", Temporal::Constant },
    };

    static inline int AllGroups = -1; ///< Sentinel selecting every group.

    /** @brief Add a spatial component from explicit parameters. */
    void addSpacial( PHOENIX::Type::real amp, PHOENIX::Type::real width_x, PHOENIX::Type::real width_y, PHOENIX::Type::real x, PHOENIX::Type::real y, PHOENIX::Type::real exponent, const std::string& s_type, const std::string& s_behavior, const std::string& s_m, PHOENIX::Type::real k0_x = 0.0, PHOENIX::Type::real k0_y = 0.0, AdsMode p_ads_mode = AdsMode::None, PHOENIX::Type::real p_ads_value = 0.0 );
    /** @brief Add a spatial component loaded from `path`. */
    void addSpacial( const std::string& path, PHOENIX::Type::real amp, const std::string& s_behaviour );
    /** @brief Add a temporal component from explicit parameters. */
    void addTemporal( PHOENIX::Type::real t0, PHOENIX::Type::real sigma, PHOENIX::Type::real freq, const std::string& s_temp );
    /** @brief Add a temporal component loaded from `path`. */
    void addTemporal( const std::string& path );
    /** @brief Total number of components. */
    int size() const;
    /** @brief Number of spatial layers (buffers). */
    int groupSize() const;
    /** @brief Number of components in layer `g`. */
    int sizeOfGroup( int g ) const;
    /** @brief Attach a movement kind (+ its parameters) to the most recent spatial term. */
    void addMove( Move kind, Type::real p1 = 0, Type::real p2 = 0, Type::real p3 = 0, Type::real p4 = 0,
                  std::vector<Type::real> points = {}, const std::string& path = std::string() );
    /** @brief True when any spatial term declares a non-`None` movement. */
    bool hasMove() const;

    /**
     * @brief True when the slot must be evaluated as one ordered operator chain.
     *
     * A slot containing only `add` terms keeps the fast per-layer representation
     * (layers may be cached and summed by the kernel). As soon as one term uses
     * `multiply`, `replace`, `divide`, `subtract`, `max`, `min`, `average` or a
     * modifier, the operators must see the running value, so `finalizeLayers()`
     * collapses the slot into a single layer and the solver re-evaluates it on
     * the host each step (with per-term temporal factors folded in). Such a slot
     * is never inlined and always resolves to `Cached`.
     */
    bool isChain() const { return chain_; }
    /**
     * @brief The effective compute mode (`Device` whenever a term moves).
     *
     * Motion dominates the compute type: an explicit `Cached` on a moving
     * envelope resolves to `Device` because a moving envelope cannot be cached.
     */
    ComputeMode resolvedComputeMode() const;
    /**
     * @brief Normalise an incompatible `compute cached` + motion combination.
     *
     * Resolves `compute_mode` to `Device` when it is an explicit `Cached` and
     * the envelope has motion, and (when @p warn) prints one prominent warning
     * naming the slot. `finalizeLayers()` calls it for every parse/rebuild (CLI,
     * runstring and snapshot rebuilds), `SystemParameters::validateInputs()` is
     * the additional CLI/import choke point, and the GUI applies it after
     * writing a panel back to its slot. A no-op otherwise, so calling it
     * repeatedly never re-warns.
     */
    void normalizeComputeMode( const std::string& slot = std::string(), bool warn = true );
    /** @brief Fixed parameter arity of a movement kind. */
    static int moveArity( Move kind );

    // Compute the minimal layer (buffer) assignment from the added terms and
    // log every collapse:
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

    /** @brief Grid geometry passed to `calculate()`. */
    struct Dimensions {
        Type::uint32 N_c, N_r;             ///< Grid dimensions.
        PHOENIX::Type::real L_x, L_y, dx, dy; ///< System size and spacing.
        /** @brief Construct from geometry. */
        Dimensions( Type::uint32 N_c, Type::uint32 N_r, PHOENIX::Type::real L_x, PHOENIX::Type::real L_y, PHOENIX::Type::real dx, PHOENIX::Type::real dy ) : N_c( N_c ), N_r( N_r ), L_x( L_x ), L_y( L_y ), dx( dx ), dy( dy ) {
        }
    };

    /**
     * @brief `clear` controls multi-slot stacking: the first slot that
     * writes a matrix clears it and applies `default_value_if_no_mask` when no
     * component matches; subsequent slots accumulate onto the existing contents
     * and never write the default. A single evaluate keeps clear = true.
     */
    void calculate( PHOENIX::Type::real* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true, PHOENIX::Type::real t = 0.0 );
    /** @brief Complex-buffer overload of `calculate`. */
    void calculate( PHOENIX::Type::complex* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true, PHOENIX::Type::real t = 0.0 );

    /** @brief Evaluates all the current temporal envelopes and stores them in the temporal_envelope vector. */
    void updateTemporal( const PHOENIX::Type::real t );

    /**
     * @brief Load the cached spatial/temporal components through a file handler.
     * Templated to avoid a circular dependency on the FileHandler type.
     */
    template <class FH>
    void prepareCache( FH& filehandler, const Dimensions& dim ) {
        temporal_time_points = std::vector<std::vector<std::vector<PHOENIX::Type::real>>>( load_path_temporal.size() );
        for ( int c = 0; c < load_path_temporal.size(); c++ ) {
            if ( load_path_temporal[c] == "" ) {
                continue;
            }
            temporal_time_points[c] = filehandler.loadListFromFile( load_path_temporal[c], "temporal" );
            // `time load` needs exactly three columns (`t real imag`). Accepting
            // any other count used to leave a constant unity drive in place, which
            // silently ignores the file; make it a hard error instead.
            if ( temporal_time_points[c].size() != 3 ) {
                throw std::runtime_error(
                    "Temporal envelope file '" + load_path_temporal[c] + "' must have exactly 3 columns: t real imag "
                    "(time, real part, imaginary part); found " + std::to_string( temporal_time_points[c].size() )
                    + " column(s). A time-loaded drive needs all three columns." );
            }
        }
        // Custom-move files: 3 columns (time, x, y), flattened into move_points.
        for ( std::size_t c = 0; c < move_custom_path.size(); c++ ) {
            if ( move_custom_path[c].empty() || c >= move_points.size() ) continue;
            const auto cols = filehandler.loadListFromFile( move_custom_path[c], "custom_move" );
            if ( cols.size() != 3 ) {
                PHOENIX::print::error( "Error: Custom move file '" + move_custom_path[c]
                                       + "' must have 3 columns: time, x, y.", PHOENIX::print::Style::ColorText );
                continue;
            }
            std::vector<PHOENIX::Type::real> pts;
            pts.reserve( cols[0].size() * 3 );
            for ( std::size_t k = 0; k < cols[0].size(); k++ ) {
                pts.push_back( cols[0][k] );
                pts.push_back( cols[1][k] );
                pts.push_back( cols[2][k] );
            }
            move_points[c] = std::move( pts );
        }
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
    /** @brief Load caches through `filehandler`, then evaluate into `buffer`. */
    template <class FH, typename T>
    void calculate( FH& filehandler, T* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true, PHOENIX::Type::real t = 0.0 ) {
        prepareCache( filehandler, dim );
        calculate( buffer, group, dim, default_value_if_no_mask, clear, t );
    }

    /** @brief True when `key` names a known temporal profile. */
    bool readInTemporal( const std::string& key ) {
        return TemporalFromString.find( key ) != TemporalFromString.end();
    }

    /** @brief Build an envelope from the `--<key>` argument block. */
    static Envelope fromCommandlineArguments( int argc, char** argv, const std::string& key, const bool time );
    /** @brief Build an envelope from `all_keys` present in argv. */
    static Envelope fromCommandlineArguments( int argc, char** argv, const std::vector<std::string>& all_keys, const bool time );

    /**
     * @brief Set the unit table used to parse suffixed envelope quantities
     *        (width/pos/momenta/time). nullptr (the default) parses plain numbers
     *        only, which is what unit tests and non-unit callers want.
     */
    static void setUnitSystem( const Units::UnitSystem* units );
    /** @brief Read a numeric envelope argument, honouring a unit suffix when a table is set. */
    static Type::real readQuantity( char** argv, int argc, const std::string& name, int& index, const char* unitExpr );

    /** @brief Human-readable dump of the envelope. */
    std::string toString() const;
    // Serialize back to the CLI grammar. `envelope_grammar` selects the
    // namespaced spelling `--envelope <slot> ...` instead of the internal
    // `--<slot> ...` form; the latter is only used where a runstring is fed
    // straight back into Envelope::fromCommandlineArguments (reset/snapshot).
    std::string toRunstring( const std::string& key, bool envelope_grammar = false ) const;

   private:
    // Number of layers (buffers). Maintained by addSpacial (one new layer per
    // term until finalizeLayers() merges) and by finalizeLayers.
    int layer_count_ = 0;
    /** One ordered operator chain: set by finalizeLayers() when any non-add
     *  behaviour is present. See isChain(). */
    bool chain_ = false;

    /** Value of temporal component `j` at time `t` (the same formula
     *  updateTemporal() uses, factored out so a chain can apply it per term). */
    Type::complex temporalComponentValue( int j, Type::real t ) const;

    /** @brief Unit table for readQuantity() (nullptr = parse plain numbers). */
    static const Units::UnitSystem* s_units_;
};

/** @brief Bitwise OR for the envelope flag enums. */
template <typename T>
typename std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), T>::type operator|( T lhs, T rhs ) {
    using underlying_type = typename std::underlying_type<T>::type;
    return static_cast<T>( static_cast<underlying_type>( lhs ) | static_cast<underlying_type>( rhs ) );
}

/**
 * @brief Bitwise AND for the envelope flag enums. Returns a boolean, because the '&'
 * operator is not otherwise needed for enums.
 */
template <typename T>
typename std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), bool>::type operator&( T lhs, T rhs ) {
    using underlying_type = typename std::underlying_type<T>::type;
    return std::has_single_bit<underlying_type>( static_cast<underlying_type>( lhs ) & static_cast<underlying_type>( rhs ) );
}

/** @brief Complex Gaussian oscillator `exp(-(t-t0)^2/(2 sigma^2) + i freq (t-t0))`. */
static inline Type::complex gaussian_complex_oscillator( Type::real t, Type::real t0, Type::real sigma, Type::real freq ) {
    return Math::exp( -Type::complex( ( t - t0 ) * ( t - t0 ) / ( Type::real( 2.0 ) * sigma * sigma ), freq * ( t - t0 ) ) );
}
/** @brief Real Gaussian oscillator. */
static inline Type::real gaussian_oscillator( Type::real t, Type::real t0, Type::real sigma, Type::real freq ) {
    const auto p = ( t - t0 ) / sigma;
    return std::exp( -0.5 * p * p ) * ( 1.0 + std::cos( freq * ( t - t0 ) ) ) / 2.0;
}
/** @brief Gaussian envelope with a tunable power. */
static inline Type::real gaussian_envelope( Type::real t, Type::real t0, Type::real sigma, Type::real power ) {
    const auto p = ( t - t0 ) / sigma;
    return std::exp( -0.5 * std::pow( p * p, power ) );
}

/**
 * @brief The centre offset and rotation angle a movement kind produces at time `t`.
 *
 * Shared by the host `Envelope::calculate` and mirrored EXACTLY by the emitted
 * Slang envelope helper (`dsl/envelope_emitter`), so the cached matrix and the
 * device-inlined computation can never disagree. `offset_*` is added to the
 * term centre; `angle` rotates the relative coordinate field around it.
 */
struct EnvelopeMoveState {
    Type::real offset_x = 0.0; ///< centre x offset.
    Type::real offset_y = 0.0; ///< centre y offset.
    Type::real angle = 0.0;    ///< rotation of the relative field (radians).
};

/** @brief Evaluate a movement kind (+ parameters) at time `t`. */
static inline EnvelopeMoveState evaluateEnvelopeMove( Envelope::Move kind, Type::real p1, Type::real p2,
                                                      Type::real p3, Type::real /*p4*/, Type::real t ) {
    EnvelopeMoveState s;
    switch ( kind ) {
        case Envelope::Move::Linear:
            s.offset_x = p1 * t;
            s.offset_y = p2 * t;
            break;
        case Envelope::Move::Orbit:
            s.offset_x = p1 * ( std::cos( p2 * t ) - 1.0 );
            s.offset_y = p1 * std::sin( p2 * t );
            break;
        case Envelope::Move::Oscillate:
            s.offset_x = p1 * std::sin( p3 * t );
            s.offset_y = p2 * std::sin( p3 * t );
            break;
        case Envelope::Move::Rotate:
            s.angle = p1 * t;
            break;
        case Envelope::Move::None:
        default:
            break;
    }
    return s;
}

/** @brief Number of parameters a movement kind takes on the CLI. */
static inline int envelopeMoveArity( Envelope::Move kind ) {
    switch ( kind ) {
        case Envelope::Move::Linear: return 2;
        case Envelope::Move::Orbit: return 2;
        case Envelope::Move::Oscillate: return 3;
        case Envelope::Move::Rotate: return 1;
        case Envelope::Move::Custom:
        case Envelope::Move::None:
        default: return 0;
    }
}

/**
 * @brief Linear interpolation of a custom move's flat `t,x,y` triples at time `t`.
 *
 * Clamps to the first point before the first time and to the last point after
 * the last time (so the envelope is static outside the defined range). An empty
 * or malformed list yields no offset. Mirrored exactly by the emitted Slang.
 */
static inline void evaluateCustomMove( const std::vector<Type::real>& pts, Type::real t,
                                       Type::real& out_x, Type::real& out_y ) {
    out_x = 0.0;
    out_y = 0.0;
    const std::size_t n = pts.size() / 3;
    if ( n == 0 ) return;
    auto px = [&]( std::size_t i ) { return pts[i * 3 + 1]; };
    auto py = [&]( std::size_t i ) { return pts[i * 3 + 2]; };
    auto pt = [&]( std::size_t i ) { return pts[i * 3 + 0]; };
    if ( t <= pt( 0 ) ) {
        out_x = px( 0 );
        out_y = py( 0 );
        return;
    }
    if ( t >= pt( n - 1 ) ) {
        out_x = px( n - 1 );
        out_y = py( n - 1 );
        return;
    }
    for ( std::size_t i = 0; i + 1 < n; ++i ) {
        const Type::real t0 = pt( i ), t1 = pt( i + 1 );
        if ( t >= t0 && t <= t1 ) {
            const Type::real a = ( t1 > t0 ) ? ( t - t0 ) / ( t1 - t0 ) : 0.0;
            out_x = px( i ) + a * ( px( i + 1 ) - px( i ) );
            out_y = py( i ) + a * ( py( i + 1 ) - py( i ) );
            return;
        }
    }
}

} // namespace PHOENIX