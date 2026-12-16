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
#include <cstdint>
#include <stdexcept>

#include "core/types.hpp"
#include "misc/commandline_io.hpp"
#include "misc/print.hpp"
#include "system/units.hpp"

namespace PHOENIX {

/**
 * @brief A stack of spatial and temporal envelope components.
 *
 * Components accumulate in declaration order. Each spatial component belongs to a layer
 * (one spatial buffer) and each temporal component is summed into a layer's temporal
 * profile; `finalizeLayers()` computes the minimal layer assignment.
 * @note Move-only: it owns the cache members.
 */
class Envelope {
   public:
    /**
     * @brief User-provided default constructor.
     * @warning This must stay user-provided with an empty body, never `= default`. In C++20
     * (nvcc) a `= default` constructor leaves the class an aggregate, and MSVC's Release
     * optimiser may then bulk-initialise SystemParameters with memset, corrupting the
     * std::vector, std::string, std::map and std::unique_ptr members.
     */
    Envelope() {}

    /**
     * @brief Move-only: owns unique_ptr cache members, so copying is deleted.
     */
    Envelope( const Envelope& ) = delete;
    /**
     * @brief Move-only: owns unique_ptr cache members, so copying is deleted.
     * @return [Envelope&] Reference to this envelope; unavailable because the copy is deleted.
     */
    Envelope& operator=( const Envelope& ) = delete;
    /**
     * @brief Move constructor.
     */
    Envelope( Envelope&& ) noexcept = default;
    /**
     * @brief Move assignment.
     * @return [Envelope&] Reference to this envelope.
     */
    Envelope& operator=( Envelope&& ) noexcept = default;
    /**
     * @brief Destructor.
     */
    ~Envelope() = default;

    std::vector<PHOENIX::Type::real> amp, width_x, width_y, x, y, exponent, k0_x, k0_y; ///< Per-spatial-component parameters.
    std::vector<int> m;                                   ///< Per-spatial-component topological charge.
    std::vector<PHOENIX::Type::real> freq, sigma, t0;     ///< Per-temporal-component parameters.
    std::vector<std::string> s_type, s_behavior, s_temp; ///< Raw keyword strings per component.
    std::vector<std::string> load_path, load_path_temporal; ///< Paths to load the spatial/temporal matrix from.
    std::vector<std::string> expr; ///< Per-spatial-component formula in x and y [mum]; empty for a shape or file term. @note See EnvelopeExpression for the grammar. A formula term is evaluated on the host in absolute coordinates and has no shape, position or movement of its own.

    std::vector<int> group_identifier; ///< Layer each spatial component is summed into. @note A layer is one spatial buffer: `groupSize()` layers, and the kernel reads `NAME_amp[g] * NAME[i + g*stage_stride]`.
    std::vector<int> temporal_layer;   ///< Layer each temporal component is summed into.
    std::vector<int> temporal_term;    ///< Spatial term each temporal component was attached to.
    std::vector<std::unique_ptr<PHOENIX::Type::complex[]>> cache; ///< Cache matrices loaded from paths.
    PHOENIX::Type::host_vector<PHOENIX::Type::complex> temporal_envelope; ///< Temporal Envelope — one entry per layer, recalculated every timestep.
    std::vector<std::vector<std::vector<Type::real>>> temporal_time_points; ///< Points for interpolation (one entry per temporal component).

    /**
     * @brief Spatial shape flags, combinable with `|`.
     * @note `Gauss` is the default radial profile; the other shape bits are mutually
     * exclusive, while `Ring`, `OuterExponent`, `Normalize` and `Local` are modifiers.
     */
    enum class EnvType : Type::uint32 {
        Gauss = 1,              ///< Gaussian envelope (default).
        OuterExponent = 1 << 1, ///< Exponent applies to the total envelope, not just the function argument.
        Ring = 1 << 2,          ///< Multiply the Gaussian by r^2 (a ring/donut).
        Normalize = 1 << 3,     ///< Divide the peak by sqrt(2*pi*wx*wy).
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
     * @brief Combination behaviour of a spatial term.
     * @note Terms of one layer combine in declaration order, and the first term seeds the
     * accumulator rather than reading it. Modifiers are applied to the term first, then
     * exactly one combine operator, with precedence replace > divide > multiply > subtract >
     * add > max > min > average. A term with no combine bit adds.
     */
    enum class Behavior : Type::uint32 {
        Add = 1,           ///< `v += c` (the first term seeds `v = c`).
        Multiply = 1 << 1, ///< `v *= c`.
        Replace = 1 << 2,  ///< `v = c`, resetting the accumulator.
        Adaptive = 1 << 3, ///< Scale `c` by the current value first.
        Complex = 1 << 4,  ///< Turn `c` into `i*Re(c)` first.
        Subtract = 1 << 5, ///< `v -= c`.
        Divide = 1 << 6,   ///< `v /= c`; a near-zero divisor leaves `v` unchanged.
        Max = 1 << 7,      ///< Keep the operand of larger magnitude.
        Min = 1 << 8,      ///< Keep the operand of smaller magnitude.
        Average = 1 << 9,  ///< `v = (v + c)/2`.
        Conjugate = 1 << 10, ///< `c = conj(c)` first.
        Real = 1 << 11,      ///< `c = Re(c)` first.
        Imag = 1 << 12,      ///< `c = Im(c)` first.
    };
    std::vector<Behavior> behavior; ///< Combination behaviour per component.

    /**
     * @brief Temporal profile kind of a temporal component.
     */
    enum class Temporal : Type::uint32 {
        IExp = 1,       ///< Imaginary exponential.
        Cos = 1 << 1,   ///< Cosine.
        Gauss = 1 << 2, ///< Gaussian pulse.
        Constant = 1 << 3, ///< Constant drive.
        Loaded = 1 << 4,   ///< Read from a `time load` file.
    };
    std::vector<Temporal> temporal; ///< Temporal profile kind per temporal component.

    /**
     * @brief Adaptive-envelope mode for a spatial component.
     */
    enum class AdsMode : Type::uint32 { None = 0, Auto = 1, Value = 2 };
    static inline std::map<std::string, AdsMode> AdsModeFromString = { ///< Keyword -> AdsMode.
        { "no", AdsMode::None }, { "none", AdsMode::None }, { "auto", AdsMode::Auto },
    };
    std::vector<AdsMode>    ads_mode;   ///< Adaptive mode per spatial component.
    std::vector<Type::real> ads_value;  ///< Value per spatial component; used when mode == Value.

    /**
     * @brief Spatial movement kind applied to a term over time.
     * @note `linear`, `orbit` and `oscillate` translate the centre; `rotate` spins the
     * profile in place. Each kind has a fixed parameter arity, see `moveArity`.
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
    std::vector<std::vector<Type::real>> move_points; ///< Per-term `custom` move points, flat triples `t,x,y` (piecewise-linear). Empty for every non-custom term. Populated from the CLI string or, when `move_custom_path` is set, from a 3-column file in prepareCache().
    std::vector<std::string> move_custom_path; ///< Per-term custom-move file (empty = inline).

    /**
     * @brief How the slot's spatial envelope is materialized on the device.
     * @note `Auto` resolves to `Device` when any term moves over time and to `Cached`
     * otherwise. `Device` inlines the computation into the physics kernel every step;
     * `Cached` fills the device matrix once and the kernel loads it. An explicit `Cached` on
     * a moving envelope is incompatible and resolves to `Device`.
     */
    enum class ComputeMode : Type::uint32 { Auto = 0, Cached = 1, Device = 2 };
    static inline std::map<std::string, ComputeMode> ComputeModeFromString = { ///< Keyword -> ComputeMode.
        { "auto", ComputeMode::Auto }, { "cached", ComputeMode::Cached }, { "device", ComputeMode::Device },
    };
    ComputeMode compute_mode = ComputeMode::Auto; ///< Slot-level compute strategy.
    int cache_after_steps = 10; ///< Adaptive-caching threshold for Auto slots; 0 disables it. @note After this many consecutive steps with an unchanged spatial profile, the moving layers are filled once and switched to cached reads.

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

    /**
     * @brief Appends a parametric spatial term and opens a new layer.
     * The term is stamped with the current layer id, which finalizeLayers() later
     * renumbers after collapsing identical profiles; movement starts out as `None`.
     * @param[in] amp [PHOENIX::Type::real] Amplitude.
     * @param[in] width_x [PHOENIX::Type::real] Width in x [mum].
     * @param[in] width_y [PHOENIX::Type::real] Width in y [mum].
     * @param[in] x [PHOENIX::Type::real] Centre x position [mum].
     * @param[in] y [PHOENIX::Type::real] Centre y position [mum].
     * @param[in] exponent [PHOENIX::Type::real] Profile exponent.
     * @param[in] s_type [const std::string&] Shape and modifier flags joined with `+`.
     * @param[in] s_behavior [const std::string&] Combine operator and modifiers joined with `+`.
     * @param[in] s_m [const std::string&] Topological charge, or `none`.
     * @param[in] k0_x [PHOENIX::Type::real] Momentum kick in x [1/mum].
     * @param[in] k0_y [PHOENIX::Type::real] Momentum kick in y [1/mum].
     * @param[in] p_ads_mode [AdsMode] Adaptive-scaling mode.
     * @param[in] p_ads_value [PHOENIX::Type::real] Adaptive-scaling value when the mode is `Value`.
     * @throws std::runtime_error When a type or behaviour flag is unknown; the message lists the valid ones.
     */
    void addSpacial( PHOENIX::Type::real amp, PHOENIX::Type::real width_x, PHOENIX::Type::real width_y, PHOENIX::Type::real x, PHOENIX::Type::real y, PHOENIX::Type::real exponent, const std::string& s_type, const std::string& s_behavior, const std::string& s_m, PHOENIX::Type::real k0_x = 0.0, PHOENIX::Type::real k0_y = 0.0, AdsMode p_ads_mode = AdsMode::None, PHOENIX::Type::real p_ads_value = 0.0 );
    /**
     * @brief Appends a spatial term loaded from @p path and opens a new layer.
     * @param[in] path [const std::string&] Matrix file the spatial profile is loaded from.
     * @param[in] amp [PHOENIX::Type::real] Amplitude multiplying the loaded profile.
     * @param[in] s_behaviour [const std::string&] Combine operator and modifiers joined with `+`.
     * @throws std::runtime_error When a behaviour flag is unknown; the message lists the valid ones.
     */
    void addSpacial( const std::string& path, PHOENIX::Type::real amp, const std::string& s_behaviour );
    /**
     * @brief Appends a spatial term whose profile is a formula in the grid coordinates and opens a new layer.
     * The value is `amp * f(x, y)` with `x`, `y` the physical coordinates [mum] measured from the grid
     * centre (`-L/2 + dx * index`, `dx = L / (N - 1)`), evaluated on the host every time the envelope is
     * calculated. See EnvelopeExpression for the available variables and functions.
     * @param[in] text [const std::string&] Formula; surrounding whitespace is dropped.
     * @param[in] amp [PHOENIX::Type::real] Amplitude multiplying the formula.
     * @param[in] s_behaviour [const std::string&] Combine operator and modifiers joined with `+`.
     * @throws std::runtime_error When the formula does not parse or uses an unknown variable, or when a behaviour flag is unknown.
     */
    void addSpacialExpression( const std::string& text, PHOENIX::Type::real amp, const std::string& s_behaviour );
    /**
     * @brief Appends a temporal component to the term opened by the last addSpacial().
     * Temporal components are not deduplicated by signature: several may attach to
     * one layer and are summed when updateTemporal() runs.
     * @param[in] t0 [PHOENIX::Type::real] Centre time [ps].
     * @param[in] sigma [PHOENIX::Type::real] Width in time [ps].
     * @param[in] freq [PHOENIX::Type::real] Oscillation frequency [1/ps].
     * @param[in] s_temp [const std::string&] Temporal shape flags joined with `+`.
     * @throws std::runtime_error When a temporal flag is unknown; the message lists the valid ones.
     */
    void addTemporal( PHOENIX::Type::real t0, PHOENIX::Type::real sigma, PHOENIX::Type::real freq, const std::string& s_temp );
    /**
     * @brief Appends a file-loaded temporal component to the previous term.
     * @param[in] path [const std::string&] Time-series file with columns `t real imag`, read by prepareCache().
     */
    void addTemporal( const std::string& path );
    /**
     * @brief Total number of spatial components.
     * @return [int] Number of spatial components.
     */
    int size() const;
    /**
     * @brief Number of layers, i.e. of spatial buffers the kernel reads.
     * @return [int] Number of layers.
     */
    int groupSize() const;
    /**
     * @brief Number of spatial components assigned to layer @p g.
     * @param[in] g [int] Layer index in [0, groupSize()).
     * @return [int] Number of spatial components in the layer.
     */
    int sizeOfGroup( int g ) const;
    /**
     * @brief Attach a movement kind (+ its parameters) to the most recent spatial term.
     * Attaches like addTemporal(); before any term exists it does nothing.
     * @param[in] kind [Move] Movement kind.
     * @param[in] p1 [Type::real] First movement parameter; the per-kind meaning is documented on Move.
     * @param[in] p2 [Type::real] Second movement parameter; the per-kind meaning is documented on Move.
     * @param[in] p3 [Type::real] Third movement parameter; the per-kind meaning is documented on Move.
     * @param[in] p4 [Type::real] Fourth movement parameter; currently unused by every kind.
     * @param[in] points [std::vector<Type::real>] Flat `t,x,y` triples for a Custom move [ps, mum, mum]; ignored for other kinds.
     * @param[in] path [const std::string&] Custom-move file with columns `t x y`, loaded by prepareCache(); empty when the points are given inline.
     */
    void addMove( Move kind, Type::real p1 = 0, Type::real p2 = 0, Type::real p3 = 0, Type::real p4 = 0,
                  std::vector<Type::real> points = {}, const std::string& path = std::string() );
    /**
     * @brief True when any spatial term declares a non-`None` movement.
     * @return [bool] true when at least one term has a movement other than None.
     */
    bool hasMove() const;

    /**
     * @brief True when the slot must be evaluated as one ordered operator chain.
     * @return [bool] true when the slot is one ordered operator chain.
     * @note A slot of only `add` terms keeps the fast per-layer representation. One
     * non-`add` term makes the operators depend on the running value, so
     * `finalizeLayers()` collapses the slot into a single layer.
     */
    bool isChain() const { return chain_; }
    /**
     * @brief True when the chain factors exactly into a spatial part times one temporal factor.
     * Set by finalizeLayers(): the chain equals `S(x) * T(t)`, where `S` is the chain evaluated
     * without temporal factors and `T` is the product of the components in `chain_factor_`.
     * `calculate()` then yields `S` and `updateTemporal()` yields `T` in temporal_envelope[0], so
     * the chain is cached like an additive layer. Only real-valued temporal factors qualify, which
     * makes every `conjugate`/`real`/`imag`/`complex` modifier commute with the factor and keeps
     * `Re(S*T) == Re(S)*T` for real-valued slots.
     * @return [bool] true for a separable chain; false for a non-chain slot or a chain whose
     * temporal factors do not factor out.
     */
    bool isSeparableChain() const { return chain_ && separable_; }
    /**
     * @brief True when the chain's per-term temporal factors must be evaluated inside the chain.
     * Such a chain is computed inline in the kernel (`Device`) with each term's temporal factor
     * evaluated from `t`, unless it is not expressible there; see chainNeedsHost().
     * @return [bool] true for a chain that is not separable.
     */
    bool isTemporalChain() const { return chain_ && !separable_; }
    /**
     * @brief True when any spatial term is a formula term.
     * @return [bool] true when at least one term was added with addSpacialExpression().
     */
    bool hasExpression() const;

    /**
     * @brief True when a temporal chain cannot be inlined and is re-evaluated on the host every step.
     * The device helper can express neither a file-loaded or formula spatial term nor a `time load`
     * temporal component, so such a chain stays a cached matrix that the solver refreshes each step.
     * @return [bool] true for a temporal chain holding a file-loaded or formula spatial term or a loaded temporal component.
     */
    bool chainNeedsHost() const;
    /**
     * @brief The effective compute mode.
     * A temporal chain resolves to `Device` (its temporal factors are evaluated inline), or to
     * `Cached` when chainNeedsHost(). Otherwise motion dominates: a moving envelope cannot be
     * cached, so even an explicit `Cached` resolves to `Device`.
     * @return [ComputeMode] `Device` when a term moves, the slot is an inlinable temporal chain or
     * `compute device` was requested; otherwise `Cached`.
     */
    ComputeMode resolvedComputeMode() const;
    /**
     * @brief Rewrites an impossible compute mode on the object and warns once.
     * An explicit `cached` on an inlinable temporal chain or on a moving envelope becomes
     * `device`; an explicit `device` on a host-refreshed chain (chainNeedsHost()) becomes
     * `cached`. The rewrites are idempotent, so a second call never re-warns; the GUI
     * preview rebuilds pass `warn = false`.
     * @param[in] slot [const std::string&] Slot name used in the warning; may be empty.
     * @param[in] warn [bool] Print one warning naming @p slot.
     * @note A no-op otherwise, so repeated calls never re-warn.
     */
    void normalizeComputeMode( const std::string& slot = std::string(), bool warn = true );
    /**
     * @brief Number of CLI parameters a movement kind takes.
     * @param[in] kind [Move] Movement kind.
     * @return [int] Parameter count: 0 for None and Custom, 1 for Rotate, 2 for Linear and Orbit, 3 for Oscillate.
     */
    static int moveArity( Move kind );

    /**
     * @brief Compute the minimal layer (buffer) assignment from the added terms.
     * Call once after the last addSpacial/addTemporal. Additive terms sharing an identical
     * spatial profile collapse into one layer, and additive layers sharing an identical
     * temporal multiset merge. Non-additive terms never merge; each keeps its own layer.
     *
     * Pass 2 keys a layer on its temporal multiset AND on the movement of every term,
     * because a merged buffer is written once and then translated by a single move:
     * a static and a moving layer, or two layers moving differently, can never share
     * one. When any non-`add` operator is present the whole slot becomes one ordered
     * chain instead, classified as separable or temporal (see isSeparableChain()). A term dropped by a pass-1 collapse is remapped onto its layer's
     * kept term; the temporal arrays keep every component and only their term/layer
     * indices move. The compute mode is normalized at the end because this is the one
     * point every rebuild passes through, including rebuildEnvelope(), which does not
     * reach SystemParameters::validateInputs().
     * @param[in] name [const std::string&] Envelope slot for the transparency log; may be empty.
     * @param[in] log [bool] false suppresses the log for high-frequency GUI preview rebuilds.
     */
    void finalizeLayers( const std::string& name = std::string(), bool log = true );

    /**
     * @brief Grid geometry passed to `calculate()`.
     * @note A refinement level is evaluated through the cell map: `cell_gx` / `cell_gy` give every buffer cell its global
     * cell on level `level` (`-1` for a cell no zone uses, which is written as zero), and `L_x`, `L_y`, `dx`, `dy`, `grid_N_c`
     * and `grid_N_r` stay those of the base grid. The cell centre `-L/2 - dx/2 + (g + 1/2) dx / 2^level` is expressed as the
     * fractional base node index `(g + 1/2) / 2^level - 1/2`; a file-loaded term is sampled there bilinearly.
     */
    struct Dimensions {
        Type::uint32 N_c, N_r;             ///< Buffer dimensions (columns, rows).
        PHOENIX::Type::real L_x, L_y, dx, dy; ///< System size and spacing of the base grid.
        const std::int32_t* cell_gx = nullptr; ///< Per buffer cell (`row * N_c + col`): global column on level `level`, `-1` when unused; null evaluates on the base grid itself.
        const std::int32_t* cell_gy = nullptr; ///< Per buffer cell: global row on level `level`, `-1` when unused.
        int level = 0;                         ///< Refinement level of the cell map.
        Type::uint32 grid_N_c = 0, grid_N_r = 0; ///< Columns and rows of the base grid (loaded matrices, `local` coordinates); 0 means the buffer dimensions.
        /**
         * @brief Construct from geometry.
         * @param[in] N_c [Type::uint32] Grid columns.
         * @param[in] N_r [Type::uint32] Grid rows.
         * @param[in] L_x [PHOENIX::Type::real] System size in x [mum].
         * @param[in] L_y [PHOENIX::Type::real] System size in y [mum].
         * @param[in] dx [PHOENIX::Type::real] Grid spacing in x [mum].
         * @param[in] dy [PHOENIX::Type::real] Grid spacing in y [mum].
         */
        Dimensions( Type::uint32 N_c, Type::uint32 N_r, PHOENIX::Type::real L_x, PHOENIX::Type::real L_y, PHOENIX::Type::real dx, PHOENIX::Type::real dy ) : N_c( N_c ), N_r( N_r ), L_x( L_x ), L_y( L_y ), dx( dx ), dy( dy ) {
        }
    };

    /**
     * @brief Evaluates the envelope into a real buffer, discarding the imaginary part.
     * @param[in,out] buffer [PHOENIX::Type::real*] Buffer of N_c * N_r values in row-major order; receives the real part of the evaluation.
     * @param[in] group [const int] Layer index to evaluate; a negative value evaluates every layer.
     * @param[in] dim [Dimensions] Grid geometry.
     * @param[in] default_value_if_no_mask [PHOENIX::Type::real] Value written where no component contributes.
     * @param[in] clear [bool] Controls multi-slot stacking: the first slot that writes a matrix clears
     * it and applies @p default_value_if_no_mask when no component matches; later slots
     * accumulate onto the existing contents and never write the default.
     * @param[in] t [PHOENIX::Type::real] Simulation time [ps] for moving terms and a temporal chain's factors.
     * @param[in] fold_temporal [bool] false evaluates a temporal chain with every temporal factor set to 1,
     * the form initial conditions and FFT masks use; ignored for any other envelope.
     */
    void calculate( PHOENIX::Type::real* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true, PHOENIX::Type::real t = 0.0, bool fold_temporal = true );
    /**
     * @brief Evaluates the envelope into a complex buffer.
     * The first term written into a zeroed buffer seeds the accumulator with its own
     * contribution instead of combining with zero, so multiply/adaptive/complex always
     * have a defined left operand; the seed index is precomputed once, since term order
     * does not vary per pixel. On a stacking pass (`clear == false`) the previous
     * slot's value is the left operand and the term combines normally. A temporal chain
     * folds each term's temporal factor (the product of its components at @p t) into the
     * term, so `replace`/`multiply` apply `B(t)` itself; a separable chain yields only its
     * spatial part `S`, its temporal factor being supplied by updateTemporal(). `ring` multiplies by r^2, which keeps the historical r^2/2 factor on the
     * default Gaussian.
     * @param[in,out] buffer [PHOENIX::Type::complex*] Buffer of N_c * N_r values in row-major order that receives the evaluation.
     * @param[in] group [const int] Layer index to evaluate; a negative value evaluates every layer.
     * @param[in] dim [Dimensions] Grid geometry.
     * @param[in] default_value_if_no_mask [PHOENIX::Type::real] Value written where no component contributes.
     * @param[in] clear [bool] true to zero the buffer first; false to accumulate onto the existing contents.
     * @param[in] t [PHOENIX::Type::real] Simulation time [ps] for moving terms and a temporal chain's factors.
     * @param[in] fold_temporal [bool] false evaluates a temporal chain with every temporal factor set to 1,
     * the form initial conditions and FFT masks use; ignored for any other envelope.
     */
    void calculate( PHOENIX::Type::complex* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true, PHOENIX::Type::real t = 0.0, bool fold_temporal = true );

    /**
     * @brief Sums every layer's temporal components into temporal_envelope.
     * A separable chain writes its single factor `T(t)` (the product of the components in
     * `chain_factor_`) instead. A temporal chain folds its temporal factors into the terms
     * (in calculate() or the inline helper), so the kernel sees a unit weight.
     * @param[in] t [const PHOENIX::Type::real] Simulation time [ps] at which the temporal components are evaluated.
     */
    void updateTemporal( const PHOENIX::Type::real t );

    /**
     * @brief Load the cached spatial/temporal components through a file handler.
     * Templated to avoid a circular dependency on the FileHandler type.
     * @tparam FH File handler type providing loadListFromFile() and loadMatrixFromFile().
     * @param[in,out] filehandler [FH&] File handler used to read the cached files.
     * @param[in] dim [const Dimensions&] Grid geometry that sizes the cache buffers.
     * @throws std::runtime_error when a time-loaded temporal file does not have exactly three columns.
     */
    template <class FH>
    void prepareCache( FH& filehandler, const Dimensions& dim ) {
        temporal_time_points = std::vector<std::vector<std::vector<PHOENIX::Type::real>>>( load_path_temporal.size() );
        for ( int c = 0; c < load_path_temporal.size(); c++ ) {
            if ( load_path_temporal[c] == "" ) {
                continue;
            }
            temporal_time_points[c] = filehandler.loadListFromFile( load_path_temporal[c], "temporal" );
            if ( temporal_time_points[c].size() != 3 ) {
                throw std::runtime_error(
                    "Temporal envelope file '" + load_path_temporal[c] + "' must have exactly 3 columns: t real imag "
                    "(time, real part, imaginary part); found " + std::to_string( temporal_time_points[c].size() )
                    + " column(s). A time-loaded drive needs all three columns." );
            }
        }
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
    /**
     * @brief Load caches through `filehandler`, then evaluate into `buffer`.
     * @tparam FH File handler type providing loadListFromFile() and loadMatrixFromFile().
     * @tparam T Buffer element type: PHOENIX::Type::real or PHOENIX::Type::complex.
     * @param[in,out] filehandler [FH&] File handler used to read the cached files.
     * @param[in,out] buffer [T*] Buffer of N_c * N_r values that receives the evaluation.
     * @param[in] group [const int] Layer index to evaluate; a negative value evaluates every layer.
     * @param[in] dim [Dimensions] Grid geometry.
     * @param[in] default_value_if_no_mask [PHOENIX::Type::real] Value written where no component contributes.
     * @param[in] clear [bool] true to zero the buffer first; false to accumulate onto the existing contents.
     * @param[in] t [PHOENIX::Type::real] Simulation time [ps] for moving terms and a temporal chain's factors.
     * @param[in] fold_temporal [bool] false evaluates a temporal chain with every temporal factor set to 1.
     */
    template <class FH, typename T>
    void calculate( FH& filehandler, T* buffer, const int group, Dimensions dim, PHOENIX::Type::real default_value_if_no_mask = 0.0, bool clear = true, PHOENIX::Type::real t = 0.0, bool fold_temporal = true ) {
        prepareCache( filehandler, dim );
        calculate( buffer, group, dim, default_value_if_no_mask, clear, t, fold_temporal );
    }

    /**
     * @brief True when `key` names a known temporal profile.
     * @param[in] key [const std::string&] Temporal profile keyword.
     * @return [bool] true when the keyword is a known temporal profile.
     */
    bool readInTemporal( const std::string& key ) {
        return TemporalFromString.find( key ) != TemporalFromString.end();
    }

    /**
     * @brief Builds one slot's envelope from its `--<key>` argument block.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     * @param[in] key [const std::string&] Slot name, without dashes.
     * @param[in] time [const bool] Whether `time` clauses are accepted.
     * @return [Envelope] The finalized envelope.
     * @throws std::runtime_error When a token other than a keyword follows the behaviour.
     */
    static Envelope fromCommandlineArguments( int argc, char** argv, const std::string& key, const bool time );
    /**
     * @brief Build an envelope from `all_keys` present in argv.
     * A spatial `add` may be followed by zero or more `time` clauses, all attached to
     * that term; they are consumed inside the keyword loop. Only the `load <file>` form
     * reads its `time` clauses in the outer temporal block. Movement parameters are read in CLI
     * order with per-kind units (linear in mum/ps, orbit as radius and 1/ps, rotate as
     * 1/ps). A term without a `time` clause gets one `constant` component, and the
     * result is finalized before it is returned.
     * @param[in] argc [int] Argument count.
     * @param[in,out] argv [char**] Argument vector.
     * @param[in] all_keys [const std::vector<std::string>&] Flag names, without dashes, whose blocks are read.
     * @param[in] time [const bool] Whether `time` clauses are accepted.
     * @throws std::runtime_error When a token other than a keyword follows the behaviour, or a temporal clause is invalid.
     * @return [Envelope] The finalized envelope.
     */
    static Envelope fromCommandlineArguments( int argc, char** argv, const std::vector<std::string>& all_keys, const bool time );

    /**
     * @brief Set the unit table used to parse suffixed envelope quantities
     *        (width/pos/momenta/time). nullptr (the default) parses plain numbers
     *        only, which is what unit tests and non-unit callers want.
     * @param[in] units [const Units::UnitSystem*] Unit table, or nullptr to parse plain numbers; the table must outlive later parsing.
     */
    static void setUnitSystem( const Units::UnitSystem* units );
    /**
     * @brief Read a numeric envelope argument, honouring a unit suffix when a table is set.
     * Without a table, or when @p unitExpr is not a known unit, the token is read as
     * a plain number; a failed quantity conversion is reported and falls back to the
     * same plain parse.
     * @param[in,out] argv [char**] Argument vector; the value token is read from `argv[index]`.
     * @param[in] argc [int] Argument count.
     * @param[in] name [const std::string&] Argument name used in error and conversion messages.
     * @param[in,out] index [int&] Index of the value token; advanced past the token read.
     * @param[in] unitExpr [const char*] Unit expression the result is expressed in, e.g. "mum" or "1/ps".
     * @return [Type::real] Value in the unit given by @p unitExpr.
     */
    static Type::real readQuantity( char** argv, int argc, const std::string& name, int& index, const char* unitExpr );

    /**
     * @brief Human-readable dump of the layers and their components.
     * @return [std::string] Multi-line text listing each layer and its components.
     */
    std::string toString() const;
    /**
     * @brief Serializes the envelope back to the CLI grammar.
     * The slot-level `compute` keywords are emitted once, on the first parametric
     * term, because a file-loaded term cannot carry them. Temporal components are
     * emitted as explicit `time` clauses, constants included, so a term carrying both
     * a constant and a shaped component round-trips.
     * Paths and formulas are quoted so the text survives tokenizing. To write one envelope that
     * applies to several slots, pass the slots joined with `+` as @p key.
     * @param[in] key [const std::string&] Slot name, without dashes; `a+b` for a clause shared by two slots.
     * @param[in] envelope_grammar [bool] Selects the namespaced `--envelope <slot> ...` spelling
     * instead of the internal `--<slot> ...` form used where a runstring is fed straight back
     * into Envelope::fromCommandlineArguments.
     * @return [std::string] CLI text that fromCommandlineArguments() parses back into an equal envelope.
     */
    std::string toRunstring( const std::string& key, bool envelope_grammar = false ) const;

   private:
    int layer_count_ = 0; ///< Number of layers (buffers); maintained by addSpacial and finalizeLayers().
    bool chain_ = false; ///< One ordered operator chain, set by finalizeLayers() when any non-add behaviour is present.
    bool separable_ = false; ///< The chain factors into `S(x) * T(t)`; set by finalizeLayers().
    std::vector<int> chain_factor_; ///< Temporal components whose product is a separable chain's `T(t)`; empty means `T = 1`.

    /**
     * @brief Value of temporal component @p j at time @p t, as updateTemporal() computes it.
     * A loaded drive is linearly interpolated between its cached points and held at
     * the last value beyond the final point; prepareCache() guarantees the three
     * `t real imag` columns exist.
     * @param[in] j [int] Index of the temporal component.
     * @param[in] t [Type::real] Time [ps].
     * @return [Type::complex] Complex amplitude of the component at time @p t.
     */
    Type::complex temporalComponentValue( int j, Type::real t ) const;

    static const Units::UnitSystem* s_units_; ///< Unit table for readQuantity() (nullptr = parse plain numbers).
};

template <typename T>
/**
 * @brief Bitwise OR for the envelope flag enums.
 * @tparam T Flag enum type; restricted to Envelope::Behavior, EnvType and Temporal.
 * @param[in] lhs [T] Left operand.
 * @param[in] rhs [T] Right operand.
 * @return [std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), T>::type] Bitwise OR of the two flags, as type T.
 */
typename std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), T>::type operator|( T lhs, T rhs ) {
    using underlying_type = typename std::underlying_type<T>::type;
    return static_cast<T>( static_cast<underlying_type>( lhs ) | static_cast<underlying_type>( rhs ) );
}

template <typename T>
/**
 * @brief Bitwise AND for the envelope flag enums.
 * @tparam T Flag enum type; restricted to Envelope::Behavior, EnvType and Temporal.
 * @param[in] lhs [T] Left operand.
 * @param[in] rhs [T] Right operand.
 * @return [std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), bool>::type] A boolean, because `&` is not otherwise needed for enums.
 */
typename std::enable_if<std::is_enum<T>::value && ( std::is_same<T, Envelope::Behavior>::value || std::is_same<T, Envelope::EnvType>::value || std::is_same<T, Envelope::Temporal>::value ), bool>::type operator&( T lhs, T rhs ) {
    using underlying_type = typename std::underlying_type<T>::type;
    return std::has_single_bit<underlying_type>( static_cast<underlying_type>( lhs ) & static_cast<underlying_type>( rhs ) );
}

/**
 * @brief Complex Gaussian oscillator `exp(-(t-t0)^2/(2 sigma^2) + i freq (t-t0))`.
 * @param[in] t [Type::real] Time [ps].
 * @param[in] t0 [Type::real] Centre time [ps].
 * @param[in] sigma [Type::real] Width in time [ps].
 * @param[in] freq [Type::real] Oscillation frequency [1/ps].
 * @return [Type::complex] Complex value of the oscillator at time @p t.
 */
static inline Type::complex gaussian_complex_oscillator( Type::real t, Type::real t0, Type::real sigma, Type::real freq ) {
    return Math::exp( -Type::complex( ( t - t0 ) * ( t - t0 ) / ( Type::real( 2.0 ) * sigma * sigma ), freq * ( t - t0 ) ) );
}
/**
 * @brief Real Gaussian oscillator.
 * @param[in] t [Type::real] Time [ps].
 * @param[in] t0 [Type::real] Centre time [ps].
 * @param[in] sigma [Type::real] Width in time [ps].
 * @param[in] freq [Type::real] Oscillation frequency [1/ps].
 * @return [Type::real] Real value in [0, 1] of the oscillator at time @p t.
 */
static inline Type::real gaussian_oscillator( Type::real t, Type::real t0, Type::real sigma, Type::real freq ) {
    const auto p = ( t - t0 ) / sigma;
    return std::exp( -0.5 * p * p ) * ( 1.0 + std::cos( freq * ( t - t0 ) ) ) / 2.0;
}
/**
 * @brief Gaussian envelope with a tunable power.
 * @param[in] t [Type::real] Time [ps].
 * @param[in] t0 [Type::real] Centre time [ps].
 * @param[in] sigma [Type::real] Width in time [ps].
 * @param[in] power [Type::real] Exponent applied to the squared normalized time offset.
 * @return [Type::real] Gaussian value in (0, 1] at time @p t.
 */
static inline Type::real gaussian_envelope( Type::real t, Type::real t0, Type::real sigma, Type::real power ) {
    const auto p = ( t - t0 ) / sigma;
    return std::exp( -0.5 * std::pow( p * p, power ) );
}

/**
 * @brief The centre offset and rotation angle a movement kind produces at time @p t.
 * @note Shared by the host `Envelope::calculate` and mirrored exactly by the emitted Slang
 * envelope helper, so the cached matrix and the inlined computation can never disagree.
 */
struct EnvelopeMoveState {
    Type::real offset_x = 0.0; ///< centre x offset.
    Type::real offset_y = 0.0; ///< centre y offset.
    Type::real angle = 0.0;    ///< rotation of the relative field (radians).
};

/**
 * @brief Evaluate a movement kind (+ parameters) at time `t`.
 * @param[in] kind [Envelope::Move] Movement kind.
 * @param[in] p1 [Type::real] First movement parameter; the per-kind meaning is documented on Envelope::Move.
 * @param[in] p2 [Type::real] Second movement parameter.
 * @param[in] p3 [Type::real] Third movement parameter.
 * @param[in] t [Type::real] Time [ps].
 * @return [EnvelopeMoveState] Centre offset and rotation angle at time @p t; zero for None and Custom.
 */
static inline EnvelopeMoveState evaluateEnvelopeMove( Envelope::Move kind, Type::real p1, Type::real p2,
                                                      Type::real p3, Type::real, Type::real t ) {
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

/**
 * @brief Number of parameters a movement kind takes on the CLI.
 * @param[in] kind [Envelope::Move] Movement kind.
 * @return [int] Number of parameters of the kind.
 */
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
 * @brief Linear interpolation of a custom move's flat `t,x,y` triples at time @p t.
 * @param[in] pts [const std::vector<Type::real>&] Flat `t,x,y` triples [ps, mum, mum], ordered by increasing time.
 * @param[in] t [Type::real] Time [ps].
 * @param[in,out] out_x [Type::real&] Receives the x offset [mum].
 * @param[in,out] out_y [Type::real&] Receives the y offset [mum].
 * @note Clamps to the first point before the first time and to the last point after the last,
 * so the envelope is static outside the defined range; an empty or malformed list yields no
 * offset. Mirrored exactly by the emitted Slang.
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

}
