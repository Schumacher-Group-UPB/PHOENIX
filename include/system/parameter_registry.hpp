#pragma once

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <optional>
#include <sstream>
#include <string>
#include <variant>
#include <vector>
#include "system/system_parameters.hpp"
#include "misc/commandline_io.hpp"
#include "backend/backend.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace PHOENIX {

enum class ParamCategory { Time, Physics, Solver, Output, Misc };
enum class ParamType { Real, Int, Bool, String };

// A registry parameter value. Typed so a single descriptor can drive editing,
// config loading, and timeline replay regardless of the underlying member type.
using ParamValue = std::variant<Type::real, int, bool, std::string>;

// Human-readable category section header.
inline const char* categoryTitle( ParamCategory c ) {
    switch ( c ) {
        case ParamCategory::Time:    return "Time Control";
        case ParamCategory::Physics: return "Physics";
        case ParamCategory::Solver:  return "Solver";
        case ParamCategory::Output:  return "Output";
        case ParamCategory::Misc:    return "Misc";
    }
    return "Misc";
}

// Human-readable type label (used in --help output).
inline const char* paramTypeName( ParamType t ) {
    switch ( t ) {
        case ParamType::Real:   return "<real>";
        case ParamType::Int:    return "<int>";
        case ParamType::Bool:   return "<flag>";
        case ParamType::String: return "<string>";
    }
    return "";
}

// Deserialize a CLI/timeline value string into a typed ParamValue.
inline ParamValue parseParamValue( ParamType type, const std::string& s ) {
    switch ( type ) {
        case ParamType::Real:   return ParamValue{ (Type::real)std::strtod( s.c_str(), nullptr ) };
        case ParamType::Int:    return ParamValue{ (int)std::strtol( s.c_str(), nullptr, 10 ) };
        case ParamType::Bool: {
            std::string t = s;
            for ( auto& c : t ) c = (char)std::tolower( (unsigned char)c );
            if ( t == "true" || t == "1" || t == "yes" || t == "on" )  return ParamValue{ true };
            if ( t == "false" || t == "0" || t == "no" || t == "off" ) return ParamValue{ false };
            return ParamValue{ std::strtol( s.c_str(), nullptr, 10 ) != 0 };
        }
        case ParamType::String: return ParamValue{ s };
    }
    return ParamValue{ std::string{} };
}

// Serialize a ParamValue into a stable string (timeline events, config export).
inline std::string paramValueToString( const ParamValue& v ) {
    if ( const auto* r = std::get_if<Type::real>( &v ) )    return std::to_string( (double)*r );
    if ( const auto* i = std::get_if<int>( &v ) )           return std::to_string( *i );
    if ( const auto* b = std::get_if<bool>( &v ) )          return *b ? "true" : "false";
    if ( const auto* s = std::get_if<std::string>( &v ) )   return *s;
    return "";
}

// ---- Composite-value codecs (dt_schedule, output_keys) ----

inline std::string encodeDtSchedule( const std::vector<std::pair<Type::real, Type::real>>& sched ) {
    std::ostringstream oss;
    for ( size_t i = 0; i < sched.size(); ++i ) {
        if ( i ) oss << ';';
        oss << (double)sched[i].first << ',' << (double)sched[i].second;
    }
    return oss.str();
}

inline std::vector<std::pair<Type::real, Type::real>> decodeDtSchedule( const std::string& s ) {
    std::vector<std::pair<Type::real, Type::real>> out;
    std::istringstream iss( s );
    std::string entry;
    while ( std::getline( iss, entry, ';' ) ) {
        const auto comma = entry.find( ',' );
        if ( comma == std::string::npos ) continue;
        out.emplace_back( (Type::real)std::strtod( entry.substr( 0, comma ).c_str(), nullptr ),
                          (Type::real)std::strtod( entry.substr( comma + 1 ).c_str(), nullptr ) );
    }
    return out;
}

inline std::vector<std::string> splitComma( const std::string& s ) {
    std::vector<std::string> out;
    std::string token;
    std::istringstream iss( s );
    while ( std::getline( iss, token, ',' ) )
        if ( !token.empty() ) out.push_back( token );
    return out;
}

inline std::string joinComma( const std::vector<std::string>& v ) {
    std::ostringstream oss;
    for ( size_t i = 0; i < v.size(); ++i ) {
        if ( i ) oss << ',';
        oss << v[i];
    }
    return oss.str();
}

struct ParameterDescriptor {
    const char* cli_key = nullptr;        // Canonical CLI key, e.g. "--gammaC"
    const char* display_name = nullptr;   // Human-readable label
    const char* tooltip = nullptr;        // Optional hover tooltip (nullptr = none)
    ParamCategory category = ParamCategory::Misc;
    ParamType type = ParamType::Real;
    bool runtime_updatable = false;       // Can change during a running simulation?

    // Single access path for live value: typed getter/setter on SystemParameters.
    // NEVER bypass these (member-pointer writes would duplicate the apply logic).
    std::function<ParamValue( SystemParameters& )> get;
    std::function<void( SystemParameters&, const ParamValue& )> set;

    // Restart-required parameters are still editable but never applied live; the
    // GUI shows a "requires restart" prompt instead (e.g. iterator, cuda_device).
    bool requires_restart = false;
    bool is_flag = false;                 // CLI arg carries no value (e.g. -adaptive)
    bool multi_value = false;             // CLI arg consumes several tokens (rkvdt, historyMatrix, ...) — skipped by config load
    bool gpu_only = false;                // Only meaningful in GPU builds (block_size, cuda_device)
    bool cpu_only = false;                // Only meaningful in CPU builds (omp_max_threads)

    // Optional validation metadata. A value is invalid when it falls outside
    // [min, max]; step is reserved for future spinner widgets.
    std::optional<Type::real> min;
    std::optional<Type::real> max;
    Type::real step = 0;
    const char* choices = nullptr;        // "v1 v2 ..." enum for Int editors (rendered as combo)

    const char* aliases = nullptr;

    // Read-only display annotation: raw real field of KernelParameters captured
    // by snapshots (snapshot-preview table). Never used for editing — KernelParameters
    // stays a plain POD handed to the kernels; live edits go through get/set.
    Type::real SystemParameters::KernelParameters::*kernel_member = nullptr;

    // True when this parameter is reachable from the CLI (listed in --help).
    // False for GUI-only composite keys whose real CLI form is a multi-value
    // arg (e.g. history-matrix sub-fields are set via --historyMatrix).
    bool cli_arg = true;

    // Render Bool params as an ON/OFF toggle switch instead of a checkbox.
    bool use_toggle = false;
};

// Convenience accessor factories so the table below stays compact. The
// lambdas capture the member pointer and route through the typed ParamValue.
namespace detail {
using K = SystemParameters::KernelParameters;

inline auto getK( Type::real K::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.p.*m }; }; }
inline auto setK( Type::real K::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.p.*m = std::get<Type::real>( v ); }; }
inline auto getS( Type::real SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setS( Type::real SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<Type::real>( v ); }; }
inline auto getU( Type::uint32 SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ (int)( s.*m ) }; }; }
inline auto setU( Type::uint32 SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = (Type::uint32)std::get<int>( v ); }; }
inline auto getI( int SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setI( int SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<int>( v ); }; }
inline auto getB( bool SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setB( bool SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<bool>( v ); }; }
inline auto getSt( std::string SystemParameters::*m ) { return [m]( SystemParameters& s ) { return ParamValue{ s.*m }; }; }
inline auto setSt( std::string SystemParameters::*m ) { return [m]( SystemParameters& s, const ParamValue& v ) { s.*m = std::get<std::string>( v ); }; }
} // namespace detail

namespace ParameterRegistry {

inline const std::vector<ParameterDescriptor>& all() {
    using K = SystemParameters::KernelParameters;
    using S = SystemParameters;
    using namespace detail;

    static const std::vector<ParameterDescriptor> registry = {

        // ---- Time Control ----
        { "--tstep", "dt",
          "Fixed timestep [ps]",
          ParamCategory::Time, ParamType::Real, true,
          getK( &K::dt ), setK( &K::dt ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          "dt", &K::dt },

        { "--tmax", "t_max",
          "Maximum simulation time [ps]",
          ParamCategory::Time, ParamType::Real, true,
          getS( &S::t_max ), setS( &S::t_max ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          "tend", nullptr },

        { "--outEvery", "Output every",
          "How often output matrices are written [ps]",
          ParamCategory::Time, ParamType::Real, true,
          getS( &S::output_every ), setS( &S::output_every ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--fftEvery", "FFT every",
          "How often FFT-based normalisation is applied [ps]",
          ParamCategory::Time, ParamType::Real, true,
          getS( &S::fft_every ), setS( &S::fft_every ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--rkvdt", "dt_min",
          "Minimum adaptive timestep",
          ParamCategory::Time, ParamType::Real, true,
          getS( &S::dt_min ), setS( &S::dt_min ),
          false, false, true, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--rkvdt", "dt_max",
          "Maximum adaptive timestep",
          ParamCategory::Time, ParamType::Real, true,
          getS( &S::dt_max ), setS( &S::dt_max ),
          false, false, true, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--tol", "Tolerance",
          "Adaptive timestepping tolerance",
          ParamCategory::Time, ParamType::Real, true,
          getS( &S::tolerance ), setS( &S::tolerance ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--dt-adaptive", "dt schedule",
          "Pseudo-adaptive dt schedule (trigger time ps -> dt ps). Edits apply from the next trigger time >= current t.",
          ParamCategory::Time, ParamType::String, true,
          []( S& s ) { return ParamValue{ encodeDtSchedule( s.dt_schedule ) }; },
          []( S& s, const ParamValue& v ) { s.dt_schedule = decodeDtSchedule( std::get<std::string>( v ) ); },
          false, false, true, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        // ---- Physics ----
        { "--gammaC", "Gamma C (\xce\xb3_c)",
          "Polariton decay rate [ps\xE2\x81\xBB\xC2\xB9], must be \xE2\x89\xA5 0",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::gamma_c ), setK( &K::gamma_c ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          "gamma_C gammac gamma_c", &K::gamma_c },

        { "--gammaR", "Gamma R (\xce\xb3_r)",
          "Reservoir decay rate [ps\xE2\x81\xBB\xC2\xB9], must be \xE2\x89\xA5 0",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::gamma_r ), setK( &K::gamma_r ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          "gamma_R gammar gamma_r", &K::gamma_r },

        { "--gc", "g_c",
          "Polariton-polariton interaction strength [ps\xE2\x81\xBB\xC2\xB9 \xCE\xBCm\xC2\xB2], can be negative",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::g_c ), setK( &K::g_c ),
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "g_c", &K::g_c },

        { "--gr", "g_r",
          "Polariton-reservoir interaction strength [ps\xE2\x81\xBB\xC2\xB9 \xCE\xBCm\xC2\xB2]",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::g_r ), setK( &K::g_r ),
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "g_r", &K::g_r },

        { "--R", "R",
          "Stimulated scattering rate from reservoir to polariton mode [ps\xE2\x81\xBB\xC2\xB9 \xCE\xBCm\xC2\xB2]",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::R ), setK( &K::R ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          "R", &K::R },

        { "--g_pm", "g_pm",
          "TE-TM cross-polarisation coupling (only active in twin mode)",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::g_pm ), setK( &K::g_pm ),
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "gpm g_PM", &K::g_pm },

        { "--deltaLT", "delta_LT",
          "TE-TM energy splitting [meV] (only active in twin mode)",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::delta_LT ), setK( &K::delta_LT ),
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "delta_LT deltalt dlt", &K::delta_LT },

        { "--meff", "m_eff",
          "Effective mass ratio relative to free exciton-polariton mass (1 = standard), must be \xE2\x89\xA0 0",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::m_eff ), setK( &K::m_eff ),
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "m_eff", &K::m_eff },

        { "--dw", "Stochastic amplitude",
          "Amplitude of the stochastic noise term added at each timestep; 0 = no noise. CLI also accepts a distribution keyword after the amplitude: --dw AMP [random|gauss|perlin] [corrLength].",
          ParamCategory::Physics, ParamType::Real, true,
          getK( &K::stochastic_amplitude ), setK( &K::stochastic_amplitude ),
          false, false, true, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          "dw", &K::stochastic_amplitude },

        // ---- Solver ----
        { "--iterator", "Iterator",
          "Time-stepping solver (change requires restart)",
          ParamCategory::Solver, ParamType::String, true,
          getSt( &S::iterator ), setSt( &S::iterator ),
          true, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "-adaptive", "Adaptive timestep",
          "Use error-controlled variable timestep (only with adaptive solvers)",
          ParamCategory::Solver, ParamType::Bool, true,
          getB( &S::use_adaptive_timestep ), setB( &S::use_adaptive_timestep ),
          false, true, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "adaptiveTimestep", nullptr },

        { "--seed", "Random seed",
          "Seed of the noise RNG. Changing it re-seeds the generator immediately; initial-state noise is NOT re-applied.",
          ParamCategory::Solver, ParamType::Int, true,
          getU( &S::random_seed ), setU( &S::random_seed ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--rngEngine", "RNG engine",
          "Stochastic noise engine: 'philox' (counter-based, cross-backend reproducible, default) or 'curand' (native CUDA, legacy stream). Switching restarts the noise stream from the current seed; initial-state noise is NOT re-applied.",
          ParamCategory::Solver, ParamType::String, true,
          getSt( &S::rng_engine ),
          []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              if ( e != "philox" && e != "curand" ) {
                  std::cout << CLIO::prettyPrint( "Unknown RNG engine '" + e + "' (expected 'philox' or 'curand'); falling back to 'philox'.", CLIO::Control::Error ) << std::endl;
                  s.rng_engine = "philox";
              } else {
                  s.rng_engine = e;
              }
          },
          false, false, false, true, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--noiseType", "Noise type",
          "Distribution of the stochastic noise: 'gauss' (Gaussian, default), 'random' (uniform), or 'perlin' (spatially correlated Gaussian).",
          ParamCategory::Solver, ParamType::String, true,
          getSt( &S::noise_type ),
          []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              if ( e == "random" || e == "gauss" || e == "perlin" ) {
                  s.noise_type = e;
              } else {
                  std::cout << CLIO::prettyPrint( "Unknown noise type '" + e + "' (expected 'random', 'gauss' or 'perlin'); falling back to 'gauss'.", CLIO::Control::Error ) << std::endl;
                  s.noise_type = "gauss";
              }
          },
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--noiseCorrLength", "Correlation length",
          "Correlation length of the perlin noise in physical units (only used when noise type = perlin).",
          ParamCategory::Solver, ParamType::Real, true,
          getS( &S::noise_correlation_length ), setS( &S::noise_correlation_length ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--blocksize", "Block size",
          "CUDA kernel block size (GPU builds only)",
          ParamCategory::Solver, ParamType::Int, true,
          getU( &S::block_size ), setU( &S::block_size ),
          false, false, false, true, false,
          Type::real( 1 ), Type::real( 1024 ), Type::real( 0 ), "32 64 128 256 512 1024",
          nullptr, nullptr },

        { "--threads", "OMP threads",
          "OpenMP thread count (CPU builds only)",
          ParamCategory::Solver, ParamType::Int, true,
          getU( &S::omp_max_threads ),
          []( S& s, const ParamValue& v ) {
              s.omp_max_threads = (Type::uint32)std::get<int>( v );
#ifdef _OPENMP
              omp_set_num_threads( (int)s.omp_max_threads );
#endif
          },
          false, false, false, false, true,
          Type::real( 1 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--gpu", "CUDA device",
          "CUDA device index (change requires restart)",
          ParamCategory::Solver, ParamType::Int, true,
          getI( &S::cuda_device ), setI( &S::cuda_device ),
          true, false, false, true, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--backend", "Backend",
          "Compute backend (compile-time activated, runtime-selected per D-34). Only 'cuda' is compiled in today; more backends land with the Vulkan phase.",
          ParamCategory::Solver, ParamType::String, true,
          getSt( &S::backend ),
          []( S& s, const ParamValue& v ) {
              const std::string e = std::get<std::string>( v );
              if ( BackendRegistry::isAvailable( e ) ) {
                  s.backend = e;
              } else {
                  std::cout << CLIO::prettyPrint( "Unknown/disabled backend '" + e + "' (available: " + BackendRegistry::availableNames() + "); falling back to '" + BackendRegistry::defaultBackend().name + "'.", CLIO::Control::Error ) << std::endl;
                  s.backend = BackendRegistry::defaultBackend().name;
              }
          },
          true, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--imagTime", "Imag time amplitude",
          "Amplitude of the imaginary-time propagation applied each step",
          ParamCategory::Solver, ParamType::Real, true,
          getS( &S::imag_time_amplitude ), setS( &S::imag_time_amplitude ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "-bake", "Bake kernel parameters",
          "Bake the physics constants into the JIT kernels at codegen (all scalars except t/dt/t_max). Parameter edits then recompile the kernels; off = vector-loads (edits need no recompile).",
          ParamCategory::Solver, ParamType::Bool, true,
          getB( &S::bake_parameters ), setB( &S::bake_parameters ),
          false, true, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        // ---- Output ----
        { "--output", "Output keys",
          "Comma-separated matrix/scalar outputs written each output step",
          ParamCategory::Output, ParamType::String, true,
          []( S& s ) { return ParamValue{ joinComma( s.output_keys ) }; },
          []( S& s, const ParamValue& v ) { s.output_keys = splitComma( std::get<std::string>( v ) ); },
          false, false, false, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          "output fileoutput FO", nullptr },

        { "--historyMatrix", "Output history matrix",
          "Write history matrices (region below) each history interval [ps]",
          ParamCategory::Output, ParamType::Bool, true,
          getB( &S::do_output_history_matrix ), setB( &S::do_output_history_matrix ),
          false, false, true, false, false,
          std::nullopt, std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, true, true }, // cli_arg, use_toggle

        { "--historyStartTime", "History start time [ps]",
          "Only write history matrices after this simulation time",
          ParamCategory::Output, ParamType::Real, true,
          getS( &S::output_history_start_time ), setS( &S::output_history_start_time ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        { "--historyEndTime", "History end time [ps]",
          "Stop writing history matrices after this simulation time; 0 = until simulation end",
          ParamCategory::Output, ParamType::Real, true,
          getS( &S::output_history_end_time ), setS( &S::output_history_end_time ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--historyInterval", "History interval [ps]",
          "Write history matrices every this many ps; 0 = every N output steps (see 'History interval [steps]')",
          ParamCategory::Output, ParamType::Real, true,
          getS( &S::history_interval_ps ), setS( &S::history_interval_ps ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr },

        { "--historyEvery", "Output every N steps",
          "Write history matrices every N output steps (used when 'History interval [ps]' is 0)",
          ParamCategory::Output, ParamType::Int, true,
          getU( &S::output_history_matrix_every ), setU( &S::output_history_matrix_every ),
          false, false, false, false, false,
          Type::real( 1 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        { "--historySubsample", "Grid subsample [px]",
          "Write every N-th grid point inside the region (1 = full region)",
          ParamCategory::Output, ParamType::Int, true,
          getU( &S::history_matrix_output_increment ), setU( &S::history_matrix_output_increment ),
          false, false, false, false, false,
          Type::real( 1 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        { "--historyStartX", "History region X [px]",
          "History matrix region start column",
          ParamCategory::Output, ParamType::Int, true,
          getU( &S::history_matrix_start_x ), setU( &S::history_matrix_start_x ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        { "--historyStartY", "History region Y [px]",
          "History matrix region start row",
          ParamCategory::Output, ParamType::Int, true,
          getU( &S::history_matrix_start_y ), setU( &S::history_matrix_start_y ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        { "--historyEndX", "History region X end [px]",
          "History matrix region end column",
          ParamCategory::Output, ParamType::Int, true,
          getU( &S::history_matrix_end_x ), setU( &S::history_matrix_end_x ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        { "--historyEndY", "History region Y end [px]",
          "History matrix region end row",
          ParamCategory::Output, ParamType::Int, true,
          getU( &S::history_matrix_end_y ), setU( &S::history_matrix_end_y ),
          false, false, false, false, false,
          Type::real( 0 ), std::nullopt, Type::real( 0 ), nullptr,
          nullptr, nullptr, false },

        // ---- Structural (runtime_updatable = false) ----
        { "--N", "N",         nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--L", "L",         nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--subgrids", "subgrids", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--boundary", "boundary", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--pump", "pump",   nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--potential", "potential", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--pulse", "pulse", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--fftMask", "fftMask", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--initialState", "initialState", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--initState", "initState", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--initialReservoir", "initialReservoir", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "--initReservoir", "initReservoir", nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "-tetm", "-tetm",   nullptr, ParamCategory::Misc, ParamType::Real, false },
        { "-dense", "-dense", nullptr, ParamCategory::Misc, ParamType::Real, false },
    };

    return registry;
}

// Look up a descriptor by its canonical CLI key (first match).
inline const ParameterDescriptor* findParameter( const char* cli_key ) {
    if ( !cli_key ) return nullptr;
    for ( const auto& d : all() )
        if ( d.cli_key && std::strcmp( d.cli_key, cli_key ) == 0 ) return &d;
    return nullptr;
}

// Apply every registry parameter whose CLI key/alias is present in argv, via the
// descriptor setters (single source of truth for CLI parsing — used by startup
// init(), config load, and any argv-like source). Single-value args and flags
// are applied; multi-value args (--rkvdt, --historyMatrix, ...) are skipped and
// must be handled by the caller. `include_restart_required` is true at startup
// (iterator/device are set from the CLI) and false for live config loads.
inline int applyParametersFromArgv( SystemParameters& sys, int argc, char** argv,
                                    bool include_restart_required ) {
    int applied = 0;
    for ( const auto& d : all() ) {
        if ( !d.set || d.multi_value ) continue;
        if ( d.requires_restart && !include_restart_required ) continue;

        // Registry keys carry leading dashes; argv matching uses the bare name so
        // the prefix is applied exactly once ("--gammaC", single-dash flags).
        std::vector<std::string> keys;
        {
            std::string bare_k = d.cli_key ? d.cli_key : "";
            while ( !bare_k.empty() && bare_k[0] == '-' ) bare_k.erase( bare_k.begin() );
            keys.push_back( bare_k );
            if ( d.aliases ) {
                std::istringstream iss( d.aliases );
                std::string a;
                while ( iss >> a ) {
                    while ( !a.empty() && a[0] == '-' ) a.erase( a.begin() );
                    keys.push_back( a );
                }
            }
        }
        const std::string prefix = d.is_flag ? "-" : "--";
        const int idx = CLIO::findInArgv( keys, argc, argv, 0, prefix );
        if ( idx == -1 ) continue;

        if ( d.is_flag ) {
            d.set( sys, ParamValue{ true } );
        } else {
            if ( idx + 1 >= argc ) continue;
            try {
                d.set( sys, parseParamValue( d.type, argv[idx + 1] ) );
            } catch ( const std::exception& ) {
                continue; // unparseable value — leave the default in place
            }
        }
        ++applied;
    }
    return applied;
}

} // namespace ParameterRegistry

} // namespace PHOENIX
