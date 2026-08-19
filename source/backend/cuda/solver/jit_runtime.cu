// B234 subplan 15: JitRuntime implementation (include/backend/cuda/jit_runtime.hpp).
// Emits + compiles + caches the DSL physics/summation/SSFM kernels, materializes
// the per-kernel scalar buffers and owns the launch argument lists.

#include "backend/cuda/jit_runtime.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include "backend/cuda/buffer_cuda.hpp"
#include "backend/cuda/dispatcher_cuda.hpp"
#include "dsl/emitter.hpp"
#include "dsl/parser.hpp"
#include "dsl/summation_emitter.hpp"
#include "misc/bench_sink.hpp"
#include "misc/commandline_io.hpp"
#include "solver/solver.hpp"
#include "kernels_gen.hpp"

namespace PHOENIX {

namespace {

std::string unquote( std::string s ) {
    if ( s.size() >= 2 && s.front() == '"' && s.back() == '"' ) s = s.substr( 1, s.size() - 2 );
    return s;
}

// Deterministic 64-bit FNV-1a (used to derive a short, stable kernel entry name
// from the full cache key).
std::uint64_t fnv1a64( const std::string& s ) {
    std::uint64_t h = 14695981039346656037ull;
    for ( unsigned char c : s ) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

std::string hex64( std::uint64_t v ) {
    char buf[24];
    std::snprintf( buf, sizeof( buf ), "%016llx", static_cast<unsigned long long>( v ) );
    return buf;
}

// Identity of one launch's buffer set. A compiled kernel is SHARED across buffer
// sets (they have identical codegen), but its argument list is not: the arglist
// holds the device pointers themselves, so it must be cached per
// (kernel, subgrid, bindings) and never per (kernel, subgrid) alone.
//
// This is not hypothetical. `intermediateSumK`/`finalSumK` issue up to four sums
// per subgrid — wavefunction/reservoir x plus/minus — whose Keys differ only in
// the `stochastic`/`reservoir` flags. In twin mode the plus and minus
// wavefunction sums share a Key exactly; with the reservoir on, the wavefunction
// and reservoir sums do. Keying on the Key alone made the second launch silently
// reuse the first one's pointers, so `buffer_wavefunction_minus` (-tetm) and
// `buffer_reservoir_plus` (-dense) were never written and the next stage read
// uninitialized device memory as its input.
//
// MatrixBindings is a std::map, so iteration order — and therefore the hash — is
// deterministic across launches.
std::uint64_t bindingHash( const JitRuntime::MatrixBindings& m ) {
    std::uint64_t h = 14695981039346656037ull;
    const auto mix = [&h]( std::uint64_t v ) { h ^= v; h *= 1099511628211ull; };
    for ( const auto& [name, buf] : m ) {
        for ( unsigned char c : name ) mix( c );
        mix( static_cast<std::uint64_t>( reinterpret_cast<std::uintptr_t>( buf.data ) ) );
        mix( static_cast<std::uint64_t>( buf.count ) );
    }
    return h;
}

// Shortest-round-trip decimal literal for baked scalars (w, weights use the
// summation emitter's own 17-digit formatter). snprintf, not ostringstream:
// cacheKey() runs on the per-launch hot path in non-graph (benchmark/adaptive)
// mode.
std::string literal( double value ) {
    char buf[64];
    std::snprintf( buf, sizeof( buf ), "%.17g", value );
    return buf;
}

const char* familyName( JitRuntime::Family f ) {
    switch ( f ) {
        case JitRuntime::Family::Physics: return "gp_scalar";
        case JitRuntime::Family::SumToInput: return "sum_to_input";
        case JitRuntime::Family::AddToInput: return "add_to_input";
        case JitRuntime::Family::Error: return "sum_to_error";
        case JitRuntime::Family::LinearFourier: return "gp_scalar_linear_fourier";
        case JitRuntime::Family::Nonlinear: return "gp_scalar_nonlinear";
        case JitRuntime::Family::Independent: return "gp_scalar_independent";
    }
    return "kernel";
}

const char* flagText( bool value ) {
    return value ? "1" : "0";
}

std::map<std::string, std::string> physicsFlags( const JitRuntime::Key& key ) {
    return {
        { "PHOENIX_USE_TETM", flagText( key.tetm ) },
        { "PHOENIX_USE_RESERVOIR", flagText( key.reservoir ) },
        { "PHOENIX_USE_PULSE", flagText( key.pulse ) },
        { "PHOENIX_USE_PUMP", flagText( key.pump ) },
        { "PHOENIX_USE_POTENTIAL", flagText( key.potential ) },
        { "PHOENIX_USE_STOCHASTIC", flagText( key.stochastic ) },
    };
}

void packScalar( DSL::VectorType t, std::uint8_t* out, const JitRuntime::ScalarValue& v ) {
    switch ( t ) {
        case DSL::VectorType::Int32: {
            const std::int32_t x = static_cast<std::int32_t>( v.re );
            std::memcpy( out, &x, 4 );
            break;
        }
        case DSL::VectorType::Float32: {
            const float x = static_cast<float>( v.re );
            std::memcpy( out, &x, 4 );
            break;
        }
        case DSL::VectorType::Float64: {
            const double x = v.re;
            std::memcpy( out, &x, 8 );
            break;
        }
        case DSL::VectorType::Complex32: {
            const float re = static_cast<float>( v.re );
            const float im = static_cast<float>( v.im );
            std::memcpy( out, &re, 4 );
            std::memcpy( out + 4, &im, 4 );
            break;
        }
        case DSL::VectorType::Complex64: {
            std::memcpy( out, &v.re, 8 );
            std::memcpy( out + 8, &v.im, 8 );
            break;
        }
        default:
            throw std::runtime_error( "JitRuntime: scalar buffer of an unsupported type" );
    }
}

} // namespace

// ------------------------------------------------------------------------ //
// Key
// ------------------------------------------------------------------------ //

std::string JitRuntime::Key::cacheKey() const {
    std::string s = std::string( familyName( family ) );
    s += "|s" + std::to_string( stage );
    s += "|ch" + std::to_string( ch );
    s += "|w" + literal( w );
    s += "|t" + std::string( flagText( tetm ) );
    s += "|r" + std::string( flagText( reservoir ) );
    s += "|p" + std::string( flagText( pulse ) );
    s += "|u" + std::string( flagText( pump ) );
    s += "|o" + std::string( flagText( potential ) );
    s += "|st" + std::string( flagText( stochastic ) );
    s += "|c" + std::string( flagText( complex_dt ) );
    s += "|rst" + std::string( flagText( reset ) );
    s += "|wt:";
    for ( std::size_t i = 0; i < weights.size(); ++i ) {
        if ( i ) s += ',';
        s += literal( weights[i] );
    }
    return s;
}

// ------------------------------------------------------------------------ //
// Construction / lifecycle
// ------------------------------------------------------------------------ //

JitRuntime::JitRuntime( Solver& solver, DispatcherCUDA& dispatcher )
    : solver_( solver ), dispatcher_( dispatcher ), last_baking_( solver.system.bake_parameters ) {
    toolchain_.slangc = unquote( PHOENIX_SLANGC );
    toolchain_.prelude_dir = unquote( PHOENIX_PRELUDE_DIR );
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    toolchain_.work_dir = ( std::filesystem::temp_directory_path()
                            / ( "phoenix_jit_" + std::to_string( stamp ) ) ).string();
    std::filesystem::create_directories( toolchain_.work_dir );
    toolchain_.quiet = true;

    int dev = 0, major = 0, minor = 0;
    cudaGetDevice( &dev );
    cudaDeviceGetAttribute( &major, cudaDevAttrComputeCapabilityMajor, dev );
    cudaDeviceGetAttribute( &minor, cudaDevAttrComputeCapabilityMinor, dev );
    toolchain_.arch_flag = "-arch=sm_" + std::to_string( major * 10 + minor );
}

JitRuntime::~JitRuntime() = default;

void JitRuntime::invalidate() {
    arglists_.clear();
    // With baked parameters a value edit changes the emitted source, so the
    // compiled kernels must go too (recompiled on the next launch). Track the
    // previous bake state so toggling -bake off also drops the baked kernels.
    const bool baking = solver_.system.bake_parameters;
    if ( baking || last_baking_ ) kernels_.clear();
    last_baking_ = baking;
}

void JitRuntime::beginPrepare() { preparing_ = true; }
void JitRuntime::endPrepare()   { preparing_ = false; }
void JitRuntime::beginCapture() { capturing_ = true; }
void JitRuntime::endCapture()   { capturing_ = false; }

void JitRuntime::syncScalars() {
    for ( auto& [key, ck] : kernels_ ) {
        (void)key;
        syncKernelScalars( *ck );
    }
}

DSL::PrecisionCeiling JitRuntime::ceiling() const {
    return sizeof( Type::real ) == 8 ? DSL::PrecisionCeiling::FP64 : DSL::PrecisionCeiling::FP32;
}

// ------------------------------------------------------------------------ //
// Compile + cache
// ------------------------------------------------------------------------ //

// `kstr` is the caller's already-built key.cacheKey(); it is passed in rather
// than rebuilt because launch() needs the same string for the arglist lookup and
// cacheKey() formats a dozen doubles every call.
JitRuntime::CompiledKernel& JitRuntime::kernel( const Key& key, const std::string& kstr ) {
    auto it = kernels_.find( kstr );
    if ( it != kernels_.end() ) return *it->second;

    DSL::EmitConfig cfg;
    cfg.kernel_name = std::string( familyName( key.family ) ) + "_" + hex64( fnv1a64( kstr ) );
    cfg.ceiling = ceiling();
    cfg.block_size = int( solver_.system.block_size );

    DSL::DslKernel meta;
    switch ( key.family ) {
        case Family::Physics: {
            cfg.geometry = { int( solver_.system.p.subgrid_N_c ), int( solver_.system.p.subgrid_N_r ),
                             int( solver_.system.p.halo_size ), key.ch,
                             int( solver_.system.p.subgrid_row_offset ) };
            cfg.flag_defines = physicsFlags( key );
            cfg.bake_set["w"] = literal( key.w );
            bakeScalars( kDslSource_gp_scalar, cfg );
            meta = DSL::emitKernel( kDslSource_gp_scalar, cfg.kernel_name, cfg );
            break;
        }
        case Family::SumToInput:
        case Family::AddToInput:
        case Family::Error: {
            cfg.geometry = { int( solver_.system.p.subgrid_N_c ), int( solver_.system.p.subgrid_N_r ),
                             int( solver_.system.p.halo_size ), key.ch,
                             int( solver_.system.p.subgrid_row_offset ) };
            DSL::SummationOptions opts;
            opts.weights = key.weights;
            opts.mode = key.family == Family::SumToInput ? DSL::SummationMode::SumToInput
                       : key.family == Family::AddToInput ? DSL::SummationMode::AddToInput
                                                          : DSL::SummationMode::Error;
            opts.complex_dt = key.complex_dt;
            opts.include_dw = key.stochastic;
            opts.include_reservoir = key.reservoir;
            opts.reset = key.reset;
            opts.buffer_types = { DSL::VectorType::Complex32, DSL::VectorType::Complex64 };
            const DSL::SummationSpec spec = DSL::emitSummationSource( opts );
            cfg.bake_set = spec.baked_weights;
            meta = DSL::emitKernel( spec.source, cfg );
            break;
        }
        case Family::LinearFourier: {
            cfg.geometry = { int( solver_.system.p.N_c ), int( solver_.system.p.N_r ), 0, 0,
                             int( solver_.system.p.N_c ) };
            cfg.flag_defines = { { "PHOENIX_USE_TETM", flagText( key.tetm ) } };
            bakeScalars( kDslSource_gp_scalar_linear_fourier, cfg );
            meta = DSL::emitKernel( kDslSource_gp_scalar_linear_fourier, cfg.kernel_name, cfg );
            break;
        }
        case Family::Nonlinear: {
            cfg.geometry = { int( solver_.system.p.N_c ), int( solver_.system.p.N_r ), 0, 0,
                             int( solver_.system.p.N_c ) };
            cfg.flag_defines = { { "PHOENIX_USE_TETM", flagText( key.tetm ) },
                                 { "PHOENIX_USE_RESERVOIR", flagText( key.reservoir ) } };
            bakeScalars( kDslSource_gp_scalar_nonlinear, cfg );
            meta = DSL::emitKernel( kDslSource_gp_scalar_nonlinear, cfg.kernel_name, cfg );
            break;
        }
        case Family::Independent: {
            cfg.geometry = { int( solver_.system.p.N_c ), int( solver_.system.p.N_r ), 0, 0,
                             int( solver_.system.p.N_c ) };
            cfg.flag_defines = { { "PHOENIX_USE_TETM", flagText( key.tetm ) },
                                 { "PHOENIX_USE_RESERVOIR", flagText( key.reservoir ) } };
            bakeScalars( kDslSource_gp_scalar_independent, cfg );
            meta = DSL::emitKernel( kDslSource_gp_scalar_independent, cfg.kernel_name, cfg );
            break;
        }
    }

    // --debug kernels: dump the emitted source BEFORE it reaches the compiler,
    // so what you read is exactly what slangc is handed. Once per distinct
    // kernel (we are on the cache-miss path), never per launch.
    dumpKernelSource( key, kstr, meta );

    DSL::JitCompiler compiler;
    DSL::JitCompiler::Result res = compiler.compile( meta, toolchain_ );
    if ( solver_.system.debug.dump_kernels && solver_.system.debug.dump_cuda )
        dumpKernelCuda( key, meta, res.cuda );
    const CUfunction fn = res.module.kernel( meta.entry_name.c_str() );
    auto ck = std::make_unique<CompiledKernel>( std::move( meta ), std::move( res.module ), fn );

    // Scalar layout: the unbaked scalars in declaration order, per vector type.
    for ( const DSL::Binding& b : ck->meta.bindings ) {
        if ( b.is_matrix || !b.baked_value.empty() ) continue;
        ck->scalar_slots[b.selected].push_back( b.name );
    }

    std::ostringstream note;
    note << "JIT compiled " << familyName( key.family ) << " (stage " << key.stage
         << ", baked=" << ( solver_.system.bake_parameters ? "yes" : "no" )
         << ", flags: tetm=" << key.tetm << " reservoir=" << key.reservoir
         << " pulse=" << key.pulse << " pump=" << key.pump
         << " potential=" << key.potential << " stochastic=" << key.stochastic << ")";
    std::cout << PHOENIX::CLIO::prettyPrint( note.str(),
                                             PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info )
              << std::endl;

    auto emplaced = kernels_.emplace( kstr, std::move( ck ) );
    return *emplaced.first->second;
}

// ------------------------------------------------------------------------ //
// --debug kernels
// ------------------------------------------------------------------------ //

// Where the dumps go: an explicit --debug path, else <--path>/debug/kernels/.
// Matches the --benchmark convention (explicit path is absolute, default hangs
// off the run's data directory).
std::string JitRuntime::debugDumpDir() const {
    const auto& dbg = solver_.system.debug;
    return dbg.path.empty() ? solver_.system.filehandler.outputPath + "debug/kernels/" : dbg.path;
}

// A kernel is dumped when the --debug filter matches either its family
// ("gp_scalar", "sum_to_input", ...) or its generated entry name. Matching the
// family is what makes `--debug kernels sum*` behave the way it reads, since the
// entry name carries a content hash the user cannot predict.
bool JitRuntime::debugSelects( const Key& key, const DSL::DslKernel& meta ) const {
    const auto& dbg = solver_.system.debug;
    if ( !dbg.dump_kernels ) return false;
    if ( dbg.filter.empty() ) return true;
    return CLIO::globMatch( dbg.filter, familyName( key.family ) ) || CLIO::globMatch( dbg.filter, meta.entry_name );
}

// Writes `<dir>/<family>_<stage>_<entry>.slang` plus one line in index.txt
// mapping the file back to the full cache key, which is the only place the
// baked flags/weights are spelled out.
void JitRuntime::dumpKernelSource( const Key& key, const std::string& key_str, const DSL::DslKernel& meta ) const {
    if ( !debugSelects( key, meta ) ) return;

    const std::string dir = debugDumpDir();
    std::error_code ec;
    std::filesystem::create_directories( dir, ec );
    if ( ec ) {
        std::cerr << PHOENIX::CLIO::prettyPrint( "--debug kernels: cannot create '" + dir + "': " + ec.message(),
                                                 PHOENIX::CLIO::Control::Error ) << std::endl;
        return;
    }

    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage ) + "_" + meta.entry_name;
    const std::string file = dir + stem + ".slang";
    { // exact source, no added header — this file is byte-identical to slangc's input
        std::ofstream out( file, std::ios::binary );
        if ( !out ) {
            std::cerr << PHOENIX::CLIO::prettyPrint( "--debug kernels: cannot write '" + file + "'", PHOENIX::CLIO::Control::Error ) << std::endl;
            return;
        }
        out << meta.source;
    }
    { // provenance lives beside the source so the source stays compilable as-is
        std::ofstream idx( dir + "index.txt", std::ios::app );
        if ( idx ) idx << stem << ".slang\t" << key_str << "\n";
    }

    if ( solver_.system.debug.to_stdout )
        std::cout << "\n// ===== " << stem << " =====\n" << meta.source << std::endl;

    std::cout << PHOENIX::CLIO::prettyPrint( "Dumped kernel " + stem + ".slang", PHOENIX::CLIO::Control::Secondary | PHOENIX::CLIO::Control::Info ) << std::endl;
}

// `--debug kernels cuda`: slangc's CUDA translation, i.e. what NVRTC compiles.
void JitRuntime::dumpKernelCuda( const Key& key, const DSL::DslKernel& meta, const std::string& cuda ) const {
    if ( cuda.empty() || !debugSelects( key, meta ) ) return;
    const std::string dir = debugDumpDir();
    const std::string stem = std::string( familyName( key.family ) ) + "_s" + std::to_string( key.stage ) + "_" + meta.entry_name;
    std::ofstream out( dir + stem + ".cu", std::ios::binary );
    if ( out ) out << cuda;
}

// ------------------------------------------------------------------------ //
// Scalar buffers
// ------------------------------------------------------------------------ //

JitRuntime::ScalarValue JitRuntime::scalarValue( const std::string& name ) const {
    const auto& sys = solver_.system;
    const auto& p = sys.kernel_parameters;
    ScalarValue v;
    auto re = [&]( double x ) { v.re = x; return v; };
    auto cx = [&]( const Type::complex& c ) { v.re = c.real(); v.im = c.imag(); return v; };

    if ( name == "m_eff_scaled" ) return re( p.m_eff_scaled );
    if ( name == "m2_over_dx2_p_dy2" ) return re( p.m2_over_dx2_p_dy2 );
    if ( name == "one_over_dy2" ) return re( p.one_over_dy2 );
    if ( name == "one_over_dx2" ) return re( p.one_over_dx2 );
    if ( name == "one_over_h_bar_s" ) return re( p.one_over_h_bar_s );
    if ( name == "g_c" ) return re( p.g_c );
    if ( name == "gamma_c" ) return re( p.gamma_c );
    if ( name == "g_r" ) return re( p.g_r );
    if ( name == "R" ) return re( p.R );
    if ( name == "gamma_r" ) return re( p.gamma_r );
    if ( name == "g_pm" ) return re( p.g_pm );
    if ( name == "delta_LT" ) return re( p.delta_LT );
    if ( name == "dx" ) return re( p.dx );
    if ( name == "dy" ) return re( p.dy );
    if ( name == "dV" ) return re( p.dV );
    if ( name == "stochastic_amplitude" ) return re( p.stochastic_amplitude );
    if ( name == "L_x" ) return re( p.L_x );
    if ( name == "L_y" ) return re( p.L_y );
    if ( name == "h_bar_s" ) return re( p.h_bar_s );
    if ( name == "m_eff" ) return re( p.m_eff );
    if ( name == "dt" ) return re( p.dt );
    if ( name == "t" ) return re( p.t );
    if ( name == "t_max" ) return re( sys.t_max );

    if ( name == "half_i" ) return cx( p.half_i );
    if ( name == "minus_i" ) return cx( p.minus_i );
    if ( name == "minus_i_over_h_bar_s" ) return cx( p.minus_i_over_h_bar_s );
    if ( name == "imag_unit" ) return cx( p.i );

    if ( name == "n_pumps" ) return re( double( solver_.dev_pump_oscillation.amp.size() ) );
    if ( name == "n_pulses" ) return re( double( solver_.dev_pulse_oscillation.amp.size() ) );
    if ( name == "n_potentials" ) return re( double( solver_.dev_potential_oscillation.amp.size() ) );

    throw std::runtime_error( "JitRuntime: unknown scalar parameter '" + name + "'" );
}

// Parameter baking (D-19/I-2, `-bake`): when enabled, every declared scalar of
// the kernel's source is baked into the emitted source as an immediate — except
// the runtime time params t/dt/t_max (D-35) and the stage abscissa `w` (already
// baked per stage). Complex scalars bake as `complex<T>(re, im)`. The baked
// values are part of the compiled artifact, so a change recompiles (the
// dispatcher's invalidate drops the cached kernels while baking).
void JitRuntime::bakeScalars( const std::string& source, DSL::EmitConfig& cfg ) const {
    if ( !solver_.system.bake_parameters ) return;
    const DSL::DslSource parsed = DSL::parseDslSource( source, cfg.kernel_name );
    for ( const auto& s : parsed.scalars ) {
        if ( s.name == "t" || s.name == "dt" || s.name == "t_max" ) continue;
        if ( s.name == "w" ) continue;
        const ScalarValue v = scalarValue( s.name );
        const DSL::VectorType sel = DSL::resolveType( s.types, cfg.ceiling, s.name );
        if ( sel == DSL::VectorType::Complex32 || sel == DSL::VectorType::Complex64 )
            cfg.bake_set[s.name] = literal( v.re ) + ", " + literal( v.im );
        else
            cfg.bake_set[s.name] = literal( v.re );
    }
}

void JitRuntime::syncKernelScalars( CompiledKernel& ck ) {
    for ( auto& [type, names] : ck.scalar_slots ) {
        if ( names.empty() ) continue;
        auto& buf = ck.scalar_buffers[type];
        if ( !buf )
            buf = dispatcher_.getBuffer( names.size() * DSL::vectorTypeSize( type ),
                                         BufferPersistence::PersistentDevice,
                                         "jit_scalar_" + ck.meta.entry_name + "_" + DSL::vectorMemberName( type ) );

        // Pack the current values; skip the device copy when nothing changed
        // (the physics constants are constant, only dt moves per step).
        std::vector<std::uint8_t> bytes( names.size() * DSL::vectorTypeSize( type ) );
        for ( std::size_t k = 0; k < names.size(); ++k )
            packScalar( type, bytes.data() + k * DSL::vectorTypeSize( type ), scalarValue( names[k] ) );
        auto& last = ck.last_scalar_bytes[type];
        if ( last == bytes ) continue;
        last = bytes;
        std::memcpy( buf->hostPtr(), bytes.data(), bytes.size() );
        buf->set();
    }
}

// ------------------------------------------------------------------------ //
// Argument lists
// ------------------------------------------------------------------------ //

// Cached per (kernel, bindings, subgrid). The Key alone identifies the COMPILED
// KERNEL (codegen inputs); it does not identify the buffers the kernel runs on,
// so the binding hash has to be part of the arglist key — see bindingHash above.
DSL::KernelArgList& JitRuntime::arglist( CompiledKernel& ck, const std::string& key_str,
                                         const MatrixBindings& matrices, Type::uint32 subgrid ) {
    const std::string kstr = key_str + "|mb" + hex64( bindingHash( matrices ) );
    auto& slot = arglists_[kstr];
    if ( !slot ) slot = std::make_unique<ArgSlot>();
    auto it = slot->by_subgrid.find( subgrid );
    if ( it != slot->by_subgrid.end() ) return *it->second;

    const auto matrix_resolver = [&]( const std::string& name, DSL::SlangBuffer& out ) -> bool {
        auto m = matrices.find( name );
        if ( m == matrices.end() ) return false;
        out = m->second;
        return true;
    };
    const auto vector_resolver = [&]( DSL::VectorType t, DSL::SlangBuffer& out ) -> bool {
        auto b = ck.scalar_buffers.find( t );
        if ( b == ck.scalar_buffers.end() || !b->second->devicePtr() ) return false;
        out = { b->second->devicePtr(), b->second->sizeBytes() / DSL::vectorTypeSize( t ) };
        return true;
    };

    auto list = DSL::KernelArgList::make( ck.meta, matrix_resolver, vector_resolver );
    auto emplaced = slot->by_subgrid.emplace( subgrid, std::make_unique<DSL::KernelArgList>( std::move( list ) ) );
    return *emplaced.first->second;
}

// ------------------------------------------------------------------------ //
// Launch
// ------------------------------------------------------------------------ //

void JitRuntime::launch( const Key& key, const MatrixBindings& matrices, Type::uint32 subgrid,
                         dim3 grid, dim3 block, const char* prefix, Type::uint32 label_index, CUstream stream ) {
    // One cacheKey() build per launch, shared by the kernel and arglist lookups.
    const std::string key_str = key.cacheKey();
    CompiledKernel& ck = kernel( key, key_str );

    // Fill the scalar buffers only outside a stream capture (a synchronous H2D
    // copy is illegal there); in prepare mode this is the allocation+fill pass.
    if ( preparing_ || !capturing_ )
        syncKernelScalars( ck );

    DSL::KernelArgList& al = arglist( ck, key_str, matrices, subgrid );
    if ( preparing_ ) return;

    if ( PHOENIX::Bench::active() ) {
        std::string name( prefix );
        if ( label_index ) name += std::to_string( label_index );
        PHOENIX::Bench::current()->begin( name );
        ck.module.launch( ck.fn, grid, block, al.pointers(), stream );
        PHOENIX::Bench::current()->end();
    } else {
        ck.module.launch( ck.fn, grid, block, al.pointers(), stream );
    }
}

} // namespace PHOENIX
