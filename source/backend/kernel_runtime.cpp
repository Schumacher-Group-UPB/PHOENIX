/**
 * @file kernel_runtime.cpp
 * @brief Lifecycle, compiled-kernel cache and per-launch path of the JIT kernel runtime.
 *
 * Backend-neutral: the module/launch tail and the toolchain probe belong to the backend, so this
 * file must never include a CUDA/NVRTC header. Emission lives in kernel_emit.cpp, the asynchronous
 * compile path in kernel_compile_workers.cpp and the debug dumps in kernel_debug_dump.cpp.
 */

#include "backend/kernel_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <system_error>

#include "backend/detail/slangc_locator.hpp"
#include "backend/dispatcher.hpp"
#include "dsl/hash.hpp"
#include "dsl/substitution.hpp"
#include "misc/bench_sink.hpp"
#include "solver/solver_access.hpp"
#include "system/definition/active_system.hpp"
#include "system/definition/builtin_scalars.hpp"

namespace PHOENIX {

namespace {

/**
 * @brief Hashes one launch's buffer set: name, device pointer and element count per binding.
 * A compiled kernel is shared across buffer sets because the codegen is identical, but its
 * argument list holds the device pointers themselves, so the arglist cache must be keyed on this
 * hash as well as the kernel. MatrixBindings is a std::map, so the iteration order — and therefore
 * the hash — is deterministic.
 * @param[in] m [const KernelRuntime::MatrixBindings&] The launch's matrix bindings.
 * @return [std::uint64_t] The FNV-1a hash of the binding set.
 */
std::uint64_t bindingHash( const KernelRuntime::MatrixBindings& m ) {
    std::uint64_t h = 14695981039346656037ull;
    const auto mix = [&h]( std::uint64_t v ) { h ^= v; h *= 1099511628211ull; };
    for ( const auto& [name, buf] : m ) {
        for ( unsigned char c : name ) mix( c );
        mix( static_cast<std::uint64_t>( reinterpret_cast<std::uintptr_t>( buf.data ) ) );
        mix( static_cast<std::uint64_t>( buf.count ) );
    }
    return h;
}

/**
 * @brief Writes one scalar into a buffer slot in the layout the DSL vector type expects.
 * @param[in] t [DSL::VectorType] The vector type of the slot.
 * @param[in,out] out [std::uint8_t*] The slot to write; must hold at least the type's size.
 * @param[in] v [const KernelRuntime::ScalarValue&] The value; int and real types use the real part only.
 * @throws std::runtime_error When @p t is not a scalar-buffer type.
 */
void packScalar( DSL::VectorType t, std::uint8_t* out, const KernelRuntime::ScalarValue& v ) {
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
            throw std::runtime_error( "KernelRuntime: scalar buffer of an unsupported type" );
    }
}

}

KernelRuntime::KernelRuntime( Solver& solver, Dispatcher& dispatcher )
    : solver_( solver ), dispatcher_( dispatcher ), debug_dump_( solver ) {
    toolchain_.slangc = resolveSlangc();
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path work_base =
        std::filesystem::temp_directory_path() / ( "phoenix_jit_" + std::to_string( stamp ) );
    work_base_ = work_base.string();
    toolchain_.work_dir = ( work_base / "host" ).string();
    std::filesystem::create_directories( toolchain_.work_dir );
    toolchain_.quiet = true;
}

KernelRuntime::~KernelRuntime() {
    stopWorkers();
    if ( !work_base_.empty() ) {
        std::error_code ec;
        std::filesystem::remove_all( work_base_, ec );
        (void)ec;
    }
}

void KernelRuntime::invalidate() {
    arglists_.clear();
    emit_memo_.clear();
}

void KernelRuntime::beginPrepare() { preparing_ = true; }
void KernelRuntime::endPrepare()   { preparing_ = false; }
void KernelRuntime::beginPrefetch() { prefetch_ = true; }
void KernelRuntime::endPrefetch()   { prefetch_ = false; }
void KernelRuntime::beginCapture() { capturing_ = true; }
void KernelRuntime::endCapture()   { capturing_ = false; }

DSL::PrecisionCeiling KernelRuntime::ceiling() const {
    return solverSystem( solver_ ).precision;
}

CompiledKernel& KernelRuntime::kernel( const Key& key, const std::string& kstr ) {
    if ( auto memo = emit_memo_.find( kstr ); memo != emit_memo_.end() ) {
        const EmitMemo& m = memo->second;
        if ( m.fingerprint == emitContextFingerprint( key ) + '|' + bakedScalarFingerprint( m.emitted.meta, key.level ) ) {
            if ( auto it = kernels_.find( m.emitted.full_key ); it != kernels_.end() )
                return *it->second;
            return compileKernel( key, m.emitted );
        }
    }

    Emitted em = emitKernel( key, kstr );
    const std::string fingerprint = emitContextFingerprint( key ) + '|' + bakedScalarFingerprint( em.meta, key.level );
    emit_memo_[kstr] = EmitMemo{ em, fingerprint };

    auto it = kernels_.find( em.full_key );
    if ( it != kernels_.end() ) return *it->second;

    debug_dump_.dumpSource( key, em.full_key, em.meta );

    return compileKernel( key, std::move( em ) );
}

CompiledKernel* KernelRuntime::currentVariant( const std::string& family_geo ) {
    auto it = variant_key_.find( family_geo );
    if ( it == variant_key_.end() ) return nullptr;
    auto k = kernels_.find( it->second );
    return k != kernels_.end() ? k->second.get() : nullptr;
}

void KernelRuntime::install( const std::string& full_key, const std::string& family_geo,
                             std::unique_ptr<CompiledKernel> ck ) {
    auto it = variant_key_.find( family_geo );
    if ( it != variant_key_.end() && it->second != full_key ) {
        if ( auto dead = kernels_.find( it->second ); dead != kernels_.end() ) {
            retired_.push_back( std::move( dead->second ) );
            kernels_.erase( dead );
        }
    }
    variant_key_[family_geo] = full_key;
    kernels_[full_key] = std::move( ck );
}

void KernelRuntime::purgeArgLists() {
    for ( auto it = arglists_.begin(); it != arglists_.end(); ) {
        const auto pos = it->first.find( "|mb" );
        const std::string identity = pos == std::string::npos ? it->first : it->first.substr( 0, pos );
        if ( kernels_.count( identity ) ) { ++it; continue; }
        it = arglists_.erase( it );
    }
}

void KernelRuntime::kernelSync( const Key& key ) {
    Emitted em = emitKernel( key, key.cacheKey() );
    if ( kernels_.count( em.full_key ) ) return;
    debug_dump_.dumpSource( key, em.full_key, em.meta );
    compileInline( key, std::move( em ) );
}

std::vector<std::pair<int, int>> KernelRuntime::fusedTileCandidates( const Key& key ) {
    const auto& lp = solverLevelParameters( solver_, key.level );
    const int sub_c = int( lp.subgrid_N_c );
    const int sub_r = int( lp.subgrid_N_r );

    static const int kCandidates[] = { 64, 48, 32, 24, 16, 12, 8, 6, 4, 2, 1 };
    std::vector<std::pair<int, int>> out;
    for ( int t : kCandidates ) {
        const int tc = std::min( t, sub_c );
        const int tr = std::min( t, sub_r );
        if ( tc < 1 || tr < 1 ) continue;
        if ( !out.empty() && out.back() == std::make_pair( tc, tr ) ) continue;
        Key candidate = key;
        candidate.fused_tile_c = tc;
        candidate.fused_tile_r = tr;
        try {
            (void)emitKernel( candidate, candidate.cacheKey() );
            out.emplace_back( tc, tr );
        } catch ( const std::exception& ) {
        }
    }
    return out;
}

bool KernelRuntime::fusedTileFits( const Key& key, int tile_c, int tile_r ) {
    if ( tile_c < 1 || tile_r < 1 ) return false;
    Key candidate = key;
    candidate.fused_tile_c = tile_c;
    candidate.fused_tile_r = tile_r;
    try {
        (void)emitKernel( candidate, candidate.cacheKey() );
        return true;
    } catch ( const std::exception& ) {
        return false;
    }
}

std::pair<int, int> KernelRuntime::chooseFusedTile( const Key& key ) {
    const auto& lp = solverLevelParameters( solver_, key.level );
    const int sub_c = int( lp.subgrid_N_c );
    const int sub_r = int( lp.subgrid_N_r );

    const std::vector<std::pair<int, int>> tiles = fusedTileCandidates( key );
    if ( tiles.empty() ) return { 0, 0 };

    const int sm = dispatcher_.deviceMultiprocessorCount();
    if ( sm > 0 ) {
        for ( const auto& [tc, tr] : tiles ) {
            const long long blocks_c = ( sub_c + tc - 1 ) / tc;
            const long long blocks_r = ( sub_r + tr - 1 ) / tr;
            if ( blocks_c * blocks_r >= sm ) return { tc, tr };
        }
    }
    return tiles.front();
}

KernelRuntime::ScalarValue KernelRuntime::scalarValue( const std::string& name, int level, Type::uint32 substep ) const {
    const auto& sys = solverSystem( solver_ );
    const auto& lp = solverLevelParameters( solver_, level );
    ScalarValue v;
    auto re = [&]( double x ) { v.re = x; return v; };
    auto fromParam = [&]( const ParamValue& value, ScalarValue& out ) -> bool {
        if ( const auto* r = std::get_if<Type::real>( &value ) ) { out.re = (double)*r; return true; }
        if ( const auto* c = std::get_if<Type::complex>( &value ) ) { out.re = c->real(); out.im = c->imag(); return true; }
        if ( const auto* i = std::get_if<int>( &value ) ) { out.re = (double)*i; return true; }
        if ( const auto* b = std::get_if<bool>( &value ) ) { out.re = *b ? 1.0 : 0.0; return true; }
        return false;
    };

    if ( const System::BuiltinScalar* b = System::findBuiltinScalar( name ); b && b->get ) {
        fromParam( b->get( lp, sys ), v );
        if ( substep != 0 && name == "t" ) v.re = double( lp.t ) + double( substep ) * double( lp.dt );
        return v;
    }

    if ( name == "n_pumps" ) return re( double( solverPumpCount( solver_ ) ) );
    if ( name == "n_pulses" ) return re( double( solverPulseCount( solver_ ) ) );
    if ( name == "n_potentials" ) return re( double( solverPotentialCount( solver_ ) ) );
    if ( name.size() > 2 && name[0] == 'n' && name[1] == '_' ) {
        const std::string slot = name.substr( 2 );
        if ( const Envelope* e = sys.envelopeSlot( slot ) )
            return re( double( e->groupSize() ) );
    }

    if ( name == "lo_init" )
        return re( ceiling() == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::max()
                                                            : std::numeric_limits<float>::max() );
    if ( name == "hi_init" )
        return re( ceiling() == DSL::PrecisionCeiling::FP64 ? std::numeric_limits<double>::lowest()
                                                            : std::numeric_limits<float>::lowest() );

    if ( sys.hasSystemValue( name ) && fromParam( sys.systemValue( name ), v ) ) return v;

    throw std::runtime_error( "KernelRuntime: unknown scalar parameter '" + name + "'" );
}

void KernelRuntime::bakeScalars( const DSL::DslSource& src, DSL::EmitConfig& cfg, int level ) const {
    if ( !solverSystem( solver_ ).bake_parameters ) return;
    for ( const DSL::DeclaredScalar& s : src.scalars ) {
        if ( s.name == "t" || s.name == "dt" || s.name == "t_max" ) continue;
        if ( s.name == "w" ) continue;
        const ScalarValue v = scalarValue( s.name, level );
        const DSL::VectorType sel = DSL::resolveType( s.types, cfg.ceiling, s.name );
        const bool wide = sel == DSL::VectorType::Float64 || sel == DSL::VectorType::Complex64;
        const auto lit = [wide]( double x ) { return wide ? kernelWideLiteral( x ) : kernelLiteral( x ); };
        if ( sel == DSL::VectorType::Complex32 || sel == DSL::VectorType::Complex64 )
            cfg.bake_set[s.name] = lit( v.re ) + ", " + lit( v.im );
        else
            cfg.bake_set[s.name] = lit( v.re );
    }
}

void KernelRuntime::ensureScalarSlots( CompiledKernel& ck, Type::uint32 slots ) {
    if ( slots <= ck.scalar_slot_count ) return;
    ck.scalar_slot_count = slots;
    if ( ck.scalar_buffers.empty() ) return;
    ck.scalar_buffers.clear();
    ck.last_scalar_bytes.clear();
    const std::string prefix = ck.identity + "|mb";
    for ( auto it = arglists_.begin(); it != arglists_.end(); )
        it = it->first.compare( 0, prefix.size(), prefix ) == 0 ? arglists_.erase( it ) : std::next( it );
}

void KernelRuntime::syncKernelScalars( CompiledKernel& ck, const std::map<std::string, ScalarValue>* overrides ) {
    for ( auto& [type, names] : ck.scalar_slots ) {
        if ( names.empty() ) continue;
        const std::size_t slot_bytes = names.size() * DSL::vectorTypeSize( type );
        auto& buf = ck.scalar_buffers[type];
        if ( !buf )
            buf = dispatcher_.getBuffer( slot_bytes * ck.scalar_slot_count,
                                         BufferPersistence::PersistentDevice,
                                         "jit_scalar_" + ck.meta.entry_name + "_" + DSL::vectorMemberName( type ) );

        std::vector<std::uint8_t> bytes( slot_bytes * ck.scalar_slot_count );
        for ( Type::uint32 slot = 0; slot < ck.scalar_slot_count; ++slot ) {
            std::uint8_t* base = bytes.data() + slot * slot_bytes;
            for ( std::size_t k = 0; k < names.size(); ++k ) {
                ScalarValue v;
                if ( overrides ) {
                    const auto it = overrides->find( names[k] );
                    v = it != overrides->end() ? it->second : scalarValue( names[k], ck.level, slot );
                } else {
                    v = scalarValue( names[k], ck.level, slot );
                }
                packScalar( type, base + k * DSL::vectorTypeSize( type ), v );
            }
        }
        auto& last = ck.last_scalar_bytes[type];
        if ( last == bytes ) continue;
        last = bytes;
        std::memcpy( buf->hostPtr(), bytes.data(), bytes.size() );
        buf->set();
    }
}

void KernelRuntime::syncPlanKernelScalars() {
    for ( const std::string& full_key : plan_kernel_keys_ ) {
        auto it = kernels_.find( full_key );
        if ( it != kernels_.end() )
            syncKernelScalars( *it->second, nullptr );
    }
}

DSL::KernelArgList& KernelRuntime::arglist( CompiledKernel& ck, const MatrixBindings& matrices,
                                            Type::uint32 subgrid, Type::uint32 scalar_slot ) {
    std::string kstr = ck.identity + "|mb" + DSL::hex64( bindingHash( matrices ) );
    if ( scalar_slot != 0 ) kstr += "|sl" + std::to_string( scalar_slot );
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
        if ( b == ck.scalar_buffers.end() ) return false;
        const DeviceAddress address = b->second->deviceAddress();
        if ( address == 0 ) return false;
        const std::size_t count = ck.scalar_slots.at( t ).size();
        const std::size_t offset = std::size_t( scalar_slot ) * count * DSL::vectorTypeSize( t );
        out = { reinterpret_cast<const void*>( address + offset ), count };
        return true;
    };

    auto list = DSL::KernelArgList::make( ck.meta, matrix_resolver, vector_resolver );
    auto emplaced = slot->by_subgrid.emplace( subgrid, std::make_unique<DSL::KernelArgList>( std::move( list ) ) );
    return *emplaced.first->second;
}

void KernelRuntime::recordLaunchCost( const std::string& name, const Key& key, CompiledKernel& ck,
                                      const DSL::KernelArgList& al, const LaunchShape& shape ) const {
    KernelCostStore::Cost cost = ck.cost;

    cost.elements = std::uint64_t( shape.gx ) * shape.bx * shape.gy * shape.by * shape.gz * shape.bz;

    std::size_t used_stages = 0;
    for ( double w : key.weights )
        if ( w != 0.0 ) ++used_stages;

    for ( const auto& nb : al.named() ) {
        if ( nb.is_pointer ) continue;

        const DSL::Binding* decl = nullptr;
        for ( const DSL::Binding& b : ck.meta.bindings )
            if ( b.name == nb.name ) {
                decl = &b;
                break;
            }
        if ( !decl ) continue;

        if ( !decl->used ) continue;

        const std::size_t elem = nb.buffer.actual_elem_bytes ? nb.buffer.actual_elem_bytes
                                                             : DSL::vectorTypeSize( decl->selected );
        std::uint64_t count = std::uint64_t( nb.buffer.count );
        if ( nb.name == "k" && !key.weights.empty() && used_stages < key.weights.size() )
            count = count / key.weights.size() * used_stages;
        const std::uint64_t bytes = count * elem;

        if ( decl->readwrite )
            cost.write_bytes += bytes;
        else
            cost.read_bytes += bytes;
    }

    KernelCostStore::record( name, cost );
    ck.cost_published = true;
}

void KernelRuntime::launch( const Key& key, const MatrixBindings& matrices, Type::uint32 subgrid,
                            LaunchShape shape, const char* prefix, Type::uint32 label_index, StreamHandle stream,
                            const std::map<std::string, ScalarValue>* overrides, Type::uint32 scalar_slot ) {
    if ( prefetch_ ) {
        prefetchKernel( key );
        return;
    }

    const std::string key_str = key.cacheKey();
    CompiledKernel& ck = kernel( key, key_str );

    if ( stream != nullptr )
        plan_kernel_keys_.insert( ck.identity );

    ensureScalarSlots( ck, scalar_slot + 1 );

    if ( preparing_ || !capturing_ )
        syncKernelScalars( ck, overrides );

    DSL::KernelArgList& al = arglist( ck, matrices, subgrid, scalar_slot );
    if ( preparing_ ) return;
    if ( stream != nullptr ) ++plan_launch_count_;

    if ( capture_sink_ ) {
        CapturedLaunch c;
        c.label = prefix;
        if ( label_index ) c.label += std::to_string( label_index );
        c.key = key;
        c.matrices = matrices;
        c.subgrid = subgrid;
        c.shape = shape;
        c.prefix = prefix;
        c.label_index = label_index;
        c.scalar_slot = scalar_slot;
        if ( overrides ) {
            c.overrides = *overrides;
            c.has_overrides = true;
        }
        capture_sink_->push_back( std::move( c ) );
    }

    if ( !ck.cost_published ) {
        std::string name( prefix );
        if ( label_index ) name += std::to_string( label_index );
        recordLaunchCost( name, key, ck, al, shape );
    }

    if ( PHOENIX::Bench::active() ) {
        std::string name( prefix );
        if ( label_index ) name += std::to_string( label_index );
        PHOENIX::Bench::current()->begin( name );
        ck.program->launch( shape, al, stream );
        PHOENIX::Bench::current()->end();
    } else {
        ck.program->launch( shape, al, stream );
    }
}

}
