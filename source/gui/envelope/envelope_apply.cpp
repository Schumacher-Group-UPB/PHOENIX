/**
 * @file envelope_apply.cpp
 * @brief CPU preview rebuild and the write-back of an edited envelope to its matrix.
 */

#ifdef SFML_RENDER

#include <algorithm>
#include <vector>
#include "solver/solver.hpp"
#include "gui/core/colormap_store.hpp"
#include "gui/core/gui_context.hpp"
#include "gui/core/matrix_registry.hpp"
#include "gui/core/solver_control.hpp"
#include "gui/envelope/envelope_editor_window.hpp"
#include "gui/envelope/envelope_model.hpp"
#include "gui/envelope/envelope_registry.hpp"
#include "gui/render/value_transform.hpp"
#include "gui/widgets/gui_widgets.hpp"
#include "misc/print.hpp"

namespace PHOENIX::Gui {

void EnvelopeEditorManager::rebuildPreview( GuiContext& ctx, EnvelopeEditorPanel& p ) {
    if ( !p.preview_dirty ) return;
    p.preview_dirty = false;

    const int W = p.preview.width, H = p.preview.height;
    if ( W == 0 || H == 0 ) return;
    if ( !ctx.envelopes.validIndex( p.selected_target ) ) return;

    const auto& desc = ctx.envelopes[p.selected_target];

    auto& sys = ctx.system();
    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };

    const int N = W * H;

    const bool    is_phase = isPhase( p.preview_mode );
    ColorPalette& cp       = ctx.colormaps.resolve( p.colormap_idx, is_phase );

    for ( auto& comp : p.components )
        if ( comp.is_noise_layer )
            resolveNoiseSeed( comp.noise );

    bool any_noise = false;
    for ( const auto& comp : p.components )
        if ( comp.is_noise_layer ) { any_noise = true; break; }

    Envelope tmp = buildEnvelopeFromPanel( p );
    {
        std::string file_error;
        if ( !loadEnvelopeFiles( tmp, sys.filehandler, dim, file_error ) ) {
            p.last_apply_status = "Error: " + file_error;
            return;
        }
    }

    const bool      time_mode  = p.preview_time_mode;
    const Type::real preview_t = (Type::real)( p.preview_follow_sim ? sys.p.t : p.preview_time );
    const int       ng         = std::max( 1, tmp.groupSize() );
    if ( time_mode ) {
        tmp.temporal_envelope.assign( ng, Type::complex{ 1.0, 0.0 } );
        tmp.updateTemporal( preview_t );
    }
    const auto groupWeight = [&]( int g ) {
        if ( !time_mode ) return Type::complex{ 1.0, 0.0 };
        return ( g < (int)tmp.temporal_envelope.size() ) ? tmp.temporal_envelope[g] : Type::complex{ 1.0, 0.0 };
    };
    const auto refillCache = [&]() { tmp.cache.resize( tmp.amp.size() ); };

    auto applyAllNoise = [&]( auto* buf_ptr ) {
        Gui::applyAllNoise( p.components, buf_ptr, (size_t)W, (size_t)H, sys.p.dx, sys.p.dy );
    };

    auto colorize = [&]( auto&& displayVal ) {
        const auto [vmin, vmax] = computeValueRange(
            (size_t)N, [&]( size_t i ) { return displayVal( (int)i ); },
            { is_phase, p.use_manual_range, p.manual_min, p.manual_max, p.log_scale } );
        const double range = vmax - vmin;
        const double scale = ( range > 0.0 && std::isfinite( range ) ) ? 1.0 / range : 0.0;
        for ( int i = 0; i < N; i++ ) {
            const double t = ( displayVal( i ) - vmin ) * scale;
            const double tc = std::max( 0.0, std::min( 1.0, t ) );
            auto& col = cp.getColor( tc );
            p.preview.setColor( i, col.r, col.g, col.b );
        }
    };

    const bool have_components = ( !p.components.empty() && tmp.amp.size() > 0 );

    if ( desc.is_complex ) {
        std::vector<Type::complex> buf( N, Type::complex{ 0.0, 0.0 } );

        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, dim, 0.0, true, preview_t );
                const Type::complex w = groupWeight( g );
                for ( int i = 0; i < N; i++ ) buf[i] += slot[i] * w;
            }
        } else if ( p.components.empty() && !p.matrix_snapshot.empty()
                  && (int)p.matrix_snapshot.size() == N && !any_noise )
            buf = p.matrix_snapshot;

        applyAllNoise( buf.data() );

        colorize( [&]( int i ) {
            return displayValue( complexComponent( buf[i], p.preview_mode ), p.log_scale, is_phase );
        } );
    } else {
        std::vector<Type::real> buf( N, Type::real{ 0.0 } );

        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, dim, 0.0, true, preview_t );
                const Type::real w = Math::real( groupWeight( g ) );
                for ( int i = 0; i < N; i++ ) buf[i] += Math::real( slot[i] ) * w;
            }
        } else if ( p.components.empty() && !p.matrix_snapshot.empty()
                  && (int)p.matrix_snapshot.size() == N && !any_noise ) {
            for ( int i = 0; i < N; i++ ) buf[i] = Math::real( p.matrix_snapshot[i] );
        }

        applyAllNoise( buf.data() );

        colorize( [&]( int i ) {
            return displayValue( (double)buf[i], p.log_scale, false );
        } );
    }

    p.preview.upload();
}

void EnvelopeEditorManager::commitSourceEnvelope( EnvelopeDescriptor& desc, EnvelopeEditorPanel& p, bool use_per_group ) {
    if ( !desc.source_env ) return;
    *desc.source_env = Envelope{};

    TemporalComponentEdit fb{};
    for ( const auto& comp : p.components )
        if ( !comp.is_noise_layer && comp.enabled ) {
            if ( !comp.temporals.empty() ) fb = comp.temporals.front();
            break;
        }

    for ( const auto& comp : p.components ) {
        if ( comp.is_noise_layer || !comp.enabled ) continue;
        if ( use_per_group )
            appendComponentToEnvelope( *desc.source_env, comp, comp.temporals );
        else
            appendComponentToEnvelope( *desc.source_env, comp, std::vector<TemporalComponentEdit>{ fb } );
    }
    desc.source_env->finalizeLayers( std::string(), false );
    desc.source_env->compute_mode = static_cast<Envelope::ComputeMode>(
        std::max( 0, std::min( 2, p.compute_mode_idx ) ) );
    desc.source_env->cache_after_steps = p.cache_after;
    desc.source_env->normalizeComputeMode( desc.label, true );
    p.compute_mode_idx = static_cast<int>( desc.source_env->compute_mode );
    const int ng = desc.source_env->groupSize();
    desc.source_env->temporal_envelope.assign( ng > 0 ? ng : 1, Type::complex{ 1.0, 0.0 } );
}

bool EnvelopeEditorManager::stageToSource( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision ) {
    if ( !ctx.envelopes.validIndex( p.selected_target ) || !ctx.envelopes[p.selected_target].source_env ) return false;
    auto& desc = ctx.envelopes[p.selected_target];
    if ( push_revision ) {
        EnvelopeEditorPanel::Revision rev;
        rev.label      = "Rev " + std::to_string( p.revisions.size() + 1 ) + "  (" + desc.label + ", staged)";
        rev.components = p.components;
        p.revisions.push_back( std::move( rev ) );
    }
    commitSourceEnvelope( desc, p, true );
    p.last_apply_status = "Staged for launch";
    return true;
}

void EnvelopeEditorManager::applyToMatrix( GuiContext& ctx, EnvelopeEditorPanel& p, bool push_revision ) {
    ScopedSolverPause pause( ctx.solver_ctl );

    if ( !ctx.envelopes.validIndex( p.selected_target ) )
        return;

    Envelope tmp = buildEnvelopeFromPanel( p );

    const Envelope::ComputeMode mode_before =
        ctx.envelopes.validIndex( p.selected_target ) && ctx.envelopes[p.selected_target].source_env
            ? ctx.envelopes[p.selected_target].source_env->resolvedComputeMode()
            : Envelope::ComputeMode::Cached;

    if ( Solver* solver = ctx.solverOrNull() ) {
        const std::string slot_name = ctx.envelopes[p.selected_target].label;
        const int need = std::max( 1, tmp.groupSize() );
        if ( solver->ensureMatrix( slot_name, need ) ) {
            ctx.matrices.build( *solver );
            ctx.envelopes.build( *solver );
            if ( !ctx.envelopes.validIndex( p.selected_target ) )
                return;
        }
    }

    auto& desc = ctx.envelopes[p.selected_target];

    if ( !desc.available ) {
        p.last_apply_status = "Error: matrix not allocated";
        return;
    }

    if ( !desc.host_target && !desc.real_target && !desc.cmplx_target ) {
        p.last_apply_status = "Error: no live run to apply to";
        return;
    }

    auto& sys = ctx.system();

    if ( push_revision ) {
        EnvelopeEditorPanel::Revision rev;
        rev.label      = "Rev " + std::to_string( p.revisions.size() + 1 )
                       + "  (" + desc.label + ", t=" + formatScientific( sys.p.t ) + ")";
        rev.components = p.components;
        p.revisions.push_back( std::move( rev ) );
    }

    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };

    {
        std::string file_error;
        if ( !loadEnvelopeFiles( tmp, sys.filehandler, dim, file_error ) ) {
            p.last_apply_status = "Error: " + file_error;
            return;
        }
    }
    const size_t W = (size_t)sys.p.N_c, H = (size_t)sys.p.N_r;
    const size_t N_apply = W * H;

    const size_t host_size = desc.host_target ? desc.host_target->size()
                            : desc.real_target ? desc.real_target->getHostData().size()
                            : desc.cmplx_target ? desc.cmplx_target->getHostData().size()
                                               : 0;
    if ( host_size < N_apply ) {
        p.last_apply_status = "Error: target matrix host buffer smaller than the grid";
        return;
    }
    int num_slots = 1;
    if ( N_apply > 0 ) num_slots = std::max( 1, (int)( host_size / N_apply ) );
    const int ng_proposed = tmp.groupSize();
    const bool use_per_group = ( ng_proposed > 0 ) && ( ng_proposed <= num_slots );

    auto applyAllNoise = [&]( auto* ptr ) {
        Gui::applyAllNoise( p.components, ptr, W, H, sys.p.dx, sys.p.dy );
    };

    const bool device_slot = ( tmp.resolvedComputeMode() == Envelope::ComputeMode::Device );

    if ( desc.host_target ) {
        if ( tmp.amp.size() > 0 )
            tmp.calculate( desc.host_target->data(), Envelope::AllGroups, dim );
        applyAllNoise( desc.host_target->data() );
        if ( desc.cmplx_target )
            desc.cmplx_target->setTo( *desc.host_target ).hostToDeviceSync();
    } else if ( desc.real_target ) {
        const int ng_write = use_per_group ? ng_proposed : 1;
        for ( int g = 0; g < ng_write && !device_slot; g++ ) {
            auto* ptr = desc.real_target->getHostPtr( g );
            if ( !ptr ) { p.last_apply_status = "Error: matrix slot " + std::to_string( g ) + " is null"; return; }
            if ( tmp.amp.size() > 0 )
                tmp.calculate( ptr, use_per_group ? g : Envelope::AllGroups, dim );
            applyAllNoise( ptr );
            desc.real_target->hostToDeviceSync( g );
        }
    } else if ( desc.cmplx_target ) {
        const int ng_write = use_per_group ? ng_proposed : 1;
        for ( int g = 0; g < ng_write && !device_slot; g++ ) {
            auto* ptr = desc.cmplx_target->getHostPtr( g );
            if ( !ptr ) { p.last_apply_status = "Error: matrix slot " + std::to_string( g ) + " is null"; return; }
            if ( tmp.amp.size() > 0 )
                tmp.calculate( ptr, use_per_group ? g : Envelope::AllGroups, dim );
            applyAllNoise( ptr );
            desc.cmplx_target->hostToDeviceSync( g );
        }
    }

    if ( desc.source_env ) {
        commitSourceEnvelope( desc, p, use_per_group );
        if ( desc.source_env->resolvedComputeMode() != mode_before ) {
            const bool dev = desc.source_env->resolvedComputeMode() == Envelope::ComputeMode::Device;
            PHOENIX::print::info( "Envelope '" + desc.label + "': compute mode -> "
                                  + ( dev ? std::string( "device (inline)" ) : std::string( "cached matrix" ) ) );
        }
    }

    if ( Solver* solver = ctx.solverOrNull() ) {
        if ( solver->refreshGuardsAndReconcile() ) {
            ctx.matrices.build( *solver );
            ctx.envelopes.build( *solver );
        }
    }
    ctx.solver_ctl.markParametersDirty();

    p.last_apply_status = "Applied at t=" + formatScientific( sys.p.t ) + " ps";
}

bool EnvelopeEditorManager::recomputeEnvelopeToMatrix( GuiContext& ctx, const std::string& matrix_name,
                                                       Type::real t, std::string& status ) {
    int idx = -1;
    for ( int i = 0; i < ctx.envelopes.count(); i++ )
        if ( ctx.envelopes[i].label == matrix_name ) { idx = i; break; }
    if ( idx < 0 ) { status = "not an envelope slot"; return false; }
    auto& desc = ctx.envelopes[idx];
    if ( !desc.source_env || desc.source_env->size() == 0 ) { status = "envelope is empty"; return false; }
    if ( !desc.real_target && !desc.cmplx_target ) { status = "no device matrix to fill"; return false; }

    ScopedSolverPause pause( ctx.solver_ctl );
    auto& sys = ctx.system();
    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };
    const int ng = std::max( 1, desc.source_env->groupSize() );
    bool wrote = false;
    if ( desc.real_target ) {
        const int slots = std::max( 1, (int)desc.real_target->matrixCount() );
        for ( int g = 0; g < ng && g < slots; g++ ) {
            auto* ptr = desc.real_target->getHostPtr( g );
            if ( !ptr ) continue;
            desc.source_env->calculate( sys.filehandler, ptr, g, dim, 0.0, true, t );
            desc.real_target->hostToDeviceSync( g );
            wrote = true;
        }
    } else if ( desc.cmplx_target ) {
        const int slots = std::max( 1, (int)desc.cmplx_target->matrixCount() );
        for ( int g = 0; g < ng && g < slots; g++ ) {
            auto* ptr = desc.cmplx_target->getHostPtr( g );
            if ( !ptr ) continue;
            desc.source_env->calculate( sys.filehandler, ptr, g, dim, 0.0, true, t );
            desc.cmplx_target->hostToDeviceSync( g );
            wrote = true;
        }
    }
    status = wrote ? ( "recomputed at t=" + formatScientific( (double)t ) + " ps" ) : "no writable matrix slot";
    return wrote;
}

bool EnvelopeEditorManager::buildPanelMatrixData( GuiContext& ctx, EnvelopeEditorPanel& p,
                                                  PHOENIX::Output::MatrixData& out ) {    out = {};
    auto& sys = ctx.system();
    const int N_c = (int)sys.p.N_c, N_r = (int)sys.p.N_r;
    const int N = N_c * N_r;
    if ( N_c <= 0 || N_r <= 0 ) { p.last_apply_status = "Error: grid is empty"; return false; }

    Envelope::Dimensions dim{
        (Type::uint32)sys.p.N_c, (Type::uint32)sys.p.N_r,
        sys.p.L_x, sys.p.L_y, sys.p.dx, sys.p.dy
    };
    const bool is_complex =
        !ctx.envelopes.validIndex( p.selected_target ) || ctx.envelopes[p.selected_target].is_complex;

    for ( auto& comp : p.components )
        if ( comp.is_noise_layer ) resolveNoiseSeed( comp.noise );

    Envelope tmp = buildEnvelopeFromPanel( p );
    {
        std::string file_error;
        if ( !loadEnvelopeFiles( tmp, sys.filehandler, dim, file_error ) ) {
            p.last_apply_status = "Error: " + file_error;
            return false;
        }
    }

    const bool      time_mode  = p.preview_time_mode;
    const Type::real preview_t = (Type::real)( p.preview_follow_sim ? sys.p.t : p.preview_time );
    const int       ng         = std::max( 1, tmp.groupSize() );
    if ( time_mode ) {
        tmp.temporal_envelope.assign( ng, Type::complex{ 1.0, 0.0 } );
        tmp.updateTemporal( preview_t );
    }
    const auto groupWeight = [&]( int g ) {
        if ( !time_mode ) return Type::complex{ 1.0, 0.0 };
        return ( g < (int)tmp.temporal_envelope.size() ) ? tmp.temporal_envelope[g] : Type::complex{ 1.0, 0.0 };
    };
    const auto refillCache = [&]() { tmp.cache.resize( tmp.amp.size() ); };
    auto applyAllNoiseBuf = [&]( auto* ptr ) {
        Gui::applyAllNoise( p.components, ptr, (size_t)N_c, (size_t)N_r, sys.p.dx, sys.p.dy );
    };

    const bool have_components = ( !p.components.empty() && tmp.amp.size() > 0 );

    if ( is_complex ) {
        std::vector<Type::complex> buf( N, Type::complex{ 0.0, 0.0 } );
        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, dim, 0.0, true, preview_t );
                const Type::complex w = groupWeight( g );
                for ( int i = 0; i < N; i++ ) buf[i] += slot[i] * w;
            }
        }
        applyAllNoiseBuf( buf.data() );
        out.complex = true;
        out.cols    = (std::size_t)N_c;
        out.rows    = (std::size_t)N_r;
        out.cdata   = std::move( buf );
    } else {
        std::vector<Type::real> buf( N, Type::real{ 0.0 } );
        if ( have_components ) {
            std::vector<Type::complex> slot( N );
            for ( int g = 0; g < ng; g++ ) {
                refillCache();
                tmp.calculate( slot.data(), g, dim, 0.0, true, preview_t );
                const Type::real w = Math::real( groupWeight( g ) );
                for ( int i = 0; i < N; i++ ) buf[i] += Math::real( slot[i] ) * w;
            }
        }
        applyAllNoiseBuf( buf.data() );
        out.complex = false;
        out.cols    = (std::size_t)N_c;
        out.rows    = (std::size_t)N_r;
        out.rdata   = std::move( buf );
    }
    return true;
}

bool EnvelopeEditorManager::savePanelMatrix( GuiContext& ctx, EnvelopeEditorPanel& p,
                                             const std::string& path ) {
    PHOENIX::Output::MatrixData m;
    if ( !buildPanelMatrixData( ctx, p, m ) ) return false;

    const PHOENIX::Output::MatrixFormat fmt = PHOENIX::Output::formatFromPath( path );
    std::string err;
    if ( !PHOENIX::Output::writeMatrixFile( path, fmt, m, -1, {}, err ) ) {
        p.last_apply_status = "Error: " + err;
        return false;
    }
    ctx.saved_mode_reference = path;
    p.last_apply_status      = "Saved reference: " + path;
    return true;
}

}

#endif
